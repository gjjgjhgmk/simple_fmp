#!/usr/bin/env python3
"""
Single unified ROS 2 node for hybrid intent-based planning.

Target:
- ROS 2 Humble
- MoveIt 2 state validity service
- FollowJointTrajectory action adapter (placeholder execution)
"""

import time
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import Point
from moveit_msgs.msg import RobotState
from moveit_msgs.srv import GetStateValidity
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory
from trajectory_msgs.msg import JointTrajectoryPoint
from visualization_msgs.msg import Marker, MarkerArray

from . import fmp_core
from .intent_biased_rrt import IntentBiasedRRT

try:
    import yaml
except Exception:  # pragma: no cover - optional dependency
    yaml = None


class MoveItSceneMonitor:
    """
    Lightweight MoveIt state validity monitor using async service calls.

    The orchestrator should use request_collision_check() + poll_collision_result()
    to keep a non-blocking control loop.
    """

    def __init__(self, node: Node, joint_names: List[str], group_name: str = "manipulator") -> None:
        self._node = node
        self._joint_names = joint_names
        self._group_name = group_name
        self._client = node.create_client(GetStateValidity, "/check_state_validity")
        self._pending_future = None
        self._pending_angles: Optional[List[float]] = None
        self._last_result: Optional[bool] = None
        self._last_not_ready_warn_ts = 0.0
        self._not_ready_warn_interval_sec = 5.0

    def _build_request(self, joint_angles: List[float]) -> GetStateValidity.Request:
        request = GetStateValidity.Request()
        request.group_name = self._group_name

        robot_state = RobotState()
        joint_state = JointState()
        joint_state.name = list(self._joint_names)
        joint_state.position = [float(x) for x in joint_angles]
        robot_state.joint_state = joint_state

        request.robot_state = robot_state
        return request

    def has_pending_request(self) -> bool:
        return self._pending_future is not None

    def request_collision_check(self, joint_angles: List[float]) -> bool:
        """
        Start an async collision check request.

        Returns True when request is sent.
        Returns False if service is unavailable or a request is already pending.
        """
        if len(joint_angles) != len(self._joint_names):
            self._node.get_logger().error(
                "Collision check request rejected: joint vector size mismatch "
                f"(got {len(joint_angles)}, expected {len(self._joint_names)})."
            )
            return False

        if self._pending_future is not None:
            self._node.get_logger().debug("Collision check request skipped: previous request still pending.")
            return False

        if not self._client.service_is_ready():
            now = time.monotonic()
            if now - self._last_not_ready_warn_ts >= self._not_ready_warn_interval_sec:
                self._node.get_logger().warn(
                    "MoveIt service /check_state_validity is not ready. "
                    "Skip this cycle and keep loop non-blocking."
                )
                self._last_not_ready_warn_ts = now
            return False

        request = self._build_request(joint_angles)
        self._pending_future = self._client.call_async(request)
        self._pending_angles = list(joint_angles)
        return True

    def poll_collision_result(self) -> Optional[bool]:
        """
        Poll current async request.

        Returns:
        - True  : collision-free
        - False : in collision or service call failed
        - None  : still pending / no request yet
        """
        if self._pending_future is None:
            return None

        if not self._pending_future.done():
            return None

        try:
            response = self._pending_future.result()
            is_valid = bool(response.valid)
            self._last_result = is_valid
            return is_valid
        except Exception as exc:  # pylint: disable=broad-except
            self._node.get_logger().error(f"Collision check future failed: {exc}")
            self._last_result = False
            return False
        finally:
            self._pending_future = None
            self._pending_angles = None

    def check_state_collision_free(self, joint_angles: List[float]) -> bool:
        """
        Unified entry method required by API.

        Non-blocking behavior:
        - If no request is pending: start async request and return last known result
          (or True when no history exists, optimistic default).
        - If request is pending: poll once and return available result or optimistic default.
        """
        if self._pending_future is None:
            started = self.request_collision_check(joint_angles)
            if not started:
                return self._last_result if self._last_result is not None else True
            return self._last_result if self._last_result is not None else True

        polled = self.poll_collision_result()
        if polled is None:
            return self._last_result if self._last_result is not None else True
        return polled


class FMPCore:
    """真实 FMP 调制模块。"""

    def __init__(self, node: Node) -> None:
        self._node = node
        self._node.get_logger().info("Initializing FMP Model...")

        # 横向基座扫掠名义轨迹（6x150），用于稳定触发密林障碍碰撞分支。
        self.time_axis = np.linspace(0.0, 10.0, 150)
        start_q = np.array([-0.8, -1.57, 1.57, -1.57, -1.57, 0.0], dtype=float)
        end_q = np.array([0.8, -1.57, 1.57, -1.57, -1.57, 0.0], dtype=float)
        blend = np.linspace(0.0, 1.0, self.time_axis.size, dtype=float)
        self.nominal_intent = (
            start_q[:, None] + (end_q - start_q)[:, None] * blend[None, :]
        )

        # 离线训练真实 FMP 模型（失败则回退名义轨迹）
        try:
            self.fmp_model = fmp_core.train_fmp_model(
                demo_traj=self.nominal_intent,
                time_axis=self.time_axis,
                N_C=15,
                alpha=2.0,
            )
        except Exception as exc:  # pylint: disable=broad-except
            self._node.get_logger().error(f"FMP Train Error: {exc}")
            self.fmp_model = None

    def modulate(
        self,
        nominal_point: List[float],
        via_points: Optional[np.ndarray] = None,
        via_times: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        返回轨迹矩阵，形状固定为 (6, N)。
        """
        _ = nominal_point
        if via_points is None or via_times is None or self.fmp_model is None:
            return self.nominal_intent

        via_points_arr = np.asarray(via_points, dtype=float)
        via_times_arr = np.asarray(via_times, dtype=float).reshape(-1)
        if via_points_arr.size == 0 or via_times_arr.size == 0:
            return self.nominal_intent

        # via_points 必须是 (6, M)，且与 via_times 的 M 对齐。
        if via_points_arr.ndim != 2:
            return self.nominal_intent
        if via_points_arr.shape[0] != self.nominal_intent.shape[0]:
            return self.nominal_intent
        if via_points_arr.shape[1] != via_times_arr.size:
            return self.nominal_intent

        try:
            return fmp_core.modulate_trajectory(
                fmp_model=self.fmp_model,
                demo_traj=self.nominal_intent,
                time_axis=self.time_axis,
                via_points=via_points_arr,
                via_times=via_times_arr,
            )
        except Exception as exc:  # pylint: disable=broad-except
            self._node.get_logger().error(f"FMP Modulate Error: {exc}")
            return self.nominal_intent

class IntentHybridPlannerNode(Node):
    """Single unified orchestrator node."""

    UR7E_JOINT_NAMES = [
        "shoulder_pan_joint",
        "shoulder_lift_joint",
        "elbow_joint",
        "wrist_1_joint",
        "wrist_2_joint",
        "wrist_3_joint",
    ]

    @staticmethod
    def _stats_from_samples(samples: List[float]) -> Dict[str, float]:
        if not samples:
            return {"mean": 0.0, "p95": 0.0, "max": 0.0, "count": 0}
        arr = np.asarray(samples, dtype=float)
        return {
            "mean": float(np.mean(arr)),
            "p95": float(np.percentile(arr, 95)),
            "max": float(np.max(arr)),
            "count": int(arr.size),
        }

    def _write_benchmark_results(self) -> None:
        result_dir = Path.cwd() / "result"
        result_dir.mkdir(parents=True, exist_ok=True)

        ts_str = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        stem = f"hybrid_2obs_{ts_str}"
        csv_path = result_dir / f"{stem}.csv"
        json_path = result_dir / f"{stem}.json"

        timing_stats = {
            "collision_check_ms": self._stats_from_samples(self._timing_samples["collision_check_ms"]),
            "rrt_plan_ms": self._stats_from_samples(self._timing_samples["rrt_plan_ms"]),
            "fmp_modulate_ms": self._stats_from_samples(self._timing_samples["fmp_modulate_ms"]),
            "execute_trajectory_ms": self._stats_from_samples(self._timing_samples["execute_trajectory_ms"]),
            "orchestrator_total_ms": self._stats_from_samples(self._timing_samples["orchestrator_total_ms"]),
        }
        rrt_iter_stats = self._stats_from_samples(self._rrt_iter_samples)
        rrt_time_stats = self._stats_from_samples(self._rrt_time_ms_samples)
        rrt_queries_stats = self._stats_from_samples(self._rrt_collision_queries_samples)

        data = {
            "benchmark": "hybrid_2obs",
            "timestamp": ts_str,
            "window_sec": float(self._stats_window_sec),
            "counts": {
                "danger_count": int(self._danger_count),
                "danger_event_count": int(self._danger_event_count),
                "nominal_count": int(self._nominal_count),
                "rrt_call_count": int(self._rrt_call_count),
                "rrt_timeout_count": int(self._rrt_timeout_count),
                "orchestrator_phase_b_count": int(self._orchestrator_phase_b_count),
            },
            "rrt": {
                "iter": {
                    "mean": float(rrt_iter_stats["mean"]),
                    "max": float(rrt_iter_stats["max"]),
                    "count": int(rrt_iter_stats["count"]),
                },
                "time_ms": rrt_time_stats,
                "collision_queries": {
                    "mean": float(rrt_queries_stats["mean"]),
                    "max": float(rrt_queries_stats["max"]),
                    "count": int(rrt_queries_stats["count"]),
                },
            },
            "timings_ms": timing_stats,
            "decision_counters": dict(self._decision_counters),
        }

        csv_row = {
            "benchmark": data["benchmark"],
            "timestamp": data["timestamp"],
            "window_sec": data["window_sec"],
            "danger_count": data["counts"]["danger_count"],
            "danger_event_count": data["counts"]["danger_event_count"],
            "nominal_count": data["counts"]["nominal_count"],
            "rrt_call_count": data["counts"]["rrt_call_count"],
            "rrt_timeout_count": data["counts"]["rrt_timeout_count"],
            "rrt_iter_mean": data["rrt"]["iter"]["mean"],
            "rrt_iter_max": data["rrt"]["iter"]["max"],
            "rrt_time_ms_mean": data["rrt"]["time_ms"]["mean"],
            "rrt_time_ms_p95": data["rrt"]["time_ms"]["p95"],
            "rrt_time_ms_max": data["rrt"]["time_ms"]["max"],
            "rrt_collision_queries_mean": data["rrt"]["collision_queries"]["mean"],
            "collision_check_ms_mean": data["timings_ms"]["collision_check_ms"]["mean"],
            "collision_check_ms_p95": data["timings_ms"]["collision_check_ms"]["p95"],
            "collision_check_ms_max": data["timings_ms"]["collision_check_ms"]["max"],
            "rrt_plan_ms_mean": data["timings_ms"]["rrt_plan_ms"]["mean"],
            "rrt_plan_ms_p95": data["timings_ms"]["rrt_plan_ms"]["p95"],
            "rrt_plan_ms_max": data["timings_ms"]["rrt_plan_ms"]["max"],
            "fmp_modulate_ms_mean": data["timings_ms"]["fmp_modulate_ms"]["mean"],
            "fmp_modulate_ms_p95": data["timings_ms"]["fmp_modulate_ms"]["p95"],
            "fmp_modulate_ms_max": data["timings_ms"]["fmp_modulate_ms"]["max"],
            "execute_trajectory_ms_mean": data["timings_ms"]["execute_trajectory_ms"]["mean"],
            "execute_trajectory_ms_p95": data["timings_ms"]["execute_trajectory_ms"]["p95"],
            "execute_trajectory_ms_max": data["timings_ms"]["execute_trajectory_ms"]["max"],
            "orchestrator_total_ms_mean": data["timings_ms"]["orchestrator_total_ms"]["mean"],
            "orchestrator_total_ms_p95": data["timings_ms"]["orchestrator_total_ms"]["p95"],
            "orchestrator_total_ms_max": data["timings_ms"]["orchestrator_total_ms"]["max"],
            "decision_sent": int(self._decision_counters.get("sent", 0)),
            "decision_preempted": int(self._decision_counters.get("preempted", 0)),
            "decision_skipped_duplicate": int(self._decision_counters.get("skipped_duplicate", 0)),
            "decision_skipped_rate_limit": int(self._decision_counters.get("skipped_rate_limit", 0)),
            "decision_skipped_stale_state": int(self._decision_counters.get("skipped_stale_state", 0)),
            "decision_continued_active_goal": int(self._decision_counters.get("continued_active_goal", 0)),
        }

        with csv_path.open("w", encoding="utf-8", newline="") as f_csv:
            writer = csv.DictWriter(f_csv, fieldnames=list(csv_row.keys()))
            writer.writeheader()
            writer.writerow(csv_row)

        with json_path.open("w", encoding="utf-8") as f_json:
            json.dump(data, f_json, ensure_ascii=False, indent=2)

        self.get_logger().info(
            f"Benchmark results written: {csv_path} and {json_path}"
        )

    def __init__(self) -> None:
        super().__init__("intent_hybrid_planner")

        # -------------------------
        # Runtime parameters
        # -------------------------
        self.declare_parameter(
            "trajectory_action_name",
            "/scaled_joint_trajectory_controller/follow_joint_trajectory",
        )
        self.declare_parameter("min_send_interval", 0.3)
        self.declare_parameter("min_preempt_interval", 0.2)
        self.declare_parameter("trajectory_diff_q_eps", 0.01)
        self.declare_parameter("danger_replan_hysteresis", True)
        self.declare_parameter("danger_hold_sec", 0.5)
        self.declare_parameter("state_stale_timeout", 0.2)
        self.declare_parameter("nominal_dt", 0.1)
        self.declare_parameter("joint_limits_file", "")
        self.declare_parameter("max_joint_velocity", [1.0] * len(self.UR7E_JOINT_NAMES))
        self.declare_parameter("max_joint_acceleration", [2.0] * len(self.UR7E_JOINT_NAMES))

        self.trajectory_action_name = (
            self.get_parameter("trajectory_action_name").get_parameter_value().string_value
        )
        self.min_send_interval = (
            self.get_parameter("min_send_interval").get_parameter_value().double_value
        )
        self.min_preempt_interval = (
            self.get_parameter("min_preempt_interval").get_parameter_value().double_value
        )
        self.trajectory_diff_q_eps = (
            self.get_parameter("trajectory_diff_q_eps").get_parameter_value().double_value
        )
        self.danger_replan_hysteresis = (
            self.get_parameter("danger_replan_hysteresis").get_parameter_value().bool_value
        )
        self.danger_hold_sec = self.get_parameter("danger_hold_sec").get_parameter_value().double_value
        self.state_stale_timeout = (
            self.get_parameter("state_stale_timeout").get_parameter_value().double_value
        )
        self.nominal_dt = self.get_parameter("nominal_dt").get_parameter_value().double_value
        self.joint_limits_file = (
            self.get_parameter("joint_limits_file").get_parameter_value().string_value
        )

        self.vel_limits, self.acc_limits = self._load_joint_limits()

        # Internal modules in a unified process (no extra ROS nodes).
        self.scene_monitor = MoveItSceneMonitor(
            node=self,
            joint_names=self.UR7E_JOINT_NAMES,
            group_name="manipulator",
        )
        self.fmp_core = FMPCore(self)
        self.vis_pub = self.create_publisher(MarkerArray, "/planning_vis", 10)

        # 纯内存碰撞检查器：2障碍球 + 简化UR7e三点FK。
        obstacle_spheres = [
            np.array([0.45, 0.00, 0.40, 0.12], dtype=float),
            np.array([0.45, 0.20, 0.40, 0.12], dtype=float),
        ]
        L1 = 0.163
        L2 = 0.479
        L3 = 0.392
        safety_margin = 0.10

        def rrt_collision_checker(state: np.ndarray) -> bool:
            q = np.asarray(state, dtype=float).reshape(-1)
            if q.size < 3:
                return False

            q1 = float(q[0])
            q2 = float(q[1])
            q3 = float(q[2])

            c1 = np.cos(q1)
            s1 = np.sin(q1)
            c2 = np.cos(q2)
            s2 = np.sin(q2)
            c23 = np.cos(q2 + q3)
            s23 = np.sin(q2 + q3)

            shoulder = np.array([0.0, 0.0, L1], dtype=float)
            elbow = np.array(
                [c1 * L2 * c2, s1 * L2 * c2, L1 + L2 * s2],
                dtype=float,
            )
            wrist = np.array(
                [
                    c1 * (L2 * c2 + L3 * c23),
                    s1 * (L2 * c2 + L3 * c23),
                    L1 + L2 * s2 + L3 * s23,
                ],
                dtype=float,
            )

            arm_points = (shoulder, elbow, wrist)
            for obs in obstacle_spheres:
                center = obs[:3]
                threshold = float(obs[3] + safety_margin)
                for p in arm_points:
                    if float(np.linalg.norm(p - center)) < threshold:
                        return False
            return True

        # 稀疏场景参数：降低迭代上限以加速响应。
        self.intent_rrt = IntentBiasedRRT(
            collision_checker_fn=rrt_collision_checker,
            step_size=0.1,
            max_iter=80,
            timeout_sec=0.04,
        )

        # Trajectory execution adapter (placeholder).
        self.trajectory_action_client = ActionClient(
            self,
            FollowJointTrajectory,
            self.trajectory_action_name,
        )
        self.get_logger().info(
            f"Trajectory action target: {self.trajectory_action_name}"
        )

        # Placeholder nominal joint point cache (6D zero pose initially).
        self.current_nominal_point = [0.0] * len(self.UR7E_JOINT_NAMES)

        # -------------------------
        # Joint state cache for trajectory stitching
        # -------------------------
        self._q_now = np.zeros(len(self.UR7E_JOINT_NAMES), dtype=float)
        self._dq_now = np.zeros(len(self.UR7E_JOINT_NAMES), dtype=float)
        self._ddq_now = np.zeros(len(self.UR7E_JOINT_NAMES), dtype=float)
        self._state_updated_monotonic = 0.0
        self._last_joint_state_monotonic: Optional[float] = None
        self._has_joint_state = False
        self._joint_name_to_idx: Dict[str, int] = {}
        self._last_stale_warn_ts = 0.0
        self._stale_warn_interval_sec = 5.0

        qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=50,
        )
        self.joint_state_sub = self.create_subscription(
            JointState, "/joint_states", self._on_joint_states, qos
        )

        # -------------------------
        # Action/dispatch state
        # -------------------------
        self._active_goal_handle = None
        self._pending_goal_future = None
        self._pending_cancel_future = None
        self._last_send_monotonic = 0.0
        self._last_preempt_monotonic = 0.0
        self._last_sent_traj: Optional[np.ndarray] = None
        self._last_sent_signature: Optional[str] = None
        self._last_sent_meta: Dict[str, Any] = {}
        self._last_danger_flag = False
        self._danger_latched_until = 0.0
        self._decision_counters: Dict[str, int] = {
            "sent": 0,
            "skipped_duplicate": 0,
            "skipped_rate_limit": 0,
            "skipped_stale_state": 0,
            "preempted": 0,
            "continued_active_goal": 0,
        }

        # 2-obstacle benchmark runtime statistics.
        self._stats_window_sec = 60.0
        self._stats_start_monotonic = time.monotonic()
        self._stats_written = False
        self._pending_collision_request_ts: Optional[float] = None

        self._danger_count = 0
        self._danger_event_count = 0
        self._nominal_count = 0
        self._rrt_call_count = 0
        self._rrt_timeout_count = 0
        self._orchestrator_phase_b_count = 0

        self._rrt_iter_samples: List[float] = []
        self._rrt_time_ms_samples: List[float] = []
        self._rrt_collision_queries_samples: List[float] = []
        self._timing_samples: Dict[str, List[float]] = {
            "collision_check_ms": [],
            "rrt_plan_ms": [],
            "fmp_modulate_ms": [],
            "execute_trajectory_ms": [],
            "orchestrator_total_ms": [],
        }

        # Non-blocking state for two-phase orchestrator flow.
        self._waiting_collision_result = False

        # 10 Hz orchestrator loop.
        self.orchestrator_timer = self.create_timer(0.1, self.orchestrator_loop)
        self.get_logger().info("IntentHybridPlannerNode started with 10 Hz non-blocking orchestrator.")

    def _load_joint_limits(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Priority:
        1) joint_limits_file YAML
        2) max_joint_velocity/max_joint_acceleration parameters
        """
        vel_default = np.array(
            self.get_parameter("max_joint_velocity").get_parameter_value().double_array_value,
            dtype=float,
        )
        acc_default = np.array(
            self.get_parameter("max_joint_acceleration").get_parameter_value().double_array_value,
            dtype=float,
        )
        if vel_default.size != len(self.UR7E_JOINT_NAMES):
            vel_default = np.ones(len(self.UR7E_JOINT_NAMES), dtype=float)
        if acc_default.size != len(self.UR7E_JOINT_NAMES):
            acc_default = np.ones(len(self.UR7E_JOINT_NAMES), dtype=float) * 2.0

        limits_path = self.joint_limits_file.strip()
        if not limits_path:
            self.get_logger().warn(
                "joint_limits_file is empty. Fallback to conservative default limits."
            )
            return vel_default, acc_default

        if yaml is None:
            self.get_logger().warn(
                "PyYAML is unavailable. Fallback to conservative default limits."
            )
            return vel_default, acc_default

        p = Path(limits_path)
        if not p.exists():
            self.get_logger().warn(
                f"joint_limits_file does not exist: {limits_path}. "
                "Fallback to conservative default limits."
            )
            return vel_default, acc_default

        try:
            data = yaml.safe_load(p.read_text(encoding="utf-8"))
        except Exception as exc:  # pylint: disable=broad-except
            self.get_logger().warn(
                f"Failed to parse joint limits YAML: {exc}. "
                "Fallback to conservative default limits."
            )
            return vel_default, acc_default

        jl = data.get("joint_limits", {}) if isinstance(data, dict) else {}
        vel = vel_default.copy()
        acc = acc_default.copy()
        for i, name in enumerate(self.UR7E_JOINT_NAMES):
            info = jl.get(name, {})
            v = info.get("max_velocity", vel[i])
            a = info.get("max_acceleration", acc[i])
            try:
                vel[i] = max(float(v), 1e-3)
                acc[i] = max(float(a), 1e-3)
            except Exception:
                pass
        self.get_logger().info(f"Loaded joint limits from {limits_path}")
        return vel, acc

    def _on_joint_states(self, msg: JointState) -> None:
        if not msg.name:
            return

        if not self._joint_name_to_idx:
            self._joint_name_to_idx = {n: i for i, n in enumerate(msg.name)}

        if any(j not in self._joint_name_to_idx for j in self.UR7E_JOINT_NAMES):
            # Joint names not complete in this message.
            return

        idx = [self._joint_name_to_idx[n] for n in self.UR7E_JOINT_NAMES]
        if not msg.position or len(msg.position) < max(idx) + 1:
            return

        q_new = np.array([msg.position[i] for i in idx], dtype=float)

        if msg.velocity and len(msg.velocity) >= max(idx) + 1:
            dq_new = np.array([msg.velocity[i] for i in idx], dtype=float)
        else:
            dq_new = self._dq_now.copy()

        now = time.monotonic()
        if self._last_joint_state_monotonic is not None:
            dt = max(now - self._last_joint_state_monotonic, 1e-6)
            ddq_new = (dq_new - self._dq_now) / dt
        else:
            ddq_new = np.zeros_like(dq_new)

        # Clamp acceleration estimate to configured limits to avoid spikes.
        ddq_new = np.clip(ddq_new, -self.acc_limits, self.acc_limits)

        self._q_now = q_new
        self._dq_now = dq_new
        self._ddq_now = ddq_new
        self._state_updated_monotonic = now
        self._last_joint_state_monotonic = now
        self._has_joint_state = True
        self.current_nominal_point = q_new.tolist()

    def _is_state_stale(self) -> bool:
        if not self._has_joint_state:
            return True
        age = time.monotonic() - self._state_updated_monotonic
        return age > self.state_stale_timeout

    def _trajectory_signature(self, traj: np.ndarray) -> str:
        flat_head = np.round(traj[:, 0], 4).tolist()
        flat_tail = np.round(traj[:, -1], 4).tolist()
        return f"{traj.shape[1]}|{flat_head}|{flat_tail}|dt={self.nominal_dt:.4f}"

    def _trajectory_diff_max(self, a: np.ndarray, b: np.ndarray) -> float:
        m = min(a.shape[1], b.shape[1])
        if m <= 0:
            return float("inf")
        return float(np.max(np.abs(a[:, :m] - b[:, :m])))

    def _is_new_trajectory_better(self, meta: Dict[str, Any]) -> bool:
        """
        Heuristic:
        - Prefer larger min_obstacle_distance
        - Prefer smaller risk_window_sec
        """
        old = self._last_sent_meta
        if not old:
            return True
        new_dist = float(meta.get("min_obstacle_distance", -1.0))
        old_dist = float(old.get("min_obstacle_distance", -1.0))
        new_win = float(meta.get("risk_window_sec", 1e9))
        old_win = float(old.get("risk_window_sec", 1e9))
        if new_dist > old_dist + 1e-4:
            return True
        if new_win < old_win - 1e-4:
            return True
        return False

    def _build_time_array(self, n_points: int, dt: float) -> np.ndarray:
        return np.arange(n_points, dtype=float) * max(dt, 1e-3)

    def _scale_time_for_limits(self, q: np.ndarray, t: np.ndarray) -> np.ndarray:
        if q.shape[1] < 2:
            return t

        dt_seg = np.diff(t)
        dt_seg = np.maximum(dt_seg, 1e-6)
        dq = np.diff(q, axis=1)
        vel = np.abs(dq / dt_seg[None, :])
        vel_ratio = np.max(vel / self.vel_limits[:, None])

        # Acceleration estimation (centered on inner points)
        acc_ratio = 1.0
        if q.shape[1] >= 3:
            v = dq / dt_seg[None, :]
            dt_mid = (dt_seg[:-1] + dt_seg[1:]) / 2.0
            a = np.abs(np.diff(v, axis=1) / np.maximum(dt_mid[None, :], 1e-6))
            acc_ratio = np.max(a / self.acc_limits[:, None])

        scale = max(1.0, float(vel_ratio), float(acc_ratio))
        if scale <= 1.0:
            return t
        return t * scale

    def _compute_vel_acc(self, q: np.ndarray, t: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        n = q.shape[1]
        v = np.zeros_like(q)
        a = np.zeros_like(q)

        # Finite difference for velocities.
        for k in range(1, n):
            dt = max(t[k] - t[k - 1], 1e-6)
            v[:, k] = (q[:, k] - q[:, k - 1]) / dt
        v[:, 0] = self._dq_now

        # Finite difference for accelerations.
        for k in range(1, n):
            dt = max(t[k] - t[k - 1], 1e-6)
            a[:, k] = (v[:, k] - v[:, k - 1]) / dt
        a[:, 0] = self._ddq_now

        # Clamp to configured limits.
        v = np.clip(v, -self.vel_limits[:, None], self.vel_limits[:, None])
        a = np.clip(a, -self.acc_limits[:, None], self.acc_limits[:, None])
        return v, a

    def _send_goal_async(self, traj_msg: JointTrajectory) -> None:
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = traj_msg

        self._pending_goal_future = self.trajectory_action_client.send_goal_async(goal)

        def _on_goal_response(fut):
            try:
                gh = fut.result()
            except Exception as exc:  # pylint: disable=broad-except
                self.get_logger().error(f"send_goal_async failed: {exc}")
                self._pending_goal_future = None
                return
            self._pending_goal_future = None
            if gh is None or not gh.accepted:
                self.get_logger().warn("Trajectory goal rejected by action server.")
                return
            self._active_goal_handle = gh
            result_future = gh.get_result_async()

            def _on_result(res_fut):
                try:
                    _ = res_fut.result()
                except Exception as exc2:  # pylint: disable=broad-except
                    self.get_logger().warn(f"Trajectory result future failed: {exc2}")
                finally:
                    self._active_goal_handle = None

            result_future.add_done_callback(_on_result)

        self._pending_goal_future.add_done_callback(_on_goal_response)

    def _cancel_active_goal(self) -> None:
        if self._active_goal_handle is None:
            return
        self._pending_cancel_future = self._active_goal_handle.cancel_goal_async()

        def _on_cancel_done(_):
            self._pending_cancel_future = None
            # Let next goal callback overwrite handle when accepted.

        self._pending_cancel_future.add_done_callback(_on_cancel_done)

    def execute_trajectory(self, trajectory_matrix: np.ndarray, meta: Optional[Dict[str, Any]] = None) -> str:
        """
        Execute trajectory with stitching + de-dup + preemption decisions.
        Returns decision status:
        sent / skipped_duplicate / skipped_rate_limit / skipped_stale_state
        / preempted / continued_active_goal
        """
        meta = dict(meta or {})
        danger = bool(meta.get("danger", False))

        traj = np.asarray(trajectory_matrix, dtype=float)
        if traj.ndim == 1:
            traj = traj.reshape(1, -1)
        if traj.shape[0] != len(self.UR7E_JOINT_NAMES):
            self.get_logger().error(
                f"execute_trajectory rejected: expected {len(self.UR7E_JOINT_NAMES)}xN, got {traj.shape}"
            )
            return "rejected_bad_shape"

        if self._is_state_stale():
            now = time.monotonic()
            if now - self._last_stale_warn_ts > self._stale_warn_interval_sec:
                self.get_logger().warn(
                    "Joint state is stale or unavailable. Skip trajectory send this cycle."
                )
                self._last_stale_warn_ts = now
            self._decision_counters["skipped_stale_state"] += 1
            return "skipped_stale_state"

        # Stitch trajectory start to current hardware state.
        stitched = np.hstack([self._q_now.reshape(-1, 1), traj])
        n_points = stitched.shape[1]
        if n_points < 2:
            stitched = np.hstack([stitched, stitched])
            n_points = 2

        # Build monotonic time and enforce dynamics limits by scaling.
        t = self._build_time_array(n_points, self.nominal_dt)
        t = self._scale_time_for_limits(stitched, t)
        vel, acc = self._compute_vel_acc(stitched, t)

        # Hard constraints for first point alignment.
        vel[:, 0] = self._dq_now
        acc[:, 0] = self._ddq_now

        now = time.monotonic()
        signature = self._trajectory_signature(stitched)
        diff = (
            float("inf")
            if self._last_sent_traj is None
            else self._trajectory_diff_max(stitched, self._last_sent_traj)
        )

        # Skip duplicate in nominal-safe cycles.
        if (not danger) and (self._last_sent_signature == signature or diff < self.trajectory_diff_q_eps):
            self._decision_counters["skipped_duplicate"] += 1
            return "skipped_duplicate"

        # Rate limit for non-danger cycles.
        if (not danger) and (now - self._last_send_monotonic < self.min_send_interval):
            self._decision_counters["skipped_rate_limit"] += 1
            return "skipped_rate_limit"

        # Decide preemption.
        has_active = self._active_goal_handle is not None
        can_preempt = now - self._last_preempt_monotonic >= self.min_preempt_interval
        should_preempt = danger and has_active and can_preempt and self._is_new_trajectory_better(meta)
        if danger and has_active and (not should_preempt):
            self._decision_counters["continued_active_goal"] += 1
            return "continued_active_goal"

        if should_preempt:
            self._cancel_active_goal()
            self._last_preempt_monotonic = now
            decision = "preempted"
            self._decision_counters["preempted"] += 1
        else:
            decision = "sent"
            self._decision_counters["sent"] += 1

        # Construct action goal trajectory.
        traj_msg = JointTrajectory()
        traj_msg.joint_names = list(self.UR7E_JOINT_NAMES)
        for k in range(n_points):
            pt = JointTrajectoryPoint()
            pt.positions = stitched[:, k].tolist()
            pt.velocities = vel[:, k].tolist()
            pt.accelerations = acc[:, k].tolist()
            sec = int(t[k])
            nanosec = int((t[k] - sec) * 1e9)
            pt.time_from_start = Duration(sec=sec, nanosec=nanosec)
            traj_msg.points.append(pt)

        if not self.trajectory_action_client.server_is_ready():
            self.get_logger().warn("Action server is not ready, skip send this cycle.")
            return "skipped_action_not_ready"

        self._send_goal_async(traj_msg)
        self._last_send_monotonic = now
        self._last_sent_traj = stitched.copy()
        self._last_sent_signature = signature
        self._last_sent_meta = dict(meta)

        self.get_logger().info(
            "execute_trajectory: "
            f"decision={decision}, points={n_points}, diff={diff:.5f}, "
            f"danger={danger}, sent_count={self._decision_counters['sent']}, "
            f"skip_dup={self._decision_counters['skipped_duplicate']}"
        )
        return decision

    def _get_fk_wrist(self, q: np.ndarray) -> Point:
        arr = np.asarray(q, dtype=float).reshape(-1)
        if arr.size < 3:
            return Point()

        L1 = 0.163
        L2 = 0.479
        L3 = 0.392

        q1 = float(arr[0])
        q2 = float(arr[1])
        q3 = float(arr[2])

        c1 = np.cos(q1)
        s1 = np.sin(q1)
        c2 = np.cos(q2)
        s2 = np.sin(q2)
        c23 = np.cos(q2 + q3)
        s23 = np.sin(q2 + q3)

        p = Point()
        p.x = float(c1 * (L2 * c2 + L3 * c23))
        p.y = float(s1 * (L2 * c2 + L3 * c23))
        p.z = float(L1 + L2 * s2 + L3 * s23)
        return p

    def _publish_debug_markers(
        self,
        nominal_traj: np.ndarray,
        via_points: Optional[np.ndarray],
        modulated_traj: np.ndarray,
    ) -> None:
        arr = MarkerArray()

        nominal = np.asarray(nominal_traj, dtype=float)
        modulated = np.asarray(modulated_traj, dtype=float)
        via = None if via_points is None else np.asarray(via_points, dtype=float)

        # Marker 0: nominal intent (blue line).
        m0 = Marker()
        m0.header.frame_id = "base_link"
        m0.ns = "planning_vis"
        m0.id = 0
        m0.type = Marker.LINE_STRIP
        m0.action = Marker.ADD
        m0.pose.orientation.w = 1.0
        m0.scale.x = 0.01
        m0.color.r = 0.0
        m0.color.g = 0.0
        m0.color.b = 1.0
        m0.color.a = 0.5
        if nominal.ndim == 2 and nominal.shape[0] >= 3:
            for i in range(nominal.shape[1]):
                m0.points.append(self._get_fk_wrist(nominal[:, i]))

        # Marker 1: via-points (red spheres).
        m1 = Marker()
        m1.header.frame_id = "base_link"
        m1.ns = "planning_vis"
        m1.id = 1
        m1.type = Marker.SPHERE_LIST
        m1.action = Marker.ADD
        m1.pose.orientation.w = 1.0
        m1.scale.x = 0.06
        m1.scale.y = 0.06
        m1.scale.z = 0.06
        m1.color.r = 1.0
        m1.color.g = 0.0
        m1.color.b = 0.0
        m1.color.a = 1.0
        if via is not None and via.ndim == 2 and via.shape[0] >= 3:
            for i in range(via.shape[1]):
                m1.points.append(self._get_fk_wrist(via[:, i]))

        # Marker 2: modulated trajectory (green line).
        m2 = Marker()
        m2.header.frame_id = "base_link"
        m2.ns = "planning_vis"
        m2.id = 2
        m2.type = Marker.LINE_STRIP
        m2.action = Marker.ADD
        m2.pose.orientation.w = 1.0
        m2.scale.x = 0.015
        m2.color.r = 0.0
        m2.color.g = 1.0
        m2.color.b = 0.0
        m2.color.a = 0.8
        if modulated.ndim == 2 and modulated.shape[0] >= 3:
            for i in range(modulated.shape[1]):
                m2.points.append(self._get_fk_wrist(modulated[:, i]))

        arr.markers = [m0, m1, m2]
        self.vis_pub.publish(arr)

    def orchestrator_loop(self) -> None:
        """
        Two-phase non-blocking orchestrator:
        Phase A: send collision request and return immediately.
        Phase B: poll collision result; when ready, run planning/modulation/execution.
        """
        loop_t0 = time.monotonic()
        nominal = list(self.current_nominal_point)
        via_points = None

        # Phase A: no pending request -> send async check and return.
        if not self._waiting_collision_result:
            sent = self.scene_monitor.request_collision_check(nominal)
            if sent:
                self._waiting_collision_result = True
                self._pending_collision_request_ts = time.monotonic()
                self.get_logger().debug("Phase A: collision check request sent.")
            else:
                self.get_logger().debug("Phase A: collision request not sent this cycle.")
            return

        # Phase B: pending request -> poll once, keep non-blocking behavior.
        collision_free = self.scene_monitor.poll_collision_result()
        if collision_free is None:
            self.get_logger().debug("Phase B: collision result pending, skip this tick.")
            return

        self._waiting_collision_result = False
        self._orchestrator_phase_b_count += 1

        now_ts = time.monotonic()
        if self._pending_collision_request_ts is not None:
            collision_check_ms = (now_ts - self._pending_collision_request_ts) * 1000.0
            self._timing_samples["collision_check_ms"].append(float(collision_check_ms))
        self._pending_collision_request_ts = None

        # Danger hysteresis to avoid oscillatory triggering.
        now = now_ts
        raw_danger = not collision_free
        if raw_danger:
            self._danger_latched_until = now + self.danger_hold_sec
        if self.danger_replan_hysteresis:
            danger = raw_danger or (now < self._danger_latched_until)
        else:
            danger = raw_danger

        danger_event = danger and (not self._last_danger_flag)
        self._last_danger_flag = danger
        if danger:
            self._danger_count += 1
        else:
            self._nominal_count += 1
        if danger_event:
            self._danger_event_count += 1

        if not danger:
            self.get_logger().info("Phase B: nominal state collision-free. Skip local replan.")
            t_mod0 = time.monotonic()
            modulated = self.fmp_core.modulate(nominal_point=nominal, via_points=None)
            mod_ms = (time.monotonic() - t_mod0) * 1000.0
            self._timing_samples["fmp_modulate_ms"].append(float(mod_ms))
            meta = {
                "danger": False,
                "danger_event": False,
                "min_obstacle_distance": 1.0,
                "risk_window_sec": 0.0,
            }
        else:
            self.get_logger().warn("Phase B: danger detected. Trigger IntentBiasedRRT -> FMP modulation.")
            self._rrt_call_count += 1

            t_rrt0 = time.monotonic()
            via_points, via_times, rrt_meta = self.intent_rrt.plan(
                start=np.array(nominal, dtype=float),
                goal=self.fmp_core.nominal_intent[:, -1],
                intent_path=self.fmp_core.nominal_intent.T,
                t_start=0.0,
                t_end=10.0,
            )
            rrt_ms = (time.monotonic() - t_rrt0) * 1000.0
            self._timing_samples["rrt_plan_ms"].append(float(rrt_ms))
            self._rrt_iter_samples.append(float(rrt_meta.get("iter_used", 0)))
            self._rrt_time_ms_samples.append(float(rrt_meta.get("time_ms", 0.0)))
            self._rrt_collision_queries_samples.append(float(rrt_meta.get("collision_queries", 0)))
            if bool(rrt_meta.get("timeout_hit", False)):
                self._rrt_timeout_count += 1
            self.get_logger().info(
                f"RRT Iterations: {rrt_meta['iter_used']}, Time: {rrt_meta['time_ms']:.1f}ms"
            )
            t_mod0 = time.monotonic()
            modulated = self.fmp_core.modulate(
                nominal_point=nominal,
                via_points=via_points,
                via_times=via_times,
            )
            mod_ms = (time.monotonic() - t_mod0) * 1000.0
            self._timing_samples["fmp_modulate_ms"].append(float(mod_ms))
            meta = {
                "danger": True,
                "danger_event": danger_event,
                "min_obstacle_distance": 0.0,
                "risk_window_sec": self.danger_hold_sec,
            }

        self._publish_debug_markers(
            self.fmp_core.nominal_intent,
            via_points if danger else None,
            modulated,
        )

        t_exec0 = time.monotonic()
        decision = self.execute_trajectory(modulated, meta=meta)
        exec_ms = (time.monotonic() - t_exec0) * 1000.0
        self._timing_samples["execute_trajectory_ms"].append(float(exec_ms))
        total_ms = (time.monotonic() - loop_t0) * 1000.0
        self._timing_samples["orchestrator_total_ms"].append(float(total_ms))
        self.get_logger().debug(f"Dispatch decision: {decision}")

        if (not self._stats_written) and ((time.monotonic() - self._stats_start_monotonic) >= self._stats_window_sec):
            try:
                self._write_benchmark_results()
            except Exception as exc:  # pylint: disable=broad-except
                self.get_logger().error(f"Write benchmark results failed: {exc}")
            self._stats_written = True


def main(args=None) -> None:
    rclpy.init(args=args)
    node = IntentHybridPlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        # Avoid extra rosout errors when context is already being torn down.
        pass
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass
        try:
            if rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()
