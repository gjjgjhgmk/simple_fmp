#!/usr/bin/env python3
"""
Spawn a dense 10-obstacle forest into MoveIt planning scene.
"""

from __future__ import annotations

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import Pose
from moveit_msgs.msg import CollisionObject, PlanningScene
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import Header


class SpawnObstaclesNode(Node):
    """Publish 10 cylindrical collision objects to /planning_scene."""

    def __init__(self) -> None:
        super().__init__("spawn_obstacles")
        self._pub = self.create_publisher(PlanningScene, "/planning_scene", 10)
        self._publish_count = 0
        self._max_publish = 3
        self._timer = self.create_timer(0.5, self._on_timer)

    def _on_timer(self) -> None:
        scene = PlanningScene()
        scene.is_diff = True
        scene.world.collision_objects = self._build_collision_objects()
        self._pub.publish(scene)
        self._publish_count += 1
        self.get_logger().info(
            f"Published dense forest planning scene ({self._publish_count}/{self._max_publish})."
        )

        if self._publish_count >= self._max_publish:
            self.get_logger().info("Obstacle spawning completed. Shutting down.")
            self._timer.cancel()
            self.destroy_node()
            rclpy.shutdown()

    def _build_collision_objects(self) -> list[CollisionObject]:
        positions = [
            (0.45, 0.00, 0.40),  # 1 intentional collision target
            (0.45, 0.20, 0.40),  # 2 intentional collision target
            (0.45, -0.20, 0.40),
            (0.30, 0.30, 0.40),
            (0.30, -0.30, 0.40),
            (0.60, 0.15, 0.40),
            (0.60, -0.15, 0.40),
            (0.50, 0.40, 0.40),
            (0.50, -0.40, 0.40),
            (0.20, 0.00, 0.40),
        ]

        out: list[CollisionObject] = []
        for i, (x, y, z) in enumerate(positions, start=1):
            obj = CollisionObject()
            obj.header = Header(frame_id="base_link")
            obj.id = f"pillar_{i:02d}"
            obj.operation = CollisionObject.ADD

            prim = SolidPrimitive()
            prim.type = SolidPrimitive.CYLINDER
            # CYLINDER uses [height, radius].
            prim.dimensions = [0.8, 0.08]

            pose = Pose()
            pose.position.x = float(x)
            pose.position.y = float(y)
            pose.position.z = float(z)
            pose.orientation.w = 1.0

            obj.primitives.append(prim)
            obj.primitive_poses.append(pose)
            out.append(obj)
        return out


def main(args=None) -> None:
    rclpy.init(args=args)
    node = SpawnObstaclesNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

