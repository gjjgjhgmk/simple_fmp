import numpy as np
import matplotlib.pyplot as plt

# 尝试导入由 AI 生成的 fmp_core 模块
try:
    import fmp_core
    HAS_FMP_CORE = True
except ImportError:
    print("警告: 尚未找到 fmp_core.py 模块。将使用占位数据展示绘图逻辑。")
    HAS_FMP_CORE = False

def generate_mock_6d_trajectory(num_points=150):
    """
    生成一段模拟的 6 自由度机械臂关节轨迹 (波浪形/正弦波)
    返回: t (时间序列), demo_traj (6 x num_points 的 numpy 数组)
    """
    t = np.linspace(0, 10, num_points)
    demo_traj = np.zeros((6, num_points))
    
    # 为 6 个关节生成不同相位和振幅的平滑正弦轨迹，模拟真实示教
    for i in range(6):
        amplitude = 1.0 - i * 0.1
        phase = i * 0.5
        demo_traj[i, :] = amplitude * np.sin(t + phase)
        
    return t, demo_traj

def main():
    print("=== 启动 6D FMP 轨迹调制测试 ===")
    
    # 1. 生成 6D 示教轨迹 (Nominal Intent)
    N_Data = 150
    t, demo_traj = generate_mock_6d_trajectory(N_Data)
    print(f"1. 成功生成 6D 示教轨迹，形状: {demo_traj.shape}")
    
    # 2. 模拟 RRT* 规划出的避障经由点 (Via-points)
    # 我们故意在轨迹中段挑出 3 个时间点，并把它们的关节角度向上“拉扯”一段距离，模拟避开障碍物
    via_indices = [60, 75, 90]
    via_times = t[via_indices]
    via_points = np.zeros((6, 3))
    
    for idx, v_idx in enumerate(via_indices):
        # 在原轨迹基础上，每个关节增加 0.5 到 1.2 的偏移量
        via_points[:, idx] = demo_traj[:, v_idx] + np.random.uniform(0.5, 1.2, 6)
        
    print(f"2. 成功生成 {len(via_times)} 个 6D 避障经由点")

    # 3. 核心计算：调用 fmp_core 进行调制
    if HAS_FMP_CORE:
        print("3. 正在调用 fmp_core 进行训练和调制...")
        # 这里的参数对应了你原先 MATLAB 里的 cfg.fmp 设置
        fmp_model = fmp_core.train_fmp_model(demo_traj, t, N_C=15, alpha=2.0)
        modulated_traj = fmp_core.modulate_trajectory(
            fmp_model=fmp_model, 
            demo_traj=demo_traj, 
            time_axis=t, 
            via_points=via_points, 
            via_times=via_times, 
            transition_ratio=0.1,   # 10% 的软过渡区
            transition_gamma=1.0    # 过渡偏好
        )
    else:
        # 如果你还没生成 fmp_core.py，这里先用一条简单的抛物线偏移假装是调制后的轨迹，保证代码能运行看效果
        print("3. 使用假数据 (Dummy Data) 模拟调制效果...")
        modulated_traj = demo_traj.copy()
        for idx, v_idx in enumerate(via_indices):
            # 简单的粗糙插值（仅为展示画图用，并非真实 FMP）
            start_i = max(0, v_idx - 15)
            end_i = min(N_Data, v_idx + 15)
            for j in range(6):
                offset = via_points[j, idx] - demo_traj[j, v_idx]
                window = np.hanning(end_i - start_i)
                modulated_traj[j, start_i:end_i] += offset * window

    # 4. 可视化评估 (选取 Joint 1 和 Joint 2 进行展示)
    print("4. 正在生成可视化图表...")
    plt.figure(figsize=(12, 8))
    
    # 绘制关节 1 (Joint 1)
    plt.subplot(2, 1, 1)
    plt.plot(t, demo_traj[0, :], 'k--', linewidth=2, label='Nominal Intent (Original)')
    plt.plot(t, modulated_traj[0, :], 'b-', linewidth=2.5, label='Modulated Trajectory (FMP)')
    plt.scatter(via_times, via_points[0, :], c='red', marker='*', s=200, zorder=5, label='Via-points (RRT*)')
    plt.title('Joint 1: Trajectory Modulation', fontsize=14)
    plt.ylabel('Angle (rad)', fontsize=12)
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.legend(fontsize=10)

    # 绘制关节 2 (Joint 2)
    plt.subplot(2, 1, 2)
    plt.plot(t, demo_traj[1, :], 'k--', linewidth=2, label='Nominal Intent (Original)')
    plt.plot(t, modulated_traj[1, :], 'g-', linewidth=2.5, label='Modulated Trajectory (FMP)')
    plt.scatter(via_times, via_points[1, :], c='red', marker='*', s=200, zorder=5, label='Via-points (RRT*)')
    plt.title('Joint 2: Trajectory Modulation', fontsize=14)
    plt.xlabel('Time (s)', fontsize=12)
    plt.ylabel('Angle (rad)', fontsize=12)
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.legend(fontsize=10)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()