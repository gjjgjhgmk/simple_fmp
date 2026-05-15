import numpy as np

def gk_clustering(data, n_clusters, m=2.0, max_iter=50, tol=1e-4):
    """
    Gustafson-Kessel (GK) 模糊聚类算法
    :param data: 形状为 (D, N) 的 numpy 数组，D 是维度，N 是样本数
    :param n_clusters: 聚类中心数量
    :return: C (中心), inv_covs (GK逆协方差距离度量矩阵), U (隶属度)
    """
    D, N = data.shape
    
    # 初始化隶属度矩阵 U
    np.random.seed(42) # 固定种子以保证每次运行结果一致
    U = np.random.rand(n_clusters, N)
    U = U / np.sum(U, axis=0)
    
    C = np.zeros((D, n_clusters))
    inv_covs = np.zeros((D, D, n_clusters))
    
    for iteration in range(max_iter):
        U_m = U ** m
        
        # 1. 更新聚类中心 C
        for i in range(n_clusters):
            C[:, i] = np.sum(U_m[i, :] * data, axis=1) / np.sum(U_m[i, :])
            
        # 2. 更新协方差矩阵并计算 GK 范数矩阵
        dist = np.zeros((n_clusters, N))
        for i in range(n_clusters):
            diff = data - C[:, i:i+1] # (D, N)
            weighted_diff = diff * U_m[i, :]
            cov_i = weighted_diff @ diff.T / np.sum(U_m[i, :])
            
            # 正则化：加入微小对角噪声防止矩阵降秩(奇异)导致复数报错
            cov_i += np.eye(D) * 1e-5
            
            # 计算 GK 距离权重矩阵: det(cov_i)^(1/D) * inv(cov_i)
            det_cov = np.linalg.det(cov_i)
            if det_cov <= 0: 
                det_cov = 1e-10
            
            inv_cov_i = np.linalg.inv(cov_i)
            norm_matrix = (det_cov ** (1.0 / D)) * inv_cov_i
            inv_covs[:, :, i] = norm_matrix
            
            # 3. 计算各个数据点到中心的 Mahalanobis 距离
            dist[i, :] = np.sum(diff * (norm_matrix @ diff), axis=0)
            
        dist = np.fmax(dist, 1e-10) # 防止除零
        
        # 4. 更新隶属度 U
        inv_dist = dist ** (-1.0 / (m - 1))
        U_new = inv_dist / np.sum(inv_dist, axis=0)
        
        # 检查收敛
        if np.linalg.norm(U_new - U) < tol:
            U = U_new
            break
        U = U_new
        
    return C, inv_covs, U

def train_fmp_model(demo_traj, time_axis, N_C=15, alpha=2.0):
    """
    离线训练 FMP 模型 (对应 fuzzymodellingCandGK.m 和 param_train)
    """
    T_end = time_axis[-1]
    # 引入指数相位特征 (Exponential Phase Feature)
    s_axis = np.exp(alpha * time_axis / T_end)
    
    # 组合聚类数据：[相位, J1, J2, J3, J4, J5, J6]
    Data_train = np.vstack((s_axis, demo_traj))
    D, N = Data_train.shape
    D_out = demo_traj.shape[0] # 通常是 6
    
    # 1. 运行 GK 聚类
    C, inv_covs, U = gk_clustering(Data_train, n_clusters=N_C)
    
    # 2. 局部线性回归 (Weighted Least Squares)
    # 输入特征 X = [1, s]
    X = np.vstack((np.ones((1, N)), s_axis))
    p1_u = np.zeros((2, D_out, N_C))
    
    for i in range(N_C):
        W = np.diag(U[i, :])
        XWX = X @ W @ X.T + np.eye(2) * 1e-6 # 同样加入正则化
        XWY = X @ W @ demo_traj.T
        p1_u[:, :, i] = np.linalg.inv(XWX) @ XWY # 形状 (2, 6)
        
    fmp_model = {
        'C': C,
        'inv_covs': inv_covs,
        'p1_u': p1_u,
        'alpha': alpha,
        'N_C': N_C
    }
    return fmp_model

def modulate_trajectory(fmp_model, demo_traj, time_axis, via_points, via_times, transition_ratio=0.1, transition_gamma=1.0):
    """
    自适应边界软过渡的轨迹调制 (对应 fuzregre_modulation_yout.m)
    """
    C = fmp_model['C']
    inv_covs = fmp_model['inv_covs']
    p1_u = fmp_model['p1_u']
    alpha = fmp_model['alpha']
    N_C = fmp_model['N_C']
    
    T_end = time_axis[-1]
    s_axis = np.exp(alpha * time_axis / T_end)
    Data_test = np.vstack((s_axis, demo_traj))
    
    D, N = Data_test.shape
    N_v = via_points.shape[1] if via_points.size > 0 else 0
    N_C1 = N_C + N_v
    
    # 扩展矩阵以容纳新的聚类中心
    C_new = np.zeros((D, N_C1))
    C_new[:, :N_C] = C
    
    inv_covs_new = np.zeros((D, D, N_C1))
    inv_covs_new[:, :, :N_C] = inv_covs
    
    p1_u_new = np.zeros((2, demo_traj.shape[0], N_C1))
    p1_u_new[:, :, :N_C] = p1_u
    
    # 1. Algebraic Via-Point Insertion (代数植入新聚类)
    # 1. Algebraic Via-Point Insertion (代数植入新聚类)
    for i in range(N_v):
        v_t = via_times[i]
        v_p = via_points[:, i]
        s_v = np.exp(alpha * v_t / T_end)
        
        idx = N_C + i
        
        # 【修复核心: 强行锚定聚类中心】
        # 必须将新聚类的中心设在“名义轨迹(Data_test)”的对应时间点上，而不是 v_p 上。
        # 这样在计算 MD2 距离时，距离趋近于0，隶属度瞬间飙升，强制激活避障点。
        closest_idx = np.argmin(np.abs(time_axis - v_t))
        C_new[:, idx] = Data_test[:, closest_idx] + 1e-7
        
        # 寻找时间上最接近的原聚类中心，继承其形状(协方差)和斜率
        closest_c = np.argmin(np.abs(C[0, :N_C] - s_v))
        
        # 加强新聚类的吸引力 (等效于缩小高斯分布的方差)
        inv_covs_new[:, :, idx] = inv_covs[:, :, closest_c] * 10.0 
        
        # 回归函数的斜率和偏置必须基于真实的 via_point (v_p)
        slope = p1_u[1, :, closest_c]
        bias = v_p - slope * s_v
        p1_u_new[0, :, idx] = bias
        p1_u_new[1, :, idx] = slope

    # 2. 计算未归一化的原始隶属度距离 (MD2)
    MD2 = np.zeros((N_C1, N))
    for i in range(N_C1):
        diff = Data_test - C_new[:, i:i+1]
        MD2[i, :] = np.sum(diff * (inv_covs_new[:, :, i] @ diff), axis=0)
    
    temp = 1.0 / np.fmax(MD2, 1e-10)
    
    # 3. Soft Boundary Blending (余弦衰减掩码)
    if N_v > 0:
        t_s = via_times[0]
        t_e = via_times[-1]
        transition_len = transition_ratio * T_end
        
        mask = np.ones(N) * 1e-6 # 底噪 eps
        
        # 避障核心区
        core_idx = (time_axis >= t_s) & (time_axis <= t_e)
        mask[core_idx] = 1.0
        
        # 左侧过渡带 (淡入)
        left_idx = (time_axis >= t_s - transition_len) & (time_axis < t_s)
        if np.any(left_idx):
            s_left = (time_axis[left_idx] - (t_s - transition_len)) / transition_len
            blend = 0.5 - 0.5 * np.cos(np.pi * s_left)
            mask[left_idx] = 1e-6 + (1 - 1e-6) * (blend ** transition_gamma)
            
        # 右侧过渡带 (淡出)
        right_idx = (time_axis > t_e) & (time_axis <= t_e + transition_len)
        if np.any(right_idx):
            s_right = (time_axis[right_idx] - t_e) / transition_len
            blend = 0.5 + 0.5 * np.cos(np.pi * s_right)
            mask[right_idx] = 1e-6 + (1 - 1e-6) * (blend ** transition_gamma)
            
        # 仅将衰减掩码作用于“新增”的避障聚类
        for i in range(N_C, N_C1):
            temp[i, :] *= mask

    # 4. 全局归一化
    U_mod = temp / np.sum(temp, axis=0)
    
    # 5. 生成最终的平滑轨迹
    y_mod = np.zeros_like(demo_traj)
    X_input = np.vstack((np.ones((1, N)), s_axis))
    for i in range(N_C1):
        # 局部线性输出: y = p1_u.T @ X
        y_i = p1_u_new[:, :, i].T @ X_input # 形状 (6, N)
        y_mod += y_i * U_mod[i, :]
        
    return y_mod