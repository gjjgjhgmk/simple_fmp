%% =========================================================================
%  论文量化评估版：TA-HDI-FMP 极速混合规划 (全面修复版)
%  修复项：RRT*树初始化(C1)、动态数组分配(H1)、边界环形路径、时间单调性
% =========================================================================
clear; clc; close all;

%% 1. 宏观基准轨迹与大脑训练
disp('1. 正在离线训练 FMP 模型...');
demoLen = 200;   
demo_dt = 0.1;
alpha = 2.0; % 指数特征衰减系数

x_line = linspace(0, 100, demoLen);
y_line = 50 + 30 * sin(x_line * pi / 50); 
my_demos{1}.pos = [x_line; y_line];

% 调用 demo_processing
[Data, demo_dura] = demo_processing(my_demos, demoLen, demo_dt, alpha);

N_C = 30; % FMP 聚类数
[C_x, pInvCov_x, p1_u_x] = fuzzymodellingCandGK(Data(1:3,:), demoLen, N_C, 30, 30);
[C_y, pInvCov_y, p1_u_y] = fuzzymodellingCandGK(Data([1 2 4],:), demoLen, N_C, 30, 30);

dt = 0.01; timeinput = dt:dt:demoLen*demo_dt; N_Data = length(timeinput);

%% 2. 障碍物环境生成
disp('2. 正在生成非结构化障碍物环境...');
num_obs_target = 30; 
obstacles = zeros(num_obs_target, 6); 
min_gap = 1.0; rng(2025); count = 0; max_tries = 20000; tries = 0;
while count < num_obs_target && tries < max_tries
    tries = tries + 1;
    obs_x = 10 + 80 * rand(); obs_y = 10 + 80 * rand(); obs_type = randi([1, 2]); 
    if obs_type == 1 % 圆形
        obs_r = 2 + 3 * rand(); current_radius = obs_r;
        new_obs = [obs_x, obs_y, obs_r, 0, 0, 1];
    else             % OBB矩形
        obs_w = 4 + 6 * rand(); obs_h = 2 + 5 * rand(); obs_theta = rand() * pi; 
        current_radius = sqrt((obs_w/2)^2 + (obs_h/2)^2); 
        new_obs = [obs_x, obs_y, obs_w, obs_h, obs_theta, 2];
    end
    overlap = false;
    for j = 1:count
        if obstacles(j, 6) == 1; exist_radius = obstacles(j, 3); else; exist_radius = sqrt((obstacles(j,3)/2)^2 + (obstacles(j,4)/2)^2); end
        if norm([obs_x, obs_y] - obstacles(j, 1:2)) < (current_radius + exist_radius + min_gap); overlap = true; break; end
    end
    if ~overlap; count = count + 1; obstacles(count, :) = new_obs; end
end
num_obs = count; rrt_inflation = 1;   % RRT* 规划时的障碍物膨胀半径
safe_margin = 0.8;     % 碰撞检测触发 RRT* 的安全距离  

%% 3. 精细碰撞检测与带监控的局部规划
disp('3. 执行碰撞检测与 Informed RRT*...');
total_time_traditional = 0; total_time_ours = 0;        
danger_indices = [];
for k = 1:num_obs
    type = obstacles(k, 6); cx = obstacles(k,1); cy = obstacles(k,2);
    for j = 1:demoLen
        px = x_line(j); py = y_line(j);
        if type == 1 
            if norm([px-cx, py-cy]) < (obstacles(k,3) + safe_margin); danger_indices = [danger_indices, j]; end
        elseif type == 2 
            theta = obstacles(k,5); w = obstacles(k,3)/2 + safe_margin; h = obstacles(k,4)/2 + safe_margin;
            dx = px - cx; dy = py - cy;
            local_x = dx * cos(-theta) - dy * sin(-theta); local_y = dx * sin(-theta) + dy * cos(-theta);
            if abs(local_x) < w && abs(local_y) < h; danger_indices = [danger_indices, j]; end
        end
    end
end
danger_indices = unique(sort(danger_indices)); 

all_via_points = []; all_via_times = []; 
last_intent_idx = 1; baseline_traj_x = []; baseline_traj_y = [];

if ~isempty(danger_indices)
    segments = {}; curr_seg = danger_indices(1);
    for i = 2:length(danger_indices)
        if danger_indices(i) - danger_indices(i-1) > 10; segments{end+1} = curr_seg; curr_seg = danger_indices(i); else; curr_seg = [curr_seg, danger_indices(i)]; end
    end
    segments{end+1} = curr_seg;
    
    for s = 1:length(segments)
        seg = segments{s};
        idx_start = max(1, seg(1) - 4); idx_goal  = min(demoLen, seg(end) + 4); 
        local_start = [x_line(idx_start), y_line(idx_start)]; local_goal  = [x_line(idx_goal), y_line(idx_goal)];
        
        [rrt_path_conv, rrt_path_first, t_first, t_conv] = get_Informed_RRT_Star_path_monitored(local_start, local_goal, obstacles, rrt_inflation);
        
        % 修复项 H4: 规划失败处理
        if isempty(rrt_path_conv)
            warning('分段 %d: RRT* 规划失败，跳过该障碍区。', s);
            baseline_traj_x = [baseline_traj_x, x_line(last_intent_idx : idx_goal)];
            baseline_traj_y = [baseline_traj_y, y_line(last_intent_idx : idx_goal)];
            last_intent_idx = idx_goal + 1;
            continue; 
        end
        
        total_time_traditional = total_time_traditional + t_conv; total_time_ours = total_time_ours + t_first; 
        baseline_traj_x = [baseline_traj_x, x_line(last_intent_idx : idx_start-1), rrt_path_conv(1,:)];
        baseline_traj_y = [baseline_traj_y, y_line(last_intent_idx : idx_start-1), rrt_path_conv(2,:)];
        last_intent_idx = idx_goal + 1;
        
        % --- 关键修复：处理分段内的 Via Points ---
        rrt_path = rrt_path_first; 
        % 修复项 M4: 剔除重复点
        dist_diff = sqrt(sum(diff(rrt_path, 1, 2).^2, 1));
        rrt_path(:, [false, dist_diff < 0.05]) = []; 

        % 密集插值
        dense_path = []; interp_dist = 1; 
        for p = 1:(size(rrt_path,2)-1)
            pt1 = rrt_path(:, p); pt2 = rrt_path(:, p+1);
            num_interp = max(2, ceil(norm(pt2 - pt1) / interp_dist));
            xx = linspace(pt1(1), pt2(1), num_interp); yy = linspace(pt1(2), pt2(2), num_interp);
            if p < size(rrt_path,2)-1; dense_path = [dense_path, [xx(1:end-1); yy(1:end-1)]]; else; dense_path = [dense_path, [xx; yy]]; end
        end
        
        % 时钟映射
        t_start = idx_start * demo_dt; t_goal  = idx_goal * demo_dt;
        dist_accum = [0, cumsum(sqrt(sum(diff(dense_path, 1, 2).^2, 1)))];
        t_local = t_start + (dist_accum / max(eps, dist_accum(end))) * (t_goal - t_start);
        
        % 边界剪枝：解决环形路径关键
        valid_t_mask = (t_local > t_start + 0.02) & (t_local < t_goal - 0.02);
        all_via_points = [all_via_points, dense_path(:, valid_t_mask)];
        all_via_times = [all_via_times, t_local(valid_t_mask)];
    end
end
baseline_traj_x = [baseline_traj_x, x_line(last_intent_idx : end)];
baseline_traj_y = [baseline_traj_y, y_line(last_intent_idx : end)];

%% 4. FMP 调制并行测试
disp('4. 执行代数极速缝合...');

% 4.1 TA-HDI-FMP (修复版)
t_start_fmp = tic; 
if ~isempty(all_via_points)
    % 强制全局时间单调与去重
    [all_via_times, unique_idx] = unique(all_via_times);
    all_via_points = all_via_points(:, unique_idx);

    via_time_scaled = (demoLen*demo_dt*demo_dura) * (all_via_times / (demoLen*demo_dt));
    % 调用 fuzregre_modulation_yout
    [y_mod_x] = fuzregre_modulation_yout(timeinput, demo_dura, alpha, N_Data, N_C, C_x, pInvCov_x, p1_u_x, [1 2], [3], via_time_scaled, all_via_points(1,:), 1);
    [y_mod_y] = fuzregre_modulation_yout(timeinput, demo_dura, alpha, N_Data, N_C, C_y, pInvCov_y, p1_u_y, [1 2], [3], via_time_scaled, all_via_points(2,:), 1);
else
    y_mod_x = x_line; y_mod_y = y_line;
end
t_fmp_cost = toc(t_start_fmp); total_time_ours = total_time_ours + t_fmp_cost; 

%% 5. 可视化渲染
disp('5. 正在渲染结果...');
figure('Name', '修复后：TA-HDI-FMP 避障性能验证', 'Position', [50, 50, 1000, 750], 'Color', 'w'); 
hold on; grid on; axis equal; axis([-5 105 -5 105]); 

for k = 1:num_obs
    type = obstacles(k, 6); cx = obstacles(k,1); cy = obstacles(k,2);
    fc = [1 0.8 0.8]; ec = [0.8 0.5 0.5]; lw = 1.0; 
    if type == 1 
        rectangle('Position', [cx-obstacles(k,3), cy-obstacles(k,3), obstacles(k,3)*2, obstacles(k,3)*2], 'Curvature', 1, 'FaceColor', fc, 'EdgeColor', ec, 'LineWidth', lw);
    else         
        w = obstacles(k,3); h = obstacles(k,4); theta = obstacles(k,5); R = [cos(theta) -sin(theta); sin(theta) cos(theta)];
        corners = [-w/2 -w/2 w/2 w/2; -h/2 h/2 h/2 -h/2]; rot_corners = R * corners;
        patch(rot_corners(1,:)+cx, rot_corners(2,:)+cy, fc, 'EdgeColor', ec, 'LineWidth', lw);
    end
end

h_intent  = plot(x_line, y_line, 'k--', 'LineWidth', 2); 
h_base    = plot(baseline_traj_x, baseline_traj_y, 'b-.', 'LineWidth', 1.5); 
h_ours    = plot(y_mod_x, y_mod_y, 'g-', 'LineWidth', 3); 

title(sprintf('TA-HDI-FMP (Alpha=%.1f) 避障对比', alpha));
legend([h_intent, h_base, h_ours], {'原始意图', 'Informed RRT*', 'TA-HDI-FMP 最终解'});

%% 辅助函数 (修复了 C1 致命缺陷)
function [rrt_path_conv, rrt_path_first, t_first, t_conv] = get_Informed_RRT_Star_path_monitored(start_pos, goal_pos, obstacles, rrt_inflation)
    t_start_rrt = tic; step_size = 1.5; r_neighbor = 4.0; max_iter = 8000;       
    num_obs = size(obstacles, 1); c_best = inf; c_min = norm(goal_pos - start_pos);
    x_center = (start_pos + goal_pos) / 2; dir = (goal_pos - start_pos) / c_min;
    angle = atan2(dir(2), dir(1)); C_mat = [cos(angle) -sin(angle); sin(angle) cos(angle)];
    
    % 修复项 C1: 显式初始化 [x, y, parent_idx, cost]
    tree = [start_pos(1), start_pos(2), 0, 0]; 
    
    goal_idx = -1; t_first = 0; rrt_path_first = []; found_first = false;
    x_min = min(start_pos(1), goal_pos(1)) - 20.0; x_max = max(start_pos(1), goal_pos(1)) + 20.0;
    y_min = min(start_pos(2), goal_pos(2)) - 20.0; y_max = max(start_pos(2), goal_pos(2)) + 20.0;
    
    for iter = 1:max_iter
        if c_best < inf
            r1 = c_best / 2; r2 = sqrt(c_best^2 - c_min^2) / 2; L_mat = [r1 0; 0 r2]; 
            r_rand = sqrt(rand()); theta_rand = 2*pi*rand();
            x_ball = [r_rand*cos(theta_rand); r_rand*sin(theta_rand)];
            rand_node = (C_mat * L_mat * x_ball + x_center')';
        else
            if rand < 0.2; rand_node = goal_pos;
            else; rand_node = [x_min + rand()*(x_max - x_min), y_min + rand()*(y_max - y_min)]; end
        end
        dist = sqrt((tree(:,1)-rand_node(1)).^2 + (tree(:,2)-rand_node(2)).^2);
        [~, nearest_idx] = min(dist); nearest_node = tree(nearest_idx, 1:2);
        theta_step = atan2(rand_node(2)-nearest_node(2), rand_node(1)-nearest_node(1));
        new_node = nearest_node + [step_size*cos(theta_step), step_size*sin(theta_step)];
        
        collision_flag = false;
        for k = 1:num_obs
            type = obstacles(k, 6); cx = obstacles(k,1); cy = obstacles(k,2);
            if type == 1 
                if norm(new_node - [cx, cy]) <= (obstacles(k,3) + rrt_inflation); collision_flag = true; break; end
            elseif type == 2 
                theta_obb = obstacles(k,5); hw = obstacles(k,3)/2 + rrt_inflation; hh = obstacles(k,4)/2 + rrt_inflation;
                dx = new_node(1) - cx; dy = new_node(2) - cy;
                lx = dx * cos(-theta_obb) - dy * sin(-theta_obb); ly = dx * sin(-theta_obb) + dy * cos(-theta_obb);
                if abs(lx) <= hw && abs(ly) <= hh; collision_flag = true; break; end
            end
        end
        if collision_flag; continue; end
        
        dist_to_all = sqrt((tree(:,1)-new_node(1)).^2 + (tree(:,2)-new_node(2)).^2);
        neighbor_indices = find(dist_to_all <= r_neighbor);
        best_parent_idx = nearest_idx; min_cost = tree(nearest_idx, 4) + step_size;
        for i = 1:length(neighbor_indices)
            idx = neighbor_indices(i); cost_temp = tree(idx, 4) + dist_to_all(idx);
            if cost_temp < min_cost; best_parent_idx = idx; min_cost = cost_temp; end
        end
        new_idx = size(tree, 1) + 1; tree(new_idx, :) = [new_node, best_parent_idx, min_cost];
        for i = 1:length(neighbor_indices)
            idx = neighbor_indices(i); cost_via_new = min_cost + dist_to_all(idx);
            if cost_via_new < tree(idx, 4); tree(idx, 3) = new_idx; tree(idx, 4) = cost_via_new; end
        end
        
        if norm(new_node - goal_pos) <= step_size
            cost_to_goal = min_cost + norm(new_node - goal_pos);
            if cost_to_goal < c_best
                c_best = cost_to_goal; goal_idx = new_idx;
                if ~found_first
                    t_first = toc(t_start_rrt); found_first = true;
                    curr_idx_f = goal_idx; path_f = goal_pos;
                    while curr_idx_f > 0
                        path_f = [tree(curr_idx_f, 1:2); path_f]; curr_idx_f = tree(curr_idx_f, 3);
                    end
                    rrt_path_first = path_f';
                end
            end
        end
    end
    t_conv = toc(t_start_rrt); 
    if ~found_first; rrt_path_conv = []; return; end
    curr_idx = goal_idx; path_c = goal_pos;
    while curr_idx > 0; path_c = [tree(curr_idx, 1:2); path_c]; curr_idx = tree(curr_idx, 3); end
    rrt_path_conv = path_c'; 
end