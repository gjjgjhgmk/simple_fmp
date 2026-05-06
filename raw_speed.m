%% =========================================================================
%  TA-HDI-FMP vs Informed RRT* (Rewire, Convergence-Stop)
%  Focus: strict time decomposition for optimization-stage comparison.
% =========================================================================
clear; clc; close all;

%% 1. Offline intent learning: train FMP model
disp('1. Training offline FMP model...');
demoLen = 100;
demo_dt = 0.1;
alpha = 0.1;

x_line = linspace(0, 100, demoLen);
y_line = 50 + 30 * sin(x_line * pi / 50);
my_demos{1}.pos = [x_line; y_line];

[Data, demo_dura] = demo_processing(my_demos, demoLen, demo_dt, alpha);

N_C = 20;
[C_x, pInvCov_x, p1_u_x] = fuzzymodellingCandGK(Data(1:3,:), demoLen, N_C, 30, 30);
[C_y, pInvCov_y, p1_u_y] = fuzzymodellingCandGK(Data([1 2 4],:), demoLen, N_C, 30, 30);

dt = 0.01;
timeinput = dt:dt:demoLen*demo_dt;
N_Data = length(timeinput);

%% 2. Environment setup: random obstacles
disp('2. Generating random obstacle field...');
num_obs_target = 30;
obstacles = zeros(num_obs_target, 6); % [x, y, s1, s2, theta, type]
min_gap = 1.0;
rng(2025);
count = 0;
max_tries = 20000;
tries = 0;

while count < num_obs_target && tries < max_tries
    tries = tries + 1;
    obs_x = 10 + 80 * rand();
    obs_y = 10 + 80 * rand();
    obs_type = randi([1, 2]);

    if obs_type == 1
        obs_r = 2 + 3 * rand();
        current_radius = obs_r;
        new_obs = [obs_x, obs_y, obs_r, 0, 0, 1];
    else
        obs_w = 4 + 6 * rand();
        obs_h = 2 + 5 * rand();
        obs_theta = rand() * pi;
        current_radius = sqrt((obs_w/2)^2 + (obs_h/2)^2);
        new_obs = [obs_x, obs_y, obs_w, obs_h, obs_theta, 2];
    end

    overlap = false;
    for j = 1:count
        if obstacles(j, 6) == 1
            r_exist = obstacles(j, 3);
        else
            r_exist = sqrt((obstacles(j,3)/2)^2 + (obstacles(j,4)/2)^2);
        end
        if norm([obs_x, obs_y] - obstacles(j, 1:2)) < (current_radius + r_exist + min_gap)
            overlap = true;
            break;
        end
    end

    if ~overlap
        count = count + 1;
        obstacles(count, :) = new_obs;
    end
end

num_obs = count;
rrt_inflation = 0.5;
safe_margin = 0.5;

%% 3. Online obstacle handling: detection + Informed RRT* local planning
disp('3. Running collision detection + Informed RRT* (Rewire, Convergence-Stop)...');
total_t_first = 0;
total_t_conv = 0;
danger_indices = [];

for k = 1:num_obs
    type = obstacles(k, 6);
    cx = obstacles(k,1);
    cy = obstacles(k,2);

    for j = 1:demoLen
        px = x_line(j);
        py = y_line(j);

        if type == 1
            if norm([px-cx, py-cy]) < (obstacles(k,3) + safe_margin)
                danger_indices = [danger_indices, j];
            end
        else
            theta = obstacles(k,5);
            w = obstacles(k,3)/2 + safe_margin;
            h = obstacles(k,4)/2 + safe_margin;
            dx = px - cx;
            dy = py - cy;
            lx = dx * cos(-theta) - dy * sin(-theta);
            ly = dx * sin(-theta) + dy * cos(-theta);
            if abs(lx) < w && abs(ly) < h
                danger_indices = [danger_indices, j];
            end
        end
    end
end

danger_indices = unique(sort(danger_indices));

all_via_points = [];
all_via_times = [];
baseline_traj_x = [];
baseline_traj_y = [];
last_intent_idx = 1;

if ~isempty(danger_indices)
    segments = {};
    curr_seg = danger_indices(1);

    for i = 2:length(danger_indices)
        if danger_indices(i) - danger_indices(i-1) > 10
            segments{end+1} = curr_seg;
            curr_seg = danger_indices(i);
        else
            curr_seg = [curr_seg, danger_indices(i)];
        end
    end
    segments{end+1} = curr_seg;

    for s = 1:length(segments)
        seg = segments{s};
        idx_start = max(1, seg(1) - 4);
        idx_goal = min(demoLen, seg(end) + 4);
        local_start = [x_line(idx_start), y_line(idx_start)];
        local_goal = [x_line(idx_goal), y_line(idx_goal)];

        [rrt_path_conv, rrt_path_first, t_first, t_conv] = get_Informed_RRT_Star_path_monitored(local_start, local_goal, obstacles, rrt_inflation);
        if isempty(rrt_path_conv)
            continue;
        end

        total_t_first = total_t_first + t_first;
        total_t_conv = total_t_conv + t_conv;

        baseline_traj_x = [baseline_traj_x, x_line(last_intent_idx : idx_start-1), rrt_path_conv(1,:)];
        baseline_traj_y = [baseline_traj_y, y_line(last_intent_idx : idx_start-1), rrt_path_conv(2,:)];
        last_intent_idx = idx_goal + 1;

        dense_path = [];
        interp_dist = 0.2;
        for p = 1:(size(rrt_path_first,2)-1)
            pt1 = rrt_path_first(:, p);
            pt2 = rrt_path_first(:, p+1);
            num_interp = max(2, ceil(norm(pt2 - pt1) / interp_dist));
            xx = linspace(pt1(1), pt2(1), num_interp);
            yy = linspace(pt1(2), pt2(2), num_interp);
            if p < size(rrt_path_first,2)-1
                dense_path = [dense_path, [xx(1:end-1); yy(1:end-1)]];
            else
                dense_path = [dense_path, [xx; yy]];
            end
        end

        t_start = idx_start * demo_dt;
        t_goal = idx_goal * demo_dt;
        dist_accum = [0, cumsum(sqrt(sum(diff(dense_path, 1, 2).^2, 1)))];
        t_local = t_start + (dist_accum / max(eps, dist_accum(end))) * (t_goal - t_start);

        valid_t_mask = (t_local > t_start + 0.05) & (t_local < t_goal - 0.05);
        all_via_points = [all_via_points, dense_path(:, valid_t_mask)];
        all_via_times = [all_via_times, t_local(valid_t_mask)];
    end
end

baseline_traj_x = [baseline_traj_x, x_line(last_intent_idx : end)];
baseline_traj_y = [baseline_traj_y, y_line(last_intent_idx : end)];

%% 4. Algebraic smooth modulation: TA-HDI-FMP
disp('4. Running algebraic FMP smooth modulation...');
t_start_fmp = tic;
if ~isempty(all_via_points)
    [all_via_times, unique_idx] = unique(all_via_times);
    all_via_points = all_via_points(:, unique_idx);

    via_time_scaled = (demoLen*demo_dt*demo_dura) * (all_via_times / (demoLen*demo_dt));
    y_mod_x = fuzregre_modulation_yout(timeinput, demo_dura, alpha, N_Data, N_C, C_x, pInvCov_x, p1_u_x, [1 2], [3], via_time_scaled, all_via_points(1,:), 1);
    y_mod_y = fuzregre_modulation_yout(timeinput, demo_dura, alpha, N_Data, N_C, C_y, pInvCov_y, p1_u_y, [1 2], [3], via_time_scaled, all_via_points(2,:), 1);
else
    y_mod_x = x_line;
    y_mod_y = y_line;
end
t_fmp_optimize = toc(t_start_fmp);

%% 5. Quantitative report: strict time decomposition + jerk
disp('5. Computing quantitative report...');
t_explore = total_t_first;
t_optimize_rrt = total_t_conv - total_t_first;
speedup_opt = t_optimize_rrt / max(t_fmp_optimize, eps);

dist_base = [0, cumsum(sqrt(diff(baseline_traj_x).^2 + diff(baseline_traj_y).^2))];
dist_query = linspace(0, dist_base(end), N_Data);
base_x_eval = interp1(dist_base, baseline_traj_x, dist_query, 'linear');
base_y_eval = interp1(dist_base, baseline_traj_y, dist_query, 'linear');
j_rrt = sum(sum(diff(diff(diff([base_x_eval; base_y_eval], 1, 2)/dt, 1, 2)/dt, 1, 2).^2, 1))*dt;

j_ours = sum(sum(diff(diff(diff([y_mod_x; y_mod_y], 1, 2)/dt, 1, 2)/dt, 1, 2).^2, 1))*dt;

disp('================================================================');
disp('   TA-HDI-FMP vs Informed RRT* (Rewire, Convergence-Stop)');
disp('================================================================');
fprintf('[Time Decomposition]\n');
fprintf(' - T_explore (shared first-solution stage): %.1f ms\n', t_explore * 1000);
fprintf(' - T_rrt_opt (RRT* optimize stage): %.1f ms\n', t_optimize_rrt * 1000);
fprintf(' - T_fmp_opt (FMP optimize stage): %.1f ms\n', t_fmp_optimize * 1000);
fprintf(' - Speedup_opt = T_rrt_opt / T_fmp_opt: %.2f x\n\n', speedup_opt);
fprintf('[Dynamic Smoothness]\n');
fprintf(' - Informed RRT* (Rewire, Convergence-Stop) Jerk: %.2e\n', j_rrt);
fprintf(' - TA-HDI-FMP Jerk: %.2e\n', j_ours);
fprintf(' - Smoothness gain (J_rrt / J_fmp): %.2f x\n', j_rrt / max(j_ours, eps));
disp('================================================================');

%% 6. Visualization
figure('Name', 'Trajectory Comparison', 'Position', [100, 100, 800, 600], 'Color', 'w');
hold on; grid on; axis equal;
for k = 1:num_obs
    fc = [1 0.8 0.8];
    ec = [0.8 0.5 0.5];
    if obstacles(k, 6) == 1
        rectangle('Position', [obstacles(k,1)-obstacles(k,3), obstacles(k,2)-obstacles(k,3), obstacles(k,3)*2, obstacles(k,3)*2], 'Curvature', 1, 'FaceColor', fc, 'EdgeColor', ec);
    else
        w = obstacles(k,3); h = obstacles(k,4); theta = obstacles(k,5);
        R = [cos(theta) -sin(theta); sin(theta) cos(theta)];
        c = [-w/2 -w/2 w/2 w/2; -h/2 h/2 h/2 -h/2];
        rc = R*c;
        patch(rc(1,:)+obstacles(k,1), rc(2,:)+obstacles(k,2), fc, 'EdgeColor', ec);
    end
end

h1 = plot(x_line, y_line, 'k--', 'LineWidth', 1.5);
h2 = plot(baseline_traj_x, baseline_traj_y, 'b-.', 'LineWidth', 1.2);
h3 = plot(y_mod_x, y_mod_y, 'g-', 'LineWidth', 2.5);
if ~isempty(all_via_points)
    h4 = plot(all_via_points(1,:), all_via_points(2,:), 'r.', 'MarkerSize', 8);
    legend([h1 h2 h3 h4], {'Nominal Intent', 'Informed RRT* (Rewire, Convergence-Stop)', 'TA-HDI-FMP', 'FMP Via Points'}, 'Location', 'best');
else
    legend([h1 h2 h3], {'Nominal Intent', 'Informed RRT* (Rewire, Convergence-Stop)', 'TA-HDI-FMP'}, 'Location', 'best');
end
title('Obstacle Avoidance Trajectory Comparison');

figure('Name', 'Time Decomposition', 'Position', [950, 100, 560, 420], 'Color', 'w');
bar_data = [t_explore*1000, t_optimize_rrt*1000; t_explore*1000, t_fmp_optimize*1000];
bar(bar_data, 'stacked');
set(gca, 'XTickLabel', {'Informed RRT* (Rewire, Conv-Stop)', 'Informed-RRT* + TA-HDI-FMP'});
ylabel('Planning Latency (ms)');
title('Time Decomposition: Exploration vs Optimization');
legend({'Exploration (T_explore)', 'Optimization'}, 'Location', 'northwest');
grid on;

%% Helper functions
function [rrt_path_conv, rrt_path_first, t_first, t_conv] = get_Informed_RRT_Star_path_monitored(start_pos, goal_pos, obstacles, rrt_inflation)
    t_start_rrt = tic;
    step_size = 1.5;
    r_neighbor = 4.0;
    max_iter = 6000;

    % convergence-stop config
    W = 200;
    epsilon_rel = 1e-3;
    M = 3;
    lambda_k = 0.15;
    conv_hits = 0;

    num_obs = size(obstacles, 1);
    c_best = inf;
    c_min = norm(goal_pos - start_pos);
    x_center = (start_pos + goal_pos) / 2;
    dir = (goal_pos - start_pos) / max(c_min, eps);
    angle = atan2(dir(2), dir(1));
    C_mat = [cos(angle) -sin(angle); sin(angle) cos(angle)];

    tree = [start_pos(1), start_pos(2), 0, 0]; % [x, y, parent, cost]
    goal_idx = -1;
    t_first = 0;
    rrt_path_first = [];
    found_first = false;

    x_min = min(start_pos(1), goal_pos(1)) - 20;
    x_max = max(start_pos(1), goal_pos(1)) + 20;
    y_min = min(start_pos(2), goal_pos(2)) - 20;
    y_max = max(start_pos(2), goal_pos(2)) + 20;

    best_J_hist = inf(1, max_iter);
    stop_reason = 'max_iter_guard';
    iter_end = max_iter;

    for iter = 1:max_iter
        if c_best < inf
            r1 = c_best / 2;
            r2 = sqrt(max(c_best^2 - c_min^2, eps)) / 2;
            L_mat = [r1 0; 0 r2];
            r_rand = sqrt(rand());
            theta_rand = 2*pi*rand();
            x_ball = [r_rand*cos(theta_rand); r_rand*sin(theta_rand)];
            rand_node = (C_mat * L_mat * x_ball + x_center')';
        else
            if rand < 0.2
                rand_node = goal_pos;
            else
                rand_node = [x_min + rand()*(x_max - x_min), y_min + rand()*(y_max - y_min)];
            end
        end

        dist = sqrt((tree(:,1)-rand_node(1)).^2 + (tree(:,2)-rand_node(2)).^2);
        [~, nearest_idx] = min(dist);
        nearest_node = tree(nearest_idx, 1:2);
        theta_step = atan2(rand_node(2)-nearest_node(2), rand_node(1)-nearest_node(1));
        new_node = nearest_node + [step_size*cos(theta_step), step_size*sin(theta_step)];

        if ~is_point_collision_free(new_node, obstacles, rrt_inflation) || ...
           ~is_edge_collision_free(nearest_node, new_node, obstacles, rrt_inflation)
            if iter > 1
                best_J_hist(iter) = best_J_hist(iter-1);
            end
            continue;
        end

        dist_to_all = sqrt((tree(:,1)-new_node(1)).^2 + (tree(:,2)-new_node(2)).^2);
        neighbor_indices = find(dist_to_all <= r_neighbor);

        % choose parent
        best_parent_idx = nearest_idx;
        min_cost = tree(nearest_idx, 4) + dist_to_all(nearest_idx);
        for i = 1:length(neighbor_indices)
            idx = neighbor_indices(i);
            cost_temp = tree(idx, 4) + dist_to_all(idx);
            if cost_temp < min_cost && is_edge_collision_free(tree(idx,1:2), new_node, obstacles, rrt_inflation)
                best_parent_idx = idx;
                min_cost = cost_temp;
            end
        end

        new_idx = size(tree, 1) + 1;
        tree(new_idx, :) = [new_node, best_parent_idx, min_cost];

        % rewiring
        for i = 1:length(neighbor_indices)
            idx = neighbor_indices(i);
            if idx == best_parent_idx
                continue;
            end
            cost_via_new = min_cost + norm(tree(idx,1:2) - new_node);
            if cost_via_new < tree(idx, 4) && is_edge_collision_free(new_node, tree(idx,1:2), obstacles, rrt_inflation)
                tree(idx, 3) = new_idx;
                tree(idx, 4) = cost_via_new;
            end
        end

        if norm(new_node - goal_pos) <= step_size && is_edge_collision_free(new_node, goal_pos, obstacles, rrt_inflation)
            cost_to_goal = min_cost + norm(new_node - goal_pos);
            if cost_to_goal < c_best
                c_best = cost_to_goal;
                goal_idx = new_idx;
                if ~found_first
                    t_first = toc(t_start_rrt);
                    found_first = true;
                    rrt_path_first = backtrack_path(tree, goal_idx, goal_pos);
                end
            end
        end

        if found_first
            best_path_now = backtrack_path(tree, goal_idx, goal_pos);
            best_J_hist(iter) = path_objective(best_path_now, lambda_k);

            if mod(iter, W) == 0 && iter >= 2*W
                J_prev = best_J_hist(iter - W);
                J_curr = best_J_hist(iter);
                rel_improve = (J_prev - J_curr) / max(J_prev, eps);

                if rel_improve < epsilon_rel
                    conv_hits = conv_hits + 1;
                else
                    conv_hits = 0;
                end

                if conv_hits >= M
                    stop_reason = 'converged';
                    iter_end = iter;
                    break;
                end
            end
        elseif iter > 1
            best_J_hist(iter) = best_J_hist(iter-1);
        end
    end

    t_conv = toc(t_start_rrt);
    if ~found_first
        fprintf('[RRT* monitor] stop=max_iter_guard, iter=%d, no feasible path found.\n', max_iter);
        rrt_path_conv = [];
        return;
    end

    rrt_path_conv = backtrack_path(tree, goal_idx, goal_pos);
    if strcmp(stop_reason, 'converged')
        fprintf('[RRT* monitor] stop=converged, iter=%d, t_first=%.1fms, t_conv=%.1fms\n', iter_end, t_first*1000, t_conv*1000);
    else
        fprintf('[RRT* monitor] stop=max_iter_guard, iter=%d, t_first=%.1fms, t_conv=%.1fms\n', max_iter, t_first*1000, t_conv*1000);
    end
end

function path = backtrack_path(tree, goal_idx, goal_pos)
    curr_idx = goal_idx;
    path = goal_pos;
    while curr_idx > 0
        path = [tree(curr_idx, 1:2); path];
        curr_idx = tree(curr_idx, 3);
    end
    path = path';
end

function J = path_objective(path_xy, lambda_k)
    if size(path_xy, 2) < 2
        J = inf;
        return;
    end

    seg = diff(path_xy, 1, 2);
    seg_len = sqrt(sum(seg.^2, 1));
    L = sum(seg_len);

    if size(seg, 2) < 2
        J = L;
        return;
    end

    theta = atan2(seg(2,:), seg(1,:));
    dtheta = diff(theta);
    dtheta = atan2(sin(dtheta), cos(dtheta));
    J = L + lambda_k * sum(abs(dtheta));
end

function ok = is_point_collision_free(pt, obstacles, rrt_inflation)
    ok = true;
    for k = 1:size(obstacles, 1)
        type = obstacles(k, 6);
        cx = obstacles(k,1);
        cy = obstacles(k,2);

        if type == 1
            if norm(pt - [cx, cy]) <= (obstacles(k,3) + rrt_inflation)
                ok = false;
                return;
            end
        else
            theta_obb = obstacles(k,5);
            hw = obstacles(k,3)/2 + rrt_inflation;
            hh = obstacles(k,4)/2 + rrt_inflation;
            dx = pt(1) - cx;
            dy = pt(2) - cy;
            lx = dx * cos(-theta_obb) - dy * sin(-theta_obb);
            ly = dx * sin(-theta_obb) + dy * cos(-theta_obb);
            if abs(lx) <= hw && abs(ly) <= hh
                ok = false;
                return;
            end
        end
    end
end

function ok = is_edge_collision_free(p1, p2, obstacles, rrt_inflation)
    edge_len = norm(p2 - p1);
    num_samples = max(2, ceil(edge_len / 0.5));
    ok = true;
    for s = 0:num_samples
        ratio = s / num_samples;
        p = p1 + ratio * (p2 - p1);
        if ~is_point_collision_free(p, obstacles, rrt_inflation)
            ok = false;
            return;
        end
    end
end