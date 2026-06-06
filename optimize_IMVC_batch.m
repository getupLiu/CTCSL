function [Ut, Vt, H_new, N_new,n_sum] = optimize_IMVC_batch(Xt, H_old, N_old,n_sum, alpha,beta,lambda,k,t)
% 输入参数:
% Xt: 当前批次数据的 cell array, Xt{v} 为 dv x nt
% H_old: 历史累计质心的 cell array, H_old{v} 为 dv x k
% N_old: 历史各簇样本数量的向量, 1 x k

    % 初始化参数
    V_num = length(Xt); % 视图数量
    nt = size(Xt{1}, 2); % 当前批次样本数
    
    % 构建排斥项辅助矩阵 M (对角线为0，其余为1)
    M = ones(k, k) - eye(k);
    DN = diag(N_old);
    
    % 1. 初始化 Ut (可以使用上一个批次的 H_old 或随机初始化)
        % 初始化变量
    Ut = cell(1, V_num );
    for v = 1:V_num 
        X_v = Xt{v};
        X_v_kmeans = X_v';  % Nt×Dv（行样本，列特征）
        % kmeans聚类获取中心
        [~, C_v] = kmeans(X_v_kmeans, k, 'MaxIter', 50, 'Replicates', 5);
        % 转置中心为Dv×k，初始化U_t{v}
        Ut{v} = C_v';
    end
    if t==1
       H_old=Ut;
    end
    Vt = zeros(nt, k);

    % --- 2. 交替优化迭代 ---
    % 初始化损失值
    n_sum=n_sum+nt;
    
    %alpha=alpha;
    alpha=alpha*nt/n_sum;
    
    log_out=calculate_objective(Xt, Ut, Vt, H_old, N_old, alpha,beta,lambda);
    obj(1)=log_out;
    % 交替优化U和V直到收敛
    iter = 0;
    converge = 0;
    while iter < 50 && converge == 0
        
        %% --- 步骤 A: 固定 Ut, 更新 Vt (硬分配) ---
        % 计算所有视图下样本 i 到簇 j 的总距离
        dist_matrix = zeros(nt, k);
        for v = 1:V_num
            % 计算 ||xt_i - ut_j||^2 = |xt|^2 + |ut|^2 - 2*xt'*ut
            X_sq = sum(Xt{v}.^2, 1)'; % nt x 1
            U_sq = sum(Ut{v}.^2, 1);  % 1 x k
            dist_matrix = dist_matrix + (X_sq + U_sq - 2 * Xt{v}' * Ut{v});
        end
        
        % 根据最小距离分配标签 (s.t. sum(Vij)=1, Vij in {0,1})
        [~, labels] = min(dist_matrix, [], 2);
        Vt = full(sparse(1:nt, labels, 1, nt, k));
        
        %% --- 步骤 B: 固定 Vt, 更新 Ut^v (闭式解) ---
        % 根据求导公式: dJ/dUt = 2(Ut*Vt'*Vt - Xt*Vt) + 2*alpha*(Ut*DN - H_old*DN) + beta*H_old*M + 2*lambda*Ut = 0
        % 整理得: Ut * (Vt'*Vt + alpha*DN + lambda*I) = Xt*Vt + alpha*H_old*DN - (beta/2)*H_old*M
        
        VTV = Vt' * Vt;
        Common_Inverse = (VTV + alpha * DN + lambda * eye(k));
        
        for v = 1:V_num
            Term1 = Xt{v} * Vt;               % 对应当前批次重构
            Term2 = alpha * H_old{v} * DN;    % 对应第一阶对齐(Pull)
            Term3 = (beta / 2) * H_old{v} * M; % 对应第二阶排斥(Push)
            
            % 更新当前批次基矩阵
            Ut{v} = (Term1 + Term2 - Term3) / Common_Inverse;
        end
        
         % 计算新损失值，判断收敛
        log_out_new=calculate_objective(Xt, Ut, Vt, H_old, N_old, alpha,beta,lambda);  
        obj(iter+2)=log_out_new;
        % 收敛判断：损失相对变化小于阈值
        if abs((log_out_new - log_out) / log_out) < 0.01
            converge = 1;
        end
        log_out = log_out_new;
        iter = iter + 1;
    end

    %% --- 步骤 C: 更新历史统计量 ---
    N_current = sum(Vt, 1); 
    N_new = N_old + N_current;
    
    % 找到样本总数大于 0 的簇（避免除 0）
    idx = N_new > 0;
    
    H_new = cell(1, V_num);
    for v = 1:V_num
        % 初始化为旧质心（若 N_new 为 0，则保持不变）
        H_new{v} = H_old{v}; 
        
        % 仅对有样本的簇（idx 为 true 的列）进行更新
        % 注意：这里使用了 MATLAB 的隐式广播，省去了 repmat
        H_new{v}(:, idx) = (H_old{v}(:, idx) .* N_old(idx) + Xt{v} * Vt(:, idx)) ./ N_new(idx);
    end
end
