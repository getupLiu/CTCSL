function total_loss = calculate_objective(Xt, Ut, Vt, H_old, N_old, alpha,beta,lambda)
% 输入说明:
% Xt: 当前批次数据 (Cell array, 每个元素为 dv x nt)
% Ut: 当前批次基矩阵 (Cell array, 每个元素为 dv x k)
% Vt: 当前批次指示矩阵 (nt x k)
% H_old: 历史累计质心 (Cell array, 每个元素为 dv x k)
% N_old: 历史簇样本数向量 (1 x k)
    V_num = length(Xt);
    k = size(Vt, 2);
    
    total_loss = 0;
    
    % 预计算 Push 项需要的辅助矩阵 M (对角线为0，其余为1)
    M = ones(k, k) - eye(k);
    % 预计算 Pull 项需要的样本数权重对角阵
    DN = diag(N_old);

    for v = 1:V_num
        Xv = Xt{v};
        Uv = Ut{v};
        Hv = H_old{v};
        
        %% 1. 重构项: ||X - U*V'||_F^2
        % 使用 Frobenius 范数的平方计算重构误差
        reconstruction_term = norm(Xv - Uv * Vt', 'fro')^2;
        
        %% 2. Pull 项 (一阶对齐): alpha * sum(N_j * ||u_j - h_j||^2)
        % 矩阵形式: alpha * trace((U-H) * DN * (U-H)')
        diff_UH = Uv - Hv;
        pull_term = alpha * trace(diff_UH * DN * diff_UH');
        
        %% 3. Push 项 (二阶排斥): beta * sum_j(sum_l!=j (u_j' * h_l))
        % 矩阵形式: beta * trace(U' * H * M)
        % 其中 H*M 的第 j 列就是除了第 j 个之外所有历史质心的和
        push_term = beta * trace(Uv' * Hv * M);
        
        %% 4. 正则化项: lambda * ||U||_F^2
        reg_term = lambda * norm(Uv, 'fro')^2;
        
        % 累加该视图的损失
        total_loss = total_loss + (reconstruction_term + pull_term + push_term + reg_term);
    end
end
