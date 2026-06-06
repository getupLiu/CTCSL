function [V_t, labels] = update_V_t(X_t, E_t, U_t)
% UPDATE_V_T 计算并更新多视图聚类的分配矩阵V_t（共享）
% 函数功能：
%   根据去噪后的数据（X-E）和视图特定基矩阵U，计算样本到聚类中心的距离，
%   通过最小距离分配聚类标签，并生成one-hot形式的分配矩阵V_t
% 输入参数：
%   X_t     - 细胞数组，V个视图的原始数据块，X_t{v}为第v个视图的特征矩阵，维度[特征数, 样本数Nt]
%   E_t     - 细胞数组，V个视图的噪声矩阵，E_t{v}维度与X_t{v}一致（去噪用）
%   U_t     - 细胞数组，V个视图的基矩阵，U_t{v}维度[特征数, 聚类数k]
% 输出参数：
%   V_t     - 分配矩阵（one-hot形式），维度[Nt, k]，每行仅有一个1，对应样本的聚类类别
%   labels  - 聚类标签向量，维度[Nt, 1]，labels(i)表示第i个样本的聚类类别

    % 1. 获取基础参数
    V = numel(X_t);          % 视图数量
    [~, Nt] = size(X_t{1});  % 当前块的样本数量（以第一个视图为准）
    k = size(U_t{1}, 2);     % 聚类类别数（以第一个视图的U为准）
    
    % 2. 初始化距离矩阵（Nt个样本 × k个聚类中心）
    dist_mat = zeros(Nt, k);
    
    % 3. 计算每个视图下样本到聚类中心的距离，并累加
    for v = 1:V
        % 计算去噪后的数据：Clean_X = X - E
        Clean_X = X_t{v} - E_t{v};
        
        % 距离公式优化：||a - b||² = a'a - 2a'b + b'b（避免直接矩阵相减，提升计算效率）
        % sum(Clean_X.^2, 1)' ：每个样本的特征平方和（Nt×1）
        % Clean_X' * U_t{v}   ：样本与聚类中心的内积（Nt×k）
        % sum(U_t{v}.^2, 1)   ：每个聚类中心的特征平方和（1×k）
        d = sum(Clean_X.^2, 1)' - 2 * Clean_X' * U_t{v} + sum(U_t{v}.^2, 1);
        
        % 累加所有视图的距离（多视图信息融合）
        dist_mat = dist_mat + d;
    end
    
    % 4. 分配聚类标签：每个样本选择距离最小的聚类中心
    [~, labels] = min(dist_mat, [], 2);
    
    % 5. 生成one-hot形式的分配矩阵V_t
    V_t = full(sparse(1:Nt, labels, 1, Nt, k));

end
