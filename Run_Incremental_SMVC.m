function [res,res_continual]= Run_Incremental_SMVC(X, y, T, view_num, k, alpha,beta,lambda)

    % 初始化
    labels_all = [];
    y_all = [];
    res = zeros(T+1, 8);
    res_continual=zeros(T, 8);
    end_n = 0;

    for t = 1:T
        fprintf('--- Processing batch t = %d ---\n', t);

        n = size(X{t,1}, 1);  % 当前批样本数

        % === 数据标准化 ===
        for i = 1:view_num
            X{t,i} = double(X{t,i});
            X{t,i} = mapstd(X{t,i}', 0, 1);  % 零均值单位方差
        end

        % === 第一批 ===
        if t == 1
            XX = [];
            for i = 1:view_num
                XX = [XX; X{t,i}];
                H_old{i}=[];
            end
            end_n = end_n + n;
            n_sum=0;
            N_old=zeros(1,k);
            % === 求解主模块 ===
            [U_t, V_t, H_new, N_new,n_sum] = optimize_IMVC_batch(X(t,:), H_old, N_old,n_sum, 0,0,lambda,k,t);
            [~,predit_y]= max(V_t');

            labels_all = [labels_all; predit_y'];
            y_all = [y_all; y{t}];
            res(t, :) = Clustering8Measure(y{t}, predit_y(1:n)');
            res_continual(t,:)=Clustering8Measure(y_all,labels_all);

        % === 后续批次 ===
        else
            [U_t, V_t, H_new, N_new,n_sum] = optimize_IMVC_batch(X(t,:), H_new, N_new,n_sum, alpha,beta,lambda,k,t);
            [~,predit_y] = max(V_t');

            labels_all = [labels_all; predit_y'];
            y_all = [y_all; y{t}];

            start_n = end_n + 1;
            end_n = end_n + n;
            
            res(t, :) = Clustering8Measure(y{t}, predit_y(1:n)');
            res_continual(t,:)=Clustering8Measure(y_all,labels_all);
     
            if t==T
                break;
            end
        end
    end

    % === 最终整体聚类结果 ===
    res(T+1, :) = Clustering8Measure(y_all, labels_all);
    fprintf('=== Incremental SMVC complete ===\n');

end
