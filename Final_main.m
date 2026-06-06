%% main.m
clear; clc;

addpath(genpath('.\'));
folderPath='Stream_data';
files=dir(fullfile(folderPath,'*.mat'));
warning('off','all')
for ii=1:length(files)
    currentFileName=files(ii).name;
    currentFilePath=fullfile(folderPath,currentFileName);
    data= load(currentFilePath);
    
    X=data.streamData;
    y=data.streamLabel;

    [T,view_num] = size(X);  % T批次数, view_num视图数
    k = length(unique(y{1}));
    % 获取样本数量n（假设第一批数据有代表性）
    n = size(X{1,1}, 1);
    % 参数设置
    alpha = 1;    % 历史信息权重
    beta = [1];    % 噪声稀疏权重
    lambda = [100];  % U的正则化权重
    
    % 运行算法
    [res,continual_res] = Run_Incremental_SMVC(X, y, T, view_num, k, 1,beta(1),lambda(1));

    
    % 提取指标：第1,2,3,4,7列对应ACC,NMI,PUR,Fscore,ARI
    final_results = res(end, [1,2,3,4,7]);  % 最后一行结果
    batch_results = res(1:T, [1,2,3,4,7]);  % 前T行结果
    continual_results=continual_res(1:T, [1,2,3,4,7]);
    
    
end