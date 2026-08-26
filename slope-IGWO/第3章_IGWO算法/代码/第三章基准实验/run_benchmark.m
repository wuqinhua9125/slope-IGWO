% RUN_BENCHMARK
%   Benchmark GWO / IGWO / PSO / GA on the 23 standard test functions
%   (same setting as main.m: 30 search agents, 500 iterations), 30
%   independent runs per function per algorithm. Results are saved into
%   the "results" folder (MAT + CSV).

clear; clc; close all;

resdir = fullfile(fileparts(mfilename('fullpath')),'..','..','数据');
if ~exist(resdir,'dir')
    mkdir(resdir);
end
diary(fullfile(resdir,'run_log.txt'));
diary on;

Functions = cell(23,1);
for k = 1:23
    Functions{k} = sprintf('F%d',k);
end

SearchAgents_no = 30;
Max_iter        = 500;
Runs            = 30;
Algorithms      = {'GWO','PSO','GA','IGWO'};

res = struct();
res.functions = Functions;
res.n_agents  = SearchAgents_no;
res.max_iter  = Max_iter;
res.runs      = Runs;

for a = 1:numel(Algorithms)
    alg = Algorithms{a};
    res.(alg).bestHist   = zeros(23,Runs);   % best-so-far at the end of each run
    res.(alg).curveMean  = zeros(23,Max_iter); % mean convergence curve
    res.(alg).curveStd   = zeros(23,Max_iter); % std of convergence curve
end

tStart = tic;
for a = 1:numel(Algorithms)
    alg = Algorithms{a};
    for k = 1:23
        F = Functions{k};
        [lb,ub,dim,fobj] = Get_Functions_details(F);
        curve_mat = zeros(Runs,Max_iter);
        for r = 1:Runs
            rng(r,'twister');   % same seed sequence for every algorithm/run
            switch alg
                case 'GWO'
                    [best,~,curve] = GWO(SearchAgents_no,Max_iter,lb,ub,dim,fobj);
                case 'IGWO'
                    [best,~,curve] = IGWO(SearchAgents_no,Max_iter,lb,ub,dim,fobj);
                case 'PSO'
                    [best,~,curve] = PSO(SearchAgents_no,Max_iter,lb,ub,dim,fobj);
                case 'GA'
                    [best,~,curve] = RealGA(SearchAgents_no,Max_iter,lb,ub,dim,fobj);
            end
            res.(alg).bestHist(k,r) = best;
            curve_mat(r,:) = curve;
        end
        res.(alg).curveMean(k,:) = mean(curve_mat,1);
        res.(alg).curveStd(k,:)  = std(curve_mat,0,1);
        fprintf('[%s] %s  best=%.4e  mean=%.4e  std=%.4e  (%.1f s elapsed)\n', ...
            alg, F, min(res.(alg).bestHist(k,:)), mean(res.(alg).bestHist(k,:)), ...
            std(res.(alg).bestHist(k,:)), toc(tStart));
    end
end

% ---- pairwise Welch t-tests: IGWO vs GWO / PSO / GA ----
pv.IGWO_GWO = zeros(23,1);
pv.IGWO_PSO = zeros(23,1);
pv.IGWO_GA  = zeros(23,1);
for k = 1:23
    pv.IGWO_GWO(k) = welch_ttest2(res.IGWO.bestHist(k,:), res.GWO.bestHist(k,:));
    pv.IGWO_PSO(k) = welch_ttest2(res.IGWO.bestHist(k,:), res.PSO.bestHist(k,:));
    pv.IGWO_GA(k)  = welch_ttest2(res.IGWO.bestHist(k,:), res.GA.bestHist(k,:));
end
res.pv = pv;

save(fullfile(resdir,'benchmark_results.mat'),'res');

% ---- export CSV tables ----
fid = fopen(fullfile(resdir,'results_stats.csv'),'w');
fprintf(fid,'Function,GWO_best,GWO_mean,GWO_std,PSO_best,PSO_mean,PSO_std,GA_best,GA_mean,GA_std,IGWO_best,IGWO_mean,IGWO_std\n');
for k = 1:23
    line = sprintf('%s',Functions{k});
    for a = 1:numel(Algorithms)
        alg = Algorithms{a};
        b = min(res.(alg).bestHist(k,:));
        m = mean(res.(alg).bestHist(k,:));
        s = std(res.(alg).bestHist(k,:));
        line = sprintf('%s,%.6e,%.6e,%.6e',line,b,m,s);
    end
    fprintf(fid,'%s\n',line);
end
fclose(fid);

fid = fopen(fullfile(resdir,'results_ttest.csv'),'w');
fprintf(fid,'Function,p_IGWO_vs_GWO,p_IGWO_vs_PSO,p_IGWO_vs_GA\n');
for k = 1:23
    fprintf(fid,'%s,%.6e,%.6e,%.6e\n',Functions{k},pv.IGWO_GWO(k),pv.IGWO_PSO(k),pv.IGWO_GA(k));
end
fclose(fid);

fprintf('All done in %.1f s.\n',toc(tStart));
diary off;
