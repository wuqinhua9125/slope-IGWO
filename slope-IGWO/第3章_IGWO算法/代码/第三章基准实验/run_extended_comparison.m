% RUN_EXTENDED_COMPARISON
%   Extended comparison: GWO / IGWO / CGWO / SMA / HHO on 12 representative
%   benchmark functions (30 agents, 500 iterations, 30 independent runs).
%   Results saved to the "数据" folder.

clear; clc; close all;

resdir = fullfile(fileparts(mfilename('fullpath')),'..','..','数据');
if ~exist(resdir,'dir'), mkdir(resdir); end

Functions = {'F1','F2','F3','F5','F7','F9','F10','F11','F12','F13','F21','F23'};

SearchAgents_no = 30;
Max_iter        = 500;
Runs            = 30;
Algorithms      = {'GWO','IGWO','CGWO','SMA','HHO'};

res = struct();
res.functions = Functions;
res.n_agents  = SearchAgents_no;
res.max_iter  = Max_iter;
res.runs      = Runs;
for a = 1:numel(Algorithms)
    res.(Algorithms{a}).bestHist = zeros(numel(Functions),Runs);
end

tStart = tic;
for a = 1:numel(Algorithms)
    alg = Algorithms{a};
    for k = 1:numel(Functions)
        F = Functions{k};
        [lb,ub,dim,fobj] = Get_Functions_details(F);
        for r = 1:Runs
            rng(r,'twister');
            switch alg
                case 'GWO',  [best,~,~] = GWO(SearchAgents_no,Max_iter,lb,ub,dim,fobj);
                case 'IGWO', [best,~,~] = IGWO(SearchAgents_no,Max_iter,lb,ub,dim,fobj);
                case 'CGWO', [best,~,~] = CGWO(SearchAgents_no,Max_iter,lb,ub,dim,fobj);
                case 'SMA',  [best,~,~] = SMA(SearchAgents_no,Max_iter,lb,ub,dim,fobj);
                case 'HHO',  [best,~,~] = HHO(SearchAgents_no,Max_iter,lb,ub,dim,fobj);
            end
            res.(alg).bestHist(k,r) = best;
        end
        fprintf('[%s] %s best=%.4e mean=%.4e std=%.4e (%.1f s)\n', ...
            alg, F, min(res.(alg).bestHist(k,:)), mean(res.(alg).bestHist(k,:)), ...
            std(res.(alg).bestHist(k,:)), toc(tStart));
    end
end

save(fullfile(resdir,'extended_comparison_results.mat'),'res');

fid = fopen(fullfile(resdir,'extended_comparison_stats.csv'),'w');
fprintf(fid,'Function,GWO_best,GWO_mean,GWO_std,IGWO_best,IGWO_mean,IGWO_std,CGWO_best,CGWO_mean,CGWO_std,SMA_best,SMA_mean,SMA_std,HHO_best,HHO_mean,HHO_std\n');
for k = 1:numel(Functions)
    line = Functions{k};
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

fprintf('Extended comparison done in %.1f s.\n', toc(tStart));
