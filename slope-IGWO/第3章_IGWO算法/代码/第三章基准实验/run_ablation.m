% RUN_ABLATION
%   Ablation study: GWO / GWO-N / GWO-DE / IGWO on the 23 standard benchmark
%   functions (30 agents, 500 iterations, 30 independent runs), same seed
%   sequence as run_benchmark.m. Results saved to the "数据" folder.
%
%   GWO-N  : nonlinear convergence factor only (no DE)
%   GWO-DE : DE/rand/1 mutation only (linear convergence factor)
%   IGWO   : both improvements

clear; clc; close all;

resdir = fullfile(fileparts(mfilename('fullpath')),'..','..','数据');
if ~exist(resdir,'dir'), mkdir(resdir); end

Functions = cell(23,1);
for k = 1:23, Functions{k} = sprintf('F%d',k); end

SearchAgents_no = 30;
Max_iter        = 500;
Runs            = 30;
Algorithms      = {'GWO','GWO_N','GWO_DE','IGWO'};

res = struct();
res.functions = Functions;
res.n_agents  = SearchAgents_no;
res.max_iter  = Max_iter;
res.runs      = Runs;
for a = 1:numel(Algorithms)
    res.(Algorithms{a}).bestHist = zeros(23,Runs);
end

tStart = tic;
for a = 1:numel(Algorithms)
    alg = Algorithms{a};
    for k = 1:23
        F = Functions{k};
        [lb,ub,dim,fobj] = Get_Functions_details(F);
        for r = 1:Runs
            rng(r,'twister');
            switch alg
                case 'GWO',    [best,~,~] = GWO(SearchAgents_no,Max_iter,lb,ub,dim,fobj);
                case 'GWO_N',  [best,~,~] = GWO_N(SearchAgents_no,Max_iter,lb,ub,dim,fobj);
                case 'GWO_DE', [best,~,~] = GWO_DE(SearchAgents_no,Max_iter,lb,ub,dim,fobj);
                case 'IGWO',   [best,~,~] = IGWO(SearchAgents_no,Max_iter,lb,ub,dim,fobj);
            end
            res.(alg).bestHist(k,r) = best;
        end
        fprintf('[%s] %s best=%.4e mean=%.4e std=%.4e (%.1f s)\n', ...
            alg, F, min(res.(alg).bestHist(k,:)), mean(res.(alg).bestHist(k,:)), ...
            std(res.(alg).bestHist(k,:)), toc(tStart));
    end
end

save(fullfile(resdir,'ablation_results.mat'),'res');

fid = fopen(fullfile(resdir,'ablation_stats.csv'),'w');
fprintf(fid,'Function,GWO_best,GWO_mean,GWO_std,GWO_N_best,GWO_N_mean,GWO_N_std,GWO_DE_best,GWO_DE_mean,GWO_DE_std,IGWO_best,IGWO_mean,IGWO_std\n');
for k = 1:23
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

fprintf('Ablation done in %.1f s.\n', toc(tStart));
