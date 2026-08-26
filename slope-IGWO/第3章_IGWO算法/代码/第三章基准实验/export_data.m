% EXPORT_DATA : export convergence curves and per-run best values to CSV
%   for figure generation.

resdir = fullfile(fileparts(mfilename('fullpath')),'..','..','数据');
load(fullfile(resdir,'benchmark_results.mat'),'res');

Algorithms = {'GWO','PSO','GA','IGWO'};
nF = 23; nIter = res.max_iter; nRun = res.runs;

% convergence curves: long format
fid = fopen(fullfile(resdir,'curves.csv'),'w');
fprintf(fid,'Function,Algorithm,Iteration,Mean,Std\n');
for k = 1:nF
    F = res.functions{k};
    for a = 1:numel(Algorithms)
        alg = Algorithms{a};
        for t = 1:nIter
            fprintf(fid,'%s,%s,%d,%.8e,%.8e\n',F,alg,t, ...
                res.(alg).curveMean(k,t), res.(alg).curveStd(k,t));
        end
    end
end
fclose(fid);

% per-run best values: wide format
fid = fopen(fullfile(resdir,'best_hist.csv'),'w');
fprintf(fid,'Function,Run,GWO,PSO,GA,IGWO\n');
for k = 1:nF
    F = res.functions{k};
    for r = 1:nRun
        fprintf(fid,'%s,%d,%.8e,%.8e,%.8e,%.8e\n',F,r, ...
            res.GWO.bestHist(k,r), res.PSO.bestHist(k,r), ...
            res.GA.bestHist(k,r), res.IGWO.bestHist(k,r));
    end
end
fclose(fid);

disp('export done');
