function run_ch5_all()
% Driver: reference solutions + GWO/IGWO/PSO benchmark for Chapter 5.
    root = fullfile(fileparts(mfilename('fullpath')), '..');
    resdir = fullfile(root, '数据');
    if ~exist(resdir, 'dir'), mkdir(resdir); end
    cases = ch5_cases();

    logfid = fopen(fullfile(resdir, 'ch5_run_log.txt'), 'w');

    % ---- 1) reference solutions (exhaustive grid + local refinement) ----
    ncase = numel(cases);
    refF = zeros(1, ncase);
    refX = zeros(ncase, 3);
    for k = 1:ncase
        t0 = tic;
        [Fmin, xopt] = ref_exhaustive(cases(k), 25, 25, 25);
        refF(k) = Fmin; refX(k,:) = xopt;
        if cases(k).ref > 0
            d = (Fmin - cases(k).ref) / cases(k).ref;
        else
            d = NaN;
        end
        fprintf(logfid, '[REF] case %d: F=%.6f  cx=%.4f cy=%.4f R=%.4f  (%.1f s)\n', ...
            k, Fmin, xopt(1), xopt(2), xopt(3), toc(t0));
        fprintf('[REF] case %d: F=%.6f  rel.diff=%.4f  (%.1f s)\n', ...
            k, Fmin, d, toc(t0));
    end
    Tref = array2table([ (1:ncase)' refF' refX ], ...
        'VariableNames', {'case','F','cx','cy','R'});
    writetable(Tref, fullfile(resdir, 'refs.csv'));
    save(fullfile(resdir, 'refs.mat'), 'refF', 'refX');

    % ---- 2) algorithm benchmark (30 runs x 3 algorithms x 5 cases) ----
    algos = {'GWO','IGWO','PSO'};
    nruns = 30; N = 30; T = 100;
    Fbest = zeros(ncase, 3); Fmean = zeros(ncase, 3); Fstd = zeros(ncase, 3);
    Ffine = zeros(ncase, 3);
    Xbest = zeros(ncase, 3, 3); convM = zeros(ncase, 3); timeM = zeros(ncase, 3);
    curves = cell(ncase, 3);
    for k = 1:ncase
        t0 = tic;
        res = optimize_ch5(cases(k), nruns, N, T, 60);
        for a = 1:3
            nm = algos{a};
            Fbest(k,a) = res.(nm).bestF;
            Fmean(k,a) = res.(nm).meanF;
            Fstd(k,a)  = res.(nm).stdF;
            Xbest(k,a,:) = res.(nm).bestX;
            convM(k,a) = res.(nm).meanConv;
            timeM(k,a) = res.(nm).meanTime;
            curves{k,a} = res.(nm).curve;
            % fine re-evaluation of the best circle with 200 slices
            Ff = bishop_fs(res.(nm).bestX(1), res.(nm).bestX(2), ...
                res.(nm).bestX(3), cases(k), 200);
            Ffine(k,a) = Ff;
            fprintf(logfid, ...
                '[%s] case %d: best=%.6f best200=%.6f mean=%.6f std=%.6f conv=%.1f time=%.2fs\n', ...
                nm, k, Fbest(k,a), Ff, Fmean(k,a), Fstd(k,a), convM(k,a), timeM(k,a));
        end
        fprintf('[RUN] case %d done in %.1f s\n', k, toc(t0));
    end
    save(fullfile(resdir, 'ch5_results.mat'), 'Fbest','Fmean','Fstd','Ffine','Xbest', ...
        'convM','timeM','curves','cases','refF','refX');

    % CSV: per-case per-algorithm summary
    rows = cell(ncase*3, 1); ci = 0;
    for k = 1:ncase
        for a = 1:3
            ci = ci + 1;
            rows{ci} = struct('case',k,'algo',algos{a}, ...
                'best',Fbest(k,a),'best200',Ffine(k,a),'mean',Fmean(k,a),'std',Fstd(k,a), ...
                'cx',Xbest(k,a,1),'cy',Xbest(k,a,2),'R',Xbest(k,a,3), ...
                'conv',convM(k,a),'time',timeM(k,a));
        end
    end
    Tsum = struct2table([rows{:}]);
    writetable(Tsum, fullfile(resdir, 'ch5_summary.csv'));

    % CSV: mean convergence curves
    for k = 1:ncase
        M = zeros(T, 3);
        for a = 1:3
            M(:,a) = mean(curves{k,a}, 2);
        end
        Tc = array2table([ (1:T)' M ], 'VariableNames', {'iter','GWO','IGWO','PSO'});
        writetable(Tc, fullfile(resdir, sprintf('curve_case%d.csv', k)));
    end

    fclose(logfid);
    fprintf('ALL DONE\n');
end
