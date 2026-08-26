function res = optimize_ch5(cse, nruns, N, T, nslices)
% Run GWO / IGWO / PSO on one slope case; 30 independent runs each.
    if nargin < 2, nruns = 30; end
    if nargin < 3, N = 30; end
    if nargin < 4, T = 100; end
    if nargin < 5, nslices = 40; end

    H = cse.H; L = H / tand(cse.beta);
    lb = [-0.5*H, -0.5*H, 0.5*H];
    ub = [L + H,  2.5*H,  3.0*H];
    dim = 3;

    % fitness
    fobj = @(x) bishop_fs(x(1), x(2), x(3), cse, nslices);

    algos = {'GWO','IGWO','PSO'};
    res = struct();
    for a = 1:numel(algos)
        res.(algos{a}).bestF = inf;
        res.(algos{a}).bestX = zeros(1,3);
        res.(algos{a}).F = zeros(1, nruns);
        res.(algos{a}).conv = zeros(1, nruns);
        res.(algos{a}).time = zeros(1, nruns);
        res.(algos{a}).curve = zeros(T, nruns);
    end

    for run = 1:nruns
        rng(20260000 + run, 'twister');
        X0 = lb + rand(N, dim) .* (ub - lb);   % same initial population

        % ---------------- GWO ----------------
        X = X0;
        fit = zeros(N,1);
        for i = 1:N, fit(i) = fobj(X(i,:)); end
        [~, si] = sort(fit);
        alpha = X(si(1),:);   falpha = fit(si(1));
        beta  = X(si(2),:);   fbeta  = fit(si(2));
        delta = X(si(3),:);   fdelta = fit(si(3));
        curve = zeros(T,1); curve(1) = falpha;
        tic;
        for t = 1:T
            a = 2 - 2*(t/T);
            for i = 1:N
                for p = 1:3
                    if p == 1, Xp = alpha; elseif p == 2, Xp = beta; else, Xp = delta; end
                    r1 = rand; r2 = rand;
                    A = 2*a*r1 - a;  C = 2*r2;
                    D = abs(C*Xp - X(i,:));
                    if p == 1, X1 = Xp - A*D; elseif p == 2, X2 = Xp - A*D; else, X3 = Xp - A*D; end
                end
                Xn = (X1 + X2 + X3)/3;
                Xn = min(max(Xn, lb), ub);
                fn = fobj(Xn);
                if fn < fit(i)
                    X(i,:) = Xn; fit(i) = fn;
                end
                if fit(i) < falpha
                    fdelta = fbeta; delta = beta;
                    fbeta = falpha; beta = alpha;
                    falpha = fit(i); alpha = X(i,:);
                elseif fit(i) < fbeta
                    fdelta = fbeta; delta = beta;
                    fbeta = fit(i); beta = X(i,:);
                elseif fit(i) < fdelta
                    fdelta = fit(i); delta = X(i,:);
                end
            end
            curve(t) = falpha;
        end
        tGWO = toc;
        res.GWO.bestF = min(res.GWO.bestF, falpha);
        if falpha < res.GWO.bestF + 1e-12
            res.GWO.bestX = alpha; res.GWO.bestF = falpha;
        end
        res.GWO.F(run) = falpha;
        res.GWO.time(run) = tGWO;
        res.GWO.curve(:,run) = curve;
        res.GWO.conv(run) = find(curve <= 1.001*falpha + 1e-12, 1);
        if isempty(res.GWO.conv(run)), res.GWO.conv(run) = T; end

        % ---------------- IGWO ----------------
        X = X0;
        fit = zeros(N,1);
        for i = 1:N, fit(i) = fobj(X(i,:)); end
        [~, si] = sort(fit);
        alpha = X(si(1),:);   falpha = fit(si(1));
        beta  = X(si(2),:);   fbeta  = fit(si(2));
        delta = X(si(3),:);   fdelta = fit(si(3));
        curve = zeros(T,1); curve(1) = falpha;
        Fde = 0.5; CR = 0.9;
        tic;
        for t = 1:T
            a = 2 - 2*(t/T)^1.5;
            for i = 1:N
                for p = 1:3
                    if p == 1, Xp = alpha; elseif p == 2, Xp = beta; else, Xp = delta; end
                    r1 = rand; r2 = rand;
                    A = 2*a*r1 - a;  C = 2*r2;
                    D = abs(C*Xp - X(i,:));
                    if p == 1, X1 = Xp - A*D; elseif p == 2, X2 = Xp - A*D; else, X3 = Xp - A*D; end
                end
                Xn = (X1 + X2 + X3)/3;
                Xn = min(max(Xn, lb), ub);
                fn = fobj(Xn);
                if fn < fit(i)
                    X(i,:) = Xn; fit(i) = fn;
                end
                % DE/rand/1 embedded in the second half
                if t >= T/2
                    rp = randperm(N, 3);
                    if any(rp == i)
                        rp = randperm(N, 3);
                    end
                    v = X(rp(1),:) + Fde*(X(rp(2),:) - X(rp(3),:));
                    v = min(max(v, lb), ub);
                    jrand = randi(dim);
                    u = X(i,:);
                    mask = rand(1,dim) <= CR; mask(jrand) = true;
                    u(mask) = v(mask);
                    fu = fobj(u);
                    if fu < fit(i)
                        X(i,:) = u; fit(i) = fu;
                    end
                end
                if fit(i) < falpha
                    fdelta = fbeta; delta = beta;
                    fbeta = falpha; beta = alpha;
                    falpha = fit(i); alpha = X(i,:);
                elseif fit(i) < fbeta
                    fdelta = fbeta; delta = beta;
                    fbeta = fit(i); beta = X(i,:);
                elseif fit(i) < fdelta
                    fdelta = fit(i); delta = X(i,:);
                end
            end
            curve(t) = falpha;
        end
        tIGWO = toc;
        res.IGWO.bestF = min(res.IGWO.bestF, falpha);
        if falpha < res.IGWO.bestF + 1e-12
            res.IGWO.bestX = alpha; res.IGWO.bestF = falpha;
        end
        res.IGWO.F(run) = falpha;
        res.IGWO.time(run) = tIGWO;
        res.IGWO.curve(:,run) = curve;
        res.IGWO.conv(run) = find(curve <= 1.001*falpha + 1e-12, 1);
        if isempty(res.IGWO.conv(run)), res.IGWO.conv(run) = T; end

        % ---------------- PSO ----------------
        X = X0;
        V = zeros(N, dim);
        vmax = 0.2*(ub - lb);
        fit = zeros(N,1);
        for i = 1:N, fit(i) = fobj(X(i,:)); end
        pbest = X;  pfit = fit;
        [fgbest, gi] = min(pfit);
        gbest = X(gi,:);
        curve = zeros(T,1); curve(1) = fgbest;
        w0 = 0.9; w1 = 0.4; c1 = 2.0; c2 = 2.0;
        tic;
        for t = 1:T
            w = w0 - (w0 - w1)*(t/T);
            for i = 1:N
                r1 = rand(1,dim); r2 = rand(1,dim);
                V(i,:) = w*V(i,:) + c1*r1.*(pbest(i,:) - X(i,:)) + c2*r2.*(gbest - X(i,:));
                V(i,:) = min(max(V(i,:), -vmax), vmax);
                X(i,:) = min(max(X(i,:) + V(i,:), lb), ub);
                fn = fobj(X(i,:));
                if fn < pfit(i)
                    pfit(i) = fn; pbest(i,:) = X(i,:);
                end
                if pfit(i) < fgbest
                    fgbest = pfit(i); gbest = pbest(i,:);
                end
            end
            curve(t) = fgbest;
        end
        tPSO = toc;
        res.PSO.bestF = min(res.PSO.bestF, fgbest);
        if fgbest < res.PSO.bestF + 1e-12
            res.PSO.bestX = gbest; res.PSO.bestF = fgbest;
        end
        res.PSO.F(run) = fgbest;
        res.PSO.time(run) = tPSO;
        res.PSO.curve(:,run) = curve;
        res.PSO.conv(run) = find(curve <= 1.001*fgbest + 1e-12, 1);
        if isempty(res.PSO.conv(run)), res.PSO.conv(run) = T; end
    end

    for a = 1:numel(algos)
        nm = algos{a};
        res.(nm).meanF = mean(res.(nm).F);
        res.(nm).stdF  = std(res.(nm).F);
        res.(nm).meanConv = mean(res.(nm).conv);
        res.(nm).meanTime = mean(res.(nm).time);
    end
end
