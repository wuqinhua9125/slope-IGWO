function [Fmin, xopt, gridF] = ref_exhaustive(cse, n1, n2, n3)
% Fine-grid exhaustive search refined by multi-start fminsearch
% -> high-precision reference solution.
    if nargin < 2, n1 = 35; n2 = 35; n3 = 35; end
    H = cse.H; L = H / tand(cse.beta);
    lb = [-0.5*H, -0.5*H, 0.5*H];
    ub = [L + H,  2.5*H,  3.0*H];
    cxs = linspace(lb(1), ub(1), n1);
    cys = linspace(lb(2), ub(2), n2);
    Rs  = linspace(lb(3), ub(3), n3);
    gridF = inf(n1, n2, n3);
    for i = 1:n1
        for j = 1:n2
            for k = 1:n3
                [F, valid] = bishop_fs(cxs(i), cys(j), Rs(k), cse, 50);
                if valid, gridF(i,j,k) = F; end
            end
        end
    end
    % multi-start refinement from the best grid points
    [sorted, order] = sort(gridF(:), 'ascend');
    nstart = min(20, numel(sorted));
    opts = optimset('TolX',1e-10,'TolFun',1e-12,'MaxIter',800, ...
        'MaxFunEvals', 2000, 'Display','off');
    Fmin = inf; xopt = zeros(1,3);
    for s = 1:nstart
        [ii, jj, kk] = ind2sub(size(gridF), order(s));
        x0 = [cxs(ii), cys(jj), Rs(kk)];
        xf = fminsearch(@(x) bishop_fs(x(1),x(2),x(3),cse,80), x0, opts);
        Ff = bishop_fs(xf(1), xf(2), xf(3), cse, 200);
        if Ff < Fmin
            Fmin = Ff; xopt = xf;
        end
    end
end
