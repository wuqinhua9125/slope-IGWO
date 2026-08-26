function [F, valid, info] = bishop_fs(cx, cy, R, cse, nslices)
% Simplified Bishop method for a circular slip surface.
% Returns F (penalty 100 if invalid), valid flag and info struct with
% entry/exit points and slice arrays.
    if nargin < 5, nslices = 60; end
    H  = cse.H;  beta = cse.beta;  gam = cse.gam;
    c  = cse.c;  phi = cse.phi;
    L  = H / tand(beta);
    tandphi = tand(phi);

    F = 100.0; valid = false;
    info = struct('x1',[], 'x2',[], 'xs',[], 'ys',[]);

    % Ground surface
    yg = @(x) x .* tand(beta) .* (x >= 0 & x <= L) + H .* (x > L);

    % Find intersections of circle and ground surface
    g = @(x) (x - cx).^2 + (yg(x) - cy).^2 - R^2;
    xs = linspace(cx - R, cx + R, 4000);
    gv = g(xs);
    sgn = sign(gv);
    idx = find(diff(sgn) ~= 0);
    if isempty(idx), return; end
    xroots = zeros(size(idx));
    for k = 1:numel(idx)
        a = xs(idx(k)); b = xs(idx(k)+1);
        try
            xroots(k) = fzero(g, [a b]);
        catch
            xroots(k) = (a + b) / 2;
        end
    end
    % Keep roots inside the considered domain
    xroots = xroots(xroots > cx - R + 1e-6 & xroots < cx + R - 1e-6);
    if numel(xroots) < 2, return; end
    x1 = min(xroots); x2 = max(xroots);

    % Valid circle must cut the slope face / toe region and lie below ground
    if x1 >= L - 1e-9 || x2 <= 1e-9, return; end
    if x2 - x1 < 0.1 * H, return; end

    % Slices
    dx = (x2 - x1) / nslices;
    xm = x1 + (0.5:nslices) * dx;      % slice midpoints
    ytop = yg(xm);
    ybot = cy - sqrt(max(R^2 - (xm - cx).^2, 0));
    h = ytop - ybot;
    if any(h <= 0), return; end

    b   = dx;
    W   = gam * b .* h;
    sa  = (xm - cx) / R;               % sin(alpha)
    ca  = sqrt(max(1 - sa.^2, 0));     % cos(alpha)
    if any(ca <= 1e-8), return; end

    denom = sum(W .* sa);
    if denom <= 0, return; end

    % Iterate Bishop formula (start from Fellenius value)
    F0 = sum(W .* ca) / denom;
    for it = 1:100
        ma = ca + sa .* tandphi / F0;
        if any(ma <= 1e-8), F = 100; return; end
        F1 = sum((c * b + W .* tandphi) ./ ma) / denom;
        if abs(F1 - F0) < 1e-7
            F0 = F1;
            break;
        end
        F0 = F1;
    end
    F = F0; valid = true;
    info.x1 = x1; info.x2 = x2;
    info.xs = xm; info.ys = ybot;
end
