function p = welch_ttest2(x,y)
% WELCH_TTEST2 : two-sided Welch's t-test (unequal variances)
%   p = welch_ttest2(x, y)
%   Uses the regularized incomplete beta function (base MATLAB).

n1 = numel(x);  n2 = numel(y);
m1 = mean(x);   m2 = mean(y);
v1 = var(x);    v2 = var(y);

t  = (m1 - m2)/sqrt(v1/n1 + v2/n2);
df = (v1/n1 + v2/n2)^2 / ((v1/n1)^2/(n1-1) + (v2/n2)^2/(n2-1));

% two-sided p = I_{df/(df+t^2)}(df/2, 1/2)
xb = df/(df + t^2);
p  = betainc(xb, df/2, 1/2);
p  = min(p,1);
end
