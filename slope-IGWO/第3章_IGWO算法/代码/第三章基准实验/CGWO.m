function [Alpha_score,Alpha_pos,Convergence_curve] = CGWO(SearchAgents_no,Max_iter,lb,ub,dim,fobj)
% CGWO : Chaotic Grey Wolf Optimizer (Tent-map chaotic initialization).
%   Standard GWO (Mirjalili et al., 2014) with the random initial population
%   replaced by a Tent-map chaotic sequence to improve the uniformity of the
%   initial population distribution (cf. Wang Shuhong et al., 2022, "Slope
%   minimum factor of safety global search based on the CGWO algorithm").
%   The convergence factor and position update remain the original linear /
%   standard ones.
%
%   [Alpha_score, Alpha_pos, Convergence_curve] = ...
%       CGWO(pop, iter, lb, ub, dim, fobj)

Alpha_pos = zeros(1,dim);   Alpha_score = inf;
Beta_pos  = zeros(1,dim);   Beta_score  = inf;
Delta_pos = zeros(1,dim);   Delta_score = inf;

lb = lb(:)';  ub = ub(:)';
if isscalar(lb)
    lb = lb*ones(1,dim);  ub = ub*ones(1,dim);
end

% Tent-map chaotic initialization (uniform invariant density)
y = rand(1,dim);
Positions = zeros(SearchAgents_no,dim);
for i = 1:SearchAgents_no
    y = y./0.7 .* (y < 0.7) + (1 - y)./0.3 .* (y >= 0.7);
    Positions(i,:) = lb + y .* (ub - lb);
end
Convergence_curve = zeros(1,Max_iter);

l = 0;
while l < Max_iter
    for i = 1:SearchAgents_no
        Flag4ub = Positions(i,:) > ub;
        Flag4lb = Positions(i,:) < lb;
        Positions(i,:) = (Positions(i,:).*(~(Flag4ub+Flag4lb))) + ub.*Flag4ub + lb.*Flag4lb;
        fitness = fobj(Positions(i,:));
        if fitness < Alpha_score
            Alpha_score = fitness;   Alpha_pos = Positions(i,:);
        end
        if fitness > Alpha_score && fitness < Beta_score
            Beta_score = fitness;    Beta_pos = Positions(i,:);
        end
        if fitness > Alpha_score && fitness > Beta_score && fitness < Delta_score
            Delta_score = fitness;   Delta_pos = Positions(i,:);
        end
    end

    a = 2 - l*((2)/Max_iter);   % original linear convergence factor

    r1 = rand(SearchAgents_no,dim);  r2 = rand(SearchAgents_no,dim);
    A1 = 2*a*r1 - a;   C1 = 2*r2;
    D_alpha = abs(C1.*repmat(Alpha_pos,SearchAgents_no,1) - Positions);
    X1 = repmat(Alpha_pos,SearchAgents_no,1) - A1.*D_alpha;

    r1 = rand(SearchAgents_no,dim);  r2 = rand(SearchAgents_no,dim);
    A2 = 2*a*r1 - a;   C2 = 2*r2;
    D_beta  = abs(C2.*repmat(Beta_pos,SearchAgents_no,1) - Positions);
    X2 = repmat(Beta_pos,SearchAgents_no,1) - A2.*D_beta;

    r1 = rand(SearchAgents_no,dim);  r2 = rand(SearchAgents_no,dim);
    A3 = 2*a*r1 - a;   C3 = 2*r2;
    D_delta = abs(C3.*repmat(Delta_pos,SearchAgents_no,1) - Positions);
    X3 = repmat(Delta_pos,SearchAgents_no,1) - A3.*D_delta;

    Positions = (X1 + X2 + X3)/3;

    l = l + 1;
    Convergence_curve(l) = Alpha_score;
end
end
