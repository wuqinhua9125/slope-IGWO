function [Alpha_score,Alpha_pos,Convergence_curve] = GWO(SearchAgents_no,Max_iter,lb,ub,dim,fobj)
% GWO : standard Grey Wolf Optimizer
%   Reproduction of the original GWO (S. Mirjalili et al., 2014,
%   DOI: 10.1016/j.advengsoft.2013.12.007). The population update is
%   vectorized for speed, but the algorithm itself is unchanged.
%
%   [Alpha_score, Alpha_pos, Convergence_curve] = GWO(pop, iter, lb, ub, dim, fobj)

% Initialize alpha, beta, and delta
Alpha_pos = zeros(1,dim);   Alpha_score = inf;
Beta_pos  = zeros(1,dim);   Beta_score  = inf;
Delta_pos = zeros(1,dim);   Delta_score = inf;

lb = lb(:)';  ub = ub(:)';
if isscalar(lb)
    lb = lb*ones(1,dim);  ub = ub*ones(1,dim);
end

% Initialize the positions of search agents
Positions = rand(SearchAgents_no,dim).*(ub-lb) + lb;
Convergence_curve = zeros(1,Max_iter);

l = 0;   % loop counter
while l < Max_iter
    % boundary handling and fitness evaluation
    for i = 1:size(Positions,1)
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

    % linear convergence factor: a decreases linearly from 2 to 0
    a = 2 - l*((2)/Max_iter);

    % update positions (encircling prey)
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
