function [Alpha_score,Alpha_pos,Convergence_curve] = GWO_DE(SearchAgents_no,Max_iter,lb,ub,dim,fobj)
% GWO_DE : Ablation variant - GWO with DE mutation ONLY.
%   Identical to the standard GWO except that the DE/rand/1 mutation +
%   binomial crossover + greedy selection is embedded in the second half of
%   the iterations (t >= T/2), while the convergence factor remains the
%   original linear one (a = 2 - 2*t/T). This variant isolates the
%   contribution of the DE mutation strategy.
%
%   [Alpha_score, Alpha_pos, Convergence_curve] = ...
%       GWO_DE(pop, iter, lb, ub, dim, fobj)

Alpha_pos = zeros(1,dim);   Alpha_score = inf;
Beta_pos  = zeros(1,dim);   Beta_score  = inf;
Delta_pos = zeros(1,dim);   Delta_score = inf;

lb = lb(:)';  ub = ub(:)';
if isscalar(lb)
    lb = lb*ones(1,dim);  ub = ub*ones(1,dim);
end

Positions = rand(SearchAgents_no,dim).*(ub-lb) + lb;
Convergence_curve = zeros(1,Max_iter);

F  = 0.5;    CR = 0.9;
DE_start = 0.5*Max_iter;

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

    % original linear convergence factor (DE-only variant)
    a = 2 - l*((2)/Max_iter);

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

    % DE/rand/1 mutation + binomial crossover + greedy selection [improvement 2 only]
    if l >= DE_start
        for i = 1:SearchAgents_no
            rp = randperm(SearchAgents_no,3);
            v = Positions(rp(1),:) + F*(Positions(rp(2),:) - Positions(rp(3),:));
            v = min(max(v,lb),ub);
            jrand = randi(dim);
            mask  = rand(1,dim) <= CR;
            mask(jrand) = true;
            u = Positions(i,:);
            u(mask) = v(mask);
            fu = fobj(u);
            if fu < fobj(Positions(i,:))
                Positions(i,:) = u;
                if fu < Alpha_score
                    Alpha_score = fu;   Alpha_pos = u;
                elseif fu > Alpha_score && fu < Beta_score
                    Beta_score = fu;    Beta_pos = u;
                elseif fu > Alpha_score && fu > Beta_score && fu < Delta_score
                    Delta_score = fu;   Delta_pos = u;
                end
            end
        end
    end

    l = l + 1;
    Convergence_curve(l) = Alpha_score;
end
end
