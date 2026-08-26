function [Best_score,Best_pos,Convergence_curve] = SMA(SearchAgents_no,Max_iter,lb,ub,dim,fobj)
% SMA : Slime Mould Algorithm (Li et al., 2020, Future Generation Computer
%   Systems). Standard implementation with z = 0.03, adaptive weight W,
%   oscillation factor vb, and the p = tanh(|S - DF|) branch.
%
%   [Best_score, Best_pos, Convergence_curve] = SMA(pop, iter, lb, ub, dim, fobj)

lb = lb(:)';  ub = ub(:)';
if isscalar(lb)
    lb = lb*ones(1,dim);  ub = ub*ones(1,dim);
end

z = 0.03;
X = rand(SearchAgents_no,dim).*(ub-lb) + lb;
fit = zeros(SearchAgents_no,1);
for i = 1:SearchAgents_no
    fit(i) = fobj(X(i,:));
end
Convergence_curve = zeros(1,Max_iter);

for t = 1:Max_iter
    [sortF, order] = sort(fit);
    bestFitness = sortF(1);
    worstFitness = sortF(end);
    bestX = X(order(1),:);

    denom = worstFitness - bestFitness;
    if denom <= 0, denom = 1; end

    W = zeros(SearchAgents_no,1);
    for i = 1:SearchAgents_no
        idx = order(i);
        val = log((bestFitness - fit(idx))/denom + 1);
        if i < SearchAgents_no/2
            W(idx) = 1 + rand*val;
        else
            W(idx) = 1 - rand*val;
        end
    end
    W = min(max(W,0.1),1.0);

    a = atanh(1 - t/Max_iter);
    vb = -a + (a - (-a))*rand(SearchAgents_no,dim);
    vc = (1 - t/Max_iter).*(-1 + 2*rand(SearchAgents_no,dim));

    for i = 1:SearchAgents_no
        if rand < z
            X(i,:) = lb + rand(1,dim).*(ub-lb);
        else
            p = tanh(abs(fit(i) - bestFitness));
            A = randi(SearchAgents_no);
            while A == i, A = randi(SearchAgents_no); end
            B = randi(SearchAgents_no);
            while B == i || B == A, B = randi(SearchAgents_no); end
            if rand < p
                X(i,:) = bestX + vb(i,:).*(W(i)*X(A,:) - X(B,:));
            else
                X(i,:) = vc(i,:).*X(i,:);
            end
        end
        X(i,:) = min(max(X(i,:),lb),ub);
    end

    for i = 1:SearchAgents_no
        fit(i) = fobj(X(i,:));
    end
    [best_score, bi] = min(fit);
    Convergence_curve(t) = best_score;
end

[Best_score, bi] = min(fit);
Best_pos = X(bi,:);
end
