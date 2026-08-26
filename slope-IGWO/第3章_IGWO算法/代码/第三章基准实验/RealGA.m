function [Best_score,Best_pos,Convergence_curve] = RealGA(SearchAgents_no,Max_iter,lb,ub,dim,fobj)
% RealGA : real-coded Genetic Algorithm
%   Tournament selection (size 2), simulated binary crossover (SBX,
%   eta_c = 20), polynomial mutation (eta_m = 20, pm = 1/dim),
%   elitism keeps the 2 best individuals each generation.

lb = lb(:)';  ub = ub(:)';
if isscalar(lb)
    lb = lb*ones(1,dim);  ub = ub*ones(1,dim);
end

pop = rand(SearchAgents_no,dim).*(ub-lb) + lb;
fitness = zeros(SearchAgents_no,1);
for i = 1:SearchAgents_no
    fitness(i) = fobj(pop(i,:));
end

eta_c = 20;
pm = 1/dim; eta_m = 20;
n_elite = 2;
Convergence_curve = zeros(1,Max_iter);

for t = 1:Max_iter
    % elitism
    [~,ord] = sort(fitness);
    newpop = zeros(SearchAgents_no,dim);
    newpop(1:n_elite,:) = pop(ord(1:n_elite),:);

    % tournament selection (vectorized, size 2)
    idx = randi(SearchAgents_no,2,SearchAgents_no);
    [~,win] = min(fitness(idx),[],1);
    sel = idx(sub2ind([2,SearchAgents_no],win,1:SearchAgents_no));

    n_pairs = floor((SearchAgents_no - n_elite)/2);
    p1 = sel(1:n_pairs);
    p2 = sel(n_pairs+1:2*n_pairs);

    % SBX crossover (vectorized)
    u = rand(1,n_pairs);
    beta = zeros(1,n_pairs);
    m = u <= 0.5;
    beta(m)  = (2*u(m)).^(1/(eta_c+1));
    beta(~m) = (1./(2*(1-u(~m)))).^(1/(eta_c+1));
    x1 = pop(p1,:);
    x2 = pop(p2,:);
    c1 = 0.5*((1+beta').*x1 + (1-beta').*x2);
    c2 = 0.5*((1-beta').*x1 + (1+beta').*x2);

    % polynomial mutation
    c1 = polymut(c1,pm,eta_m,lb,ub);
    c2 = polymut(c2,pm,eta_m,lb,ub);

    newpop(n_elite+1:2:n_elite+2*n_pairs,:) = c1;
    newpop(n_elite+2:2:n_elite+2*n_pairs,:) = c2;
    pop = newpop;

    for i = 1:SearchAgents_no
        fitness(i) = fobj(pop(i,:));
    end
    [Best_score,ib] = min(fitness);
    Best_pos = pop(ib,:);
    Convergence_curve(t) = Best_score;
end
end

function c = polymut(c,pm,eta_m,lb,ub)
% polynomial mutation (Deb)
[m,d] = size(c);
r = rand(m,d);
mut = r < pm;
if any(mut(:))
    lbM = repmat(lb,m,1);
    ubM = repmat(ub,m,1);
    rr = r(mut);
    delta = zeros(size(rr));
    s = rr <= 0.5;
    delta(s)  = (2*rr(s)).^(1/(eta_m+1)) - 1;
    delta(~s) = 1 - (2*(1-rr(~s))).^(1/(eta_m+1));
    c(mut) = c(mut) + delta.*(ubM(mut)-lbM(mut));
    c = min(max(c,lb),ub);
end
end
