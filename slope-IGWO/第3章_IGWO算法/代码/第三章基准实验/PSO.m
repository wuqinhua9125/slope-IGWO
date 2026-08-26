function [Best_score,Best_pos,Convergence_curve] = PSO(SearchAgents_no,Max_iter,lb,ub,dim,fobj)
% PSO : standard Particle Swarm Optimization
%   Linearly decreasing inertia weight 0.9 -> 0.4, c1 = c2 = 2,
%   velocity clamped to 20% of the search range per dimension.

lb = lb(:)';  ub = ub(:)';
if isscalar(lb)
    lb = lb*ones(1,dim);  ub = ub*ones(1,dim);
end

X = rand(SearchAgents_no,dim).*(ub-lb) + lb;
V = zeros(SearchAgents_no,dim);
pbest = X;
pbest_score = inf(SearchAgents_no,1);
for i = 1:SearchAgents_no
    pbest_score(i) = fobj(X(i,:));
end
[gbest_score,gi] = min(pbest_score);
gbest = X(gi,:);
Convergence_curve = zeros(1,Max_iter);

w0 = 0.9;  w1 = 0.4;  c1 = 2;  c2 = 2;
vmax = 0.2*(ub-lb);   vmin = -vmax;

for t = 1:Max_iter
    w = w0 - (w0-w1)*t/Max_iter;
    r1 = rand(SearchAgents_no,dim);
    r2 = rand(SearchAgents_no,dim);
    V = w*V + c1*r1.*(pbest - X) + c2*r2.*(gbest - X);
    V = min(max(V,vmin),vmax);
    X = X + V;
    X = min(max(X,lb),ub);
    for i = 1:SearchAgents_no
        f = fobj(X(i,:));
        if f < pbest_score(i)
            pbest_score(i) = f;   pbest(i,:) = X(i,:);
        end
        if f < gbest_score
            gbest_score = f;      gbest = X(i,:);
        end
    end
    Convergence_curve(t) = gbest_score;
end
Best_score = gbest_score;
Best_pos   = gbest;
end
