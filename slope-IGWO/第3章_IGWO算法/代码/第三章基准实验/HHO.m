function [Best_score,Best_pos,Convergence_curve] = HHO(SearchAgents_no,Max_iter,lb,ub,dim,fobj)
% HHO : Harris Hawks Optimization (Heidari et al., 2019, Future Generation
%   Computer Systems). Standard implementation with the four exploitation
%   strategies (soft/hard besiege, with/without progressive rapid dives) and
%   Levy-flight based progressive rapid dives.
%
%   [Best_score, Best_pos, Convergence_curve] = HHO(pop, iter, lb, ub, dim, fobj)

lb = lb(:)';  ub = ub(:)';
if isscalar(lb)
    lb = lb*ones(1,dim);  ub = ub*ones(1,dim);
end

X = rand(SearchAgents_no,dim).*(ub-lb) + lb;
fit = zeros(SearchAgents_no,1);
for i = 1:SearchAgents_no
    fit(i) = fobj(X(i,:));
end
[rabbitE, bi] = min(fit);
rabbit = X(bi,:);
Convergence_curve = zeros(1,Max_iter);

for t = 1:Max_iter
    E = 2*(2*rand-1)*(1 - t/Max_iter);
    for i = 1:SearchAgents_no
        if abs(E) >= 1
            if rand >= 0.5
                j = randi(SearchAgents_no);
                Xi = X(j,:) - rand*abs(X(j,:) - 2*rand*X(i,:));
            else
                Xm = mean(X,1);
                Xi = (rabbit - Xm) - rand*(lb + rand(1,dim).*(ub-lb));
            end
        else
            r = rand;  J = 2*(1-rand);
            if r >= 0.5 && abs(E) < 0.5
                Xi = rabbit - E*abs(rabbit - X(i,:));
            elseif r >= 0.5 && abs(E) >= 0.5
                Xi = (rabbit - X(i,:)) - E*abs(J*rabbit - X(i,:));
            elseif r < 0.5 && abs(E) >= 0.5
                Y = rabbit - E*abs(J*rabbit - X(i,:));
                Z = Y + rand(1,dim).*levy(dim);
                fY = fobj(min(max(Y,lb),ub));
                fZ = fobj(min(max(Z,lb),ub));
                if fY < fit(i), Xi = Y; elseif fZ < fit(i), Xi = Z; else, Xi = X(i,:); end
            else
                Xm = mean(X,1);
                Y = rabbit - E*abs(J*rabbit - Xm);
                Z = Y + rand(1,dim).*levy(dim);
                fY = fobj(min(max(Y,lb),ub));
                fZ = fobj(min(max(Z,lb),ub));
                if fY < fit(i), Xi = Y; elseif fZ < fit(i), Xi = Z; else, Xi = X(i,:); end
            end
        end
        X(i,:) = min(max(Xi,lb),ub);
    end
    for i = 1:SearchAgents_no
        fit(i) = fobj(X(i,:));
    end
    [curE, bi] = min(fit);
    if curE < rabbitE
        rabbitE = curE;  rabbit = X(bi,:);
    end
    Convergence_curve(t) = rabbitE;
end

Best_score = rabbitE;
Best_pos = rabbit;
end

function L = levy(d)
beta = 1.5;
sigma = (gamma(1+beta)*sin(pi*beta/2)/(gamma((1+beta)/2)*beta*2^((beta-1)/2)))^(1/beta);
u = sigma*randn(1,d);
v = randn(1,d);
L = u./(abs(v).^(1/beta));
end
