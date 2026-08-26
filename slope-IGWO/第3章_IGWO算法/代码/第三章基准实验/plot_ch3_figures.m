function plot_ch3_figures
% PLOT_CH3_FIGURES : generate the data figures of Chapter 3 with MATLAB
%   图3-1  线性与非线性收敛因子对比
%   图3-3  典型测试函数平均收敛曲线对比
%   图3-4  典型函数30次运行最优值分布箱线图
%   All data are loaded from results/benchmark_results.mat, which is
%   produced by run_benchmark.m. No Statistics Toolbox is required.

root = fullfile(fileparts(mfilename('fullpath')),'..','..');
if isempty(root), root = pwd; end

load(fullfile(root,'数据','benchmark_results.mat'),'res');

outdir = fullfile(root,'图片');
if ~exist(outdir,'dir')
    mkdir(outdir);
end

set(0,'DefaultAxesFontName','SimSun');
set(0,'DefaultTextFontName','SimSun');

colors = struct('GWO',[0.18 0.44 0.70], 'PSO',[0.18 0.62 0.37], ...
                'GA',[0.75 0.48 0.12],  'IGWO',[0.77 0.23 0.17]);
algs   = {'GWO','PSO','GA','IGWO'};

% ---------------- 图3-1 线性与非线性收敛因子对比 ----------------
t  = linspace(0,1,500);
f1 = figure('Position',[100 100 640 360],'Color','w');
plot(t, 2-2*t,      '-',  'Color',colors.GWO,  'LineWidth',2.0); hold on;
plot(t, 2-2*t.^1.5, '--', 'Color',colors.IGWO, 'LineWidth',2.2);
plot([0 1],[1 1],':','Color',[0.45 0.45 0.45],'LineWidth',0.8);
text(0.015,1.04,'a=1（勘探/开发分界）','FontSize',9,'Color',[0.35 0.35 0.35]);
xlabel('迭代进度 t/T','FontSize',11);
ylabel('收敛因子 a','FontSize',11);
xlim([0 1]); ylim([-0.1 2.15]);
grid on;
legend({'线性收敛因子 a(t)=2-2t/T','非线性收敛因子 a(t)=2-2(t/T)^{1.5}'}, ...
       'Location','northeast','FontSize',10);
exportgraphics(f1, fullfile(outdir,'图(1)_线性与非线性收敛因子对比.png'), 'Resolution',300);
close(f1);

% ---------------- 图3-3 典型测试函数平均收敛曲线对比 ----------------
picks = {'F1','F5','F9','F10','F12','F13'};
cn    = containers.Map(picks, {'F1（Sphere函数）','F5（Rosenbrock函数）', ...
    'F9（Rastrigin函数）','F10（Ackley函数）','F12（惩罚函数1）','F13（惩罚函数2）'});

f3 = figure('Position',[100 100 1040 580],'Color','w');
for k = 1:6
    subplot(2,3,k);
    idx = find(strcmp(res.functions,picks{k}));
    for a = 1:4
        alg  = algs{a};
        yc   = res.(alg).curveMean(idx,:);
        yc(yc <= 0) = NaN;
        semilogy(1:res.max_iter, yc, '-', 'Color',colors.(alg), 'LineWidth',1.5);
        hold on;
    end
    title(cn(picks{k}),'FontSize',11);
    xlabel('迭代次数','FontSize',9);
    ylabel('最优适应度均值','FontSize',9);
    grid on;
    set(gca,'FontSize',8);
    if k == 1
        legend(algs,'FontSize',8,'Location','northeast','NumColumns',2);
    end
end
exportgraphics(f3, fullfile(outdir,'图(3)_典型测试函数收敛曲线.png'), 'Resolution',300);
close(f3);

% ---------------- 图3-4 典型函数30次运行最优值分布箱线图 ----------------
panels = {'F1','F8','F21'};
cn2    = containers.Map(panels, {'Sphere函数','Schwefel函数','Shekel5函数'});
ylabs  = {'lg(最优值)','最优值','最优值'};

f4 = figure('Position',[100 100 1080 340],'Color','w');
for k = 1:3
    subplot(1,3,k);
    idx = find(strcmp(res.functions,panels{k}));
    hold on;
    for a = 1:4
        alg = algs{a};
        v   = res.(alg).bestHist(idx,:);
        if k == 1
            v = log10(max(v,eps));
        end
        draw_ch3_boxplot(v, a, colors.(alg));
    end
    set(gca,'XTick',1:4,'XTickLabel',algs,'FontSize',8);
    title([panels{k},'（',cn2(panels{k}),'）'],'FontSize',10);
    ylabel(ylabs{k},'FontSize',9);
    xlim([0.4 4.6]);
    grid on;
end
exportgraphics(f4, fullfile(outdir,'图(4)_30次运行最优值箱线图.png'), 'Resolution',300);
close(f4);

disp('plot_ch3_figures: fig3_1, fig3_3, fig3_4 generated.');
end


function draw_ch3_boxplot(x, pos, color)
% draw a compact box-and-whisker plot at position pos
q1 = my_quantile(x,0.25);
q2 = my_quantile(x,0.50);
q3 = my_quantile(x,0.75);
iqr = q3 - q1;
lo = max(min(x), q1 - 1.5*iqr);
hi = min(max(x), q3 + 1.5*iqr);
out = x(x < lo | x > hi);

patch([pos-0.22 pos+0.22 pos+0.22 pos-0.22], [q1 q1 q3 q3], color, ...
      'FaceAlpha',0.45,'EdgeColor','k','LineWidth',0.8);
line([pos-0.22 pos+0.22],[q2 q2],'Color','k','LineWidth',1.3);
line([pos pos],[lo q1],'Color','k','LineWidth',0.8);
line([pos pos],[q3 hi],'Color','k','LineWidth',0.8);
line([pos-0.12 pos+0.12],[lo lo],'Color','k','LineWidth',0.8);
line([pos-0.12 pos+0.12],[hi hi],'Color','k','LineWidth',0.8);
if ~isempty(out)
    plot(repmat(pos,size(out)), out, 'x', 'Color',color, 'MarkerSize',4, 'LineWidth',0.8);
end
end


function q = my_quantile(x,p)
% simple linear-interpolation quantile (no toolbox dependency)
xs = sort(x(:));
n  = numel(xs);
pos = 1 + p*(n-1);
i0 = floor(pos);
frac = pos - i0;
if i0 >= n
    q = xs(n);
else
    q = xs(i0) + frac*(xs(i0+1) - xs(i0));
end
end
