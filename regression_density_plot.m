
% ============================================================
% Publication-quality regression-density plot
% MATLAB R2012a compatible
% ============================================================

close all;

t = cell2mat(targets);
y = cell2mat(outputs);

t = t(:);
y = y(:);

N = length(t);

% Identify unique target-output pairs and their multiplicities
pairs = unique([t y], 'rows');
counts = zeros(size(pairs,1),1);

for k = 1:size(pairs,1)
    counts(k) = sum(t == pairs(k,1) & y == pairs(k,2));
end

% Bubble areas proportional to observation counts
minSize = 90;
maxSize = 850;

if max(counts) > min(counts)
    markerSizes = minSize + ...
        (counts-min(counts))/(max(counts)-min(counts)) ...
        *(maxSize-minSize);
else
    markerSizes = ones(size(counts))*maxSize;
end

% Linear regression and correlation
p = polyfit(t,y,1);
slope = p(1);
intercept = p(2);

R = corrcoef(t,y);
R = R(1,2);

xx = linspace(-1.1,1.1,200);
yy = polyval(p,xx);

% Figure
figure('Color','w','Units','centimeters', ...
       'Position',[3 3 16 12]);

axes('Position',[0.15 0.15 0.79 0.76]);
hold on;
box on;

% Ideal agreement line
h2 = plot(xx,xx,'--','Color',[0.45 0.45 0.45], ...
          'LineWidth',1.6);

% Linear regression
h1 = plot(xx,yy,'-','Color',[0.80 0.20 0.15], ...
          'LineWidth',2.2);

% Regression-density bubbles
h3 = scatter(pairs(:,1),pairs(:,2),markerSizes,counts, ...
             'filled','MarkerEdgeColor',[0.12 0.12 0.12], ...
             'LineWidth',1.0);

% Discrete density colour scale
colormap(jet);
caxis([min(counts) max(counts)]);

cb = colorbar;
set(cb,'FontSize',11,'LineWidth',1.0);
ylabel(cb,'Number of observations','FontSize',12);

% Observation counts
for k = 1:size(pairs,1)
    text(pairs(k,1)+0.045,pairs(k,2)+0.025, ...
         sprintf('n = %d',counts(k)), ...
         'FontSize',10,'FontWeight','bold', ...
         'Color',[0.15 0.15 0.15]);
end

% Statistical annotation
statsText = sprintf(['N = %d\nR = %.4f\nSlope = %.4f\n' ...
                     'Intercept = %.4f'], ...
                     N,R,slope,intercept);

text(-0.90,0.55,statsText, ...
     'FontSize',11,'BackgroundColor','w', ...
     'EdgeColor',[0.65 0.65 0.65], ...
     'Margin',7,'VerticalAlignment','top');

% Axes
xlim([-1.15 1.15]);
ylim([-1.15 1.15]);

set(gca,'FontName','Arial','FontSize',12, ...
        'LineWidth',1.2,'TickDir','out');

xlabel('Target values','FontSize',14);
ylabel('Network outputs','FontSize',14);

% Legend
legend([h3 h1 h2], ...
       {'Observations','Linear regression','Ideal agreement'}, ...
       'Location','southeast','FontSize',10);

hold off;

% Export
print(gcf,'Regression_Density','-dpng','-r600');
