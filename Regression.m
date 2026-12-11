outputs=net(inputs);
[R, slope, intercept]=regression(targets, outputs, 'one');
fprintf('Regression coefficient R=%.6f',R);
fprintf('Regression slope R=%.6f',slope);
fprintf('Regression intercept R=%.6f',intercept);
plotregression(targets, outputs, 'Bayesian Regulatization');
fprintf('Number of target values: %d\n', numel(targets));
fprintf('Number of output values: %d\n', numel(outputs));



% Regression plot compatible with MATLAB R2012a

close all;
plotedit off;
zoom off;
pan off;

t = cell2mat(targets);
y = cell2mat(outputs);

N = length(t);

if length(y) ~= N
    error('Target and output vectors must have the same length.');
end

% Regression using all observations
p = polyfit(t,y,1);
C = corrcoef(t,y);
R = C(1,2);

% Identify overlapping coordinate pairs
data = [t y];
[uniqueData,~,index] = unique(data,'rows');
counts = accumarray(index,1);

% Create figure
figure('Color','w','Position',[100 100 750 650]);
hold on;

% Plot observations individually
for k = 1:size(uniqueData,1)

    ms = 5 + 2*sqrt(counts(k));

    plot(uniqueData(k,1),uniqueData(k,2),'o', ...
        'MarkerSize',ms, ...
        'MarkerEdgeColor',[0 0.25 0.75], ...
        'MarkerFaceColor',[0.65 0.78 1], ...
        'LineWidth',1.2);

    if counts(k)>1
        text(uniqueData(k,1)+0.035, ...
             uniqueData(k,2)+0.035, ...
             sprintf('n=%d',counts(k)), ...
             'FontSize',11,'FontWeight','bold');
    end
end

% Regression line
xfit = linspace(-1,1,300);
yfit = polyval(p,xfit);

h1 = plot(xfit,yfit,'b-','LineWidth',2);

% Ideal agreement
h2 = plot(xfit,xfit,':','Color',[0.4 0.4 0.4], ...
    'LineWidth',1.5);

% Dummy handle for legend
h3 = plot(NaN,NaN,'o', ...
    'MarkerSize',7, ...
    'MarkerEdgeColor',[0 0.25 0.75], ...
    'MarkerFaceColor',[0.65 0.78 1]);

xlabel('Target','FontSize',15);
ylabel('Network output','FontSize',15);

title(sprintf('Bayesian Regularization: N=%d, R=%.5f',N,R), ...
    'FontSize',15);

legend([h3 h1 h2], ...
    {'Observations','Linear regression','Ideal agreement'}, ...
    'Location','southeast');

xlim([-1.1 1.1]);
ylim([-1.1 1.1]);

axis square;
box on;
grid on;

set(gca,'FontSize',13,'LineWidth',1.2, ...
    'TickDir','in');

fprintf('Total observations: %d\n',N);
fprintf('Distinct coordinate pairs: %d\n',size(uniqueData,1));
fprintf('Slope: %.5f\n',p(1));
fprintf('Intercept: %.5f\n',p(2));
fprintf('R: %.5f\n',R);


% Bubble regression plot: marker area proportional to observation count

close all;

t = cell2mat(targets);
y = cell2mat(outputs);

pairs = unique([t(:), y(:)], 'rows');
counts = zeros(size(pairs,1),1);

for k = 1:size(pairs,1)
    counts(k) = sum(t(:)==pairs(k,1) & y(:)==pairs(k,2));
end

figure('Color','w');
hold on;
box on;

% Bubble marker areas proportional to counts
% Bubble observations
h3 = scatter(pairs(:,1), pairs(:,2), markerSizes, ...
        'MarkerFaceColor',[0.20 0.45 0.70], ...
        'MarkerEdgeColor','k', ...
        'LineWidth',1);

% Linear regression
p = polyfit(t(:),y(:),1);
xx = linspace(min(t),max(t),100);
h1 = plot(xx,polyval(p,xx),'k-','LineWidth',1.5);

% Ideal agreement
h2 = plot([-1 1],[-1 1],'--','Color',[0.5 0.5 0.5], ...
     'LineWidth',1.2);

% Legend
legend([h3 h1 h2], ...
    {'Observations','Linear regression','Ideal agreement'}, ...
    'Location','southeast');