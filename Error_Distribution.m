
%% Error distribution: Training and Test

% Convert NARX cell arrays into numerical vectors
targetVector = cell2mat(targets);
outputVector = cell2mat(outputs);

trainMask = cell2mat(tr.trainMask);
testMask  = cell2mat(tr.testMask);

% Extract training and test residuals
trainErrors = targetVector(trainMask ~= 0) - ...
              outputVector(trainMask ~= 0);

testErrors = targetVector(testMask ~= 0) - ...
             outputVector(testMask ~= 0);

% Common histogram bin edges
allErrors = [trainErrors(:); testErrors(:)];

nbins = 20;
binEdges = linspace(min(allErrors),max(allErrors),nbins+1);
binCenters = (binEdges(1:end-1)+binEdges(2:end))/2;

% Calculate frequencies
trainCounts = hist(trainErrors,binCenters);
testCounts  = hist(testErrors,binCenters);

% Publication-style figure
figure('Color','w','Position',[100 100 750 480]);

h = bar(binCenters,[trainCounts(:),testCounts(:)], ...
        'grouped');

% Training: blue
set(h(1),'FaceColor',[0.20 0.43 0.72], ...
         'EdgeColor','none');

% Testing: red
set(h(2),'FaceColor',[0.78 0.25 0.25], ...
         'EdgeColor','none');

hold on;

% Zero-error reference
yl = ylim;
plot([0 0],yl,'k--','LineWidth',1.4);

% Labels
xlabel('Prediction error, e','FontSize',15);
ylabel('Frequency','FontSize',15);

legend([h(1),h(2)], ...
       {sprintf('Training (N=%d)',length(trainErrors)), ...
        sprintf('Test (N=%d)',length(testErrors))}, ...
       'Location','northwest','FontSize',11);

% Clean journal formatting
box on;

set(gca,'FontSize',13, ...
        'LineWidth',1.2, ...
        'TickDir','in', ...
        'XGrid','off', ...
        'YGrid','off');

% Numerical diagnostics
fprintf('\nTRAINING ERROR DISTRIBUTION\n');
fprintf('N = %d\n',length(trainErrors));
fprintf('Mean = %.6f\n',mean(trainErrors));
fprintf('Standard deviation = %.6f\n',std(trainErrors));

fprintf('\nTEST ERROR DISTRIBUTION\n');
fprintf('N = %d\n',length(testErrors));
fprintf('Mean = %.6f\n',mean(testErrors));
fprintf('Standard deviation = %.6f\n',std(testErrors));
