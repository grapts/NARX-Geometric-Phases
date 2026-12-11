% Solve an Autoregression Problem with External Input with a NARX Neural Network
% Created Fri Aug 07 14:25:40 ART 2026 by Graciana Puentes
%
% This script assumes these variables are defined:
%
%   x4 - input time series.
%   x5 - feedback time series.

 A=load('data_cluster_W_c_0_10.txt');
 A=A';
 x4=A(4,:);
 x4=mapminmax(x4);
 x5=A(5,:);
 x5=mapminmax(x5);
inputSeries = tonndata(x4,true,false);
targetSeries = tonndata(x5,true,false);

% Create a Nonlinear Autoregressive Network with External Input
inputDelays = 1:1;
feedbackDelays = 1:1;
hiddenLayerSize = 4;
net = narxnet(inputDelays,feedbackDelays,hiddenLayerSize);
net.layers{1}.transferFcn='logsig'

% Choose Input and Feedback Pre/Post-Processing Functions
% Settings for feedback input are automatically applied to feedback output
% For a list of all processing functions type: help nnprocess
% Customize input parameters at: net.inputs{i}.processParam
% Customize output parameters at: net.outputs{i}.processParam

net.inputs{1}.processFcns = {'removeconstantrows','mapminmax'};
net.inputs{2}.processFcns = {'removeconstantrows','mapminmax'};

% Prepare the Data for Training and Simulation
% The function PREPARETS prepares timeseries data for a particular network,
% shifting time by the minimum amount to fill input states and layer states.
% Using PREPARETS allows you to keep your original time series data unchanged, while
% easily customizing it for networks with differing numbers of delays, with
% open loop or closed loop feedback modes.
[inputs,inputStates,layerStates,targets] = preparets(net,inputSeries,{},targetSeries);

% Setup Division of Data for Training, Validation, Testing
% The function DIVIDERAND randomly assigns target values to training,
% validation and test sets during training.
% For a list of all data division functions type: help nndivide
net.divideFcn = 'divideblock';  % Divide data randomly %split data by blocks
net.divideParam.trainRatio=80/100;
net.divideParam.valRatio=0/100;
net.divideParam.testRatio=20/100;
net.trainParam.mu=0.1;

% The property DIVIDEMODE set to TIMESTEP means that targets are divided
% into training, validation and test sets according to timesteps.
% For a list of data division modes type: help nntype_data_division_mode
net.divideMode = 'value';  % Divide up every value
net.divideParam.trainRatio = 70/100;
net.divideParam.valRatio = 15/100;
net.divideParam.testRatio = 15/100;

% Choose a Training Function
% For a list of all training functions type: help nntrain
% Customize training parameters at: net.trainParam
net.trainFcn = 'trainbr';  % Levenberg-Marquardt
net.trainParam.mu = 0.1;

% Choose a Performance Function
% For a list of all performance functions type: help nnperformance
% Customize performance parameters at: net.performParam
net.performFcn = 'mse';  % Mean squared error

% Choose Plot Functions
% For a list of all plot functions type: help nnplot
% Customize plot parameters at: net.plotParam
net.plotFcns = {'plotperform','plottrainstate','plotresponse', ...
               'ploterrhist', ...
                'ploterrcorr','plotinerrcorr'};


% Train the Network
[net,tr] = train(net,inputs,targets,inputStates,layerStates);


% Test the Network
outputs = net(inputs,inputStates,layerStates);
errors = gsubtract(targets,outputs);
performance = perform(net,targets,outputs)

% Recalculate Training, Validation and Test Performance
trainTargets = gmultiply(targets,tr.trainMask);
valTargets = gmultiply(targets,tr.valMask);
testTargets = gmultiply(targets,tr.testMask);
trainPerformance = perform(net,trainTargets,outputs)
valPerformance = perform(net,valTargets,outputs)
testPerformance = perform(net,testTargets,outputs)

% View the Network
%view(net)

% Plots
% Uncomment these lines to enable various plots.
%figure, plotperform(tr)
%figure, plottrainstate(tr)
%figure, plotregression(targets,outputs)
%figure, plotresponse(targets,outputs)
%figure, ploterrcorr(errors)
%figure, plotinerrcorr(inputs,errors)

% Closed Loop Network
% Use this network to do multi-step prediction.
% The function CLOSELOOP replaces the feedback input with a direct
% connection from the outout layer.
netc = closeloop(net);
netc.name = [net.name ' - Closed Loop'];
%view(netc)
[xc,xic,aic,tc] = preparets(netc,inputSeries,{},targetSeries);
yc = netc(xc,xic,aic);
closedLoopPerformance = perform(netc,tc,yc)

% Early Prediction Network
% For some applications it helps to get the prediction a timestep early.
% The original network returns predicted y(t+1) at the same time it is given y(t+1).
% For some applications such as decision making, it would help to have predicted
% y(t+1) once y(t) is available, but before the actual y(t+1) occurs.
% The network can be made to return its output a timestep early by removing one delay
% so that its minimal tap delay is now 0 instead of 1.  The new network returns the
% same outputs as the original network, but outputs are shifted left one timestep.
nets = removedelay(net);
nets.name = [net.name ' - Predict One Step Ahead'];
view(nets)
[xs,xis,ais,ts] = preparets(nets,inputSeries,{},targetSeries);
ys = nets(xs,xis,ais);
earlyPredictPerformance = perform(nets,ts,ys)

%% Error distribution: Training and Test


%% Residual frequency distribution

%% Error distribution: Training and Test

targetVector = cell2mat(targets);
outputVector = cell2mat(outputs);

trainMask = cell2mat(tr.trainMask);
testMask  = cell2mat(tr.testMask);

trainErrors = targetVector(trainMask ~= 0) - ...
              outputVector(trainMask ~= 0);

testErrors = targetVector(testMask ~= 0) - ...
             outputVector(testMask ~= 0);

trainErrors = targetVector(trainMask ~= 0) - ...
              outputVector(trainMask ~= 0);

testErrors = targetVector(testMask ~= 0) - ...
             outputVector(testMask ~= 0);

nbins = 20;
allErrors = [trainErrors(:); testErrors(:)];

binEdges = linspace(min(allErrors),max(allErrors),nbins+1);
binCenters = (binEdges(1:end-1)+binEdges(2:end))/2;

trainCounts = hist(trainErrors,binCenters);
testCounts  = hist(testErrors,binCenters);

figure('Color','w','Position',[100 100 750 480]);

h = bar(binCenters,[trainCounts(:),testCounts(:)],'grouped');

set(h(1),'FaceColor',[0.20 0.43 0.72],'EdgeColor','none');
set(h(2),'FaceColor',[0.78 0.25 0.25],'EdgeColor','none');

hold on;
yl = ylim;
plot([0 0],yl,'k--','LineWidth',1.4);

xlabel('Prediction error, e','FontSize',15);
ylabel('Frequency','FontSize',15);

legend('Training','Test','Location','northwest');

box on;
set(gca,'FontSize',13,'LineWidth',1.2,...
    'TickDir','in','XGrid','off','YGrid','off');
