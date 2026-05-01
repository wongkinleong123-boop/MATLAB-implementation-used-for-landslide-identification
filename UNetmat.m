%% Landslide Segmentation Pipeline
% Author: [Luyu JU]
% Date:   [2025-10-27]

clear; clc; close all;

%% ------------------------------------------------------------------------
% Configuration
% -------------------------------------------------------------------------
rng(20240515);  % Reproducibility

dataRoot      = fullfile('..','Data');
resultsRoot   = fullfile(pwd,'results');

trainPrePath  = fullfile(dataRoot,'Image','Train','Train201404.tif');
trainPostPath = fullfile(dataRoot,'Image','Train','Train201701.tif');
trainLabelPath= fullfile(dataRoot,'Label','Train','LabelTrain.tif');

testPrePath   = fullfile(dataRoot,'Image','Test','Test201404.tif');
testPostPath  = fullfile(dataRoot,'Image','Test','Test201701.tif');
testLabelPath = fullfile(dataRoot,'Label','Test','LabelTest.tif');

trainMatPath  = fullfile(pwd,'train_data.mat');
trainPngPath  = fullfile(pwd,'train_labels.png');

segmentationPath = fullfile(resultsRoot,'segmentation.png');
groundTruthPath  = fullfile(resultsRoot,'ground_truth.png');
geoTiffPath      = fullfile(resultsRoot,'test_segmentation.tif');

classNames   = ["NoLandslides","Landslides"];
pixelLabelIds = 1:2;
cmap         = jet(numel(classNames));

%% ------------------------------------------------------------------------
% Data Loading & Preparation (Training)
% -------------------------------------------------------------------------
assert(isfile(trainPrePath)  && isfile(trainPostPath),  'Training imagery not found.');
assert(isfile(trainLabelPath),                         'Training labels not found.');

trainPreImg   = imread(trainPrePath);
trainPostImg  = imread(trainPostPath);
trainLabelRaw = imread(trainLabelPath);

trainLabels = remapLandslideLabels(trainLabelRaw);

trainData = cat(3, trainPreImg, trainPostImg);
% trainData = im2single(trainData);  

save(trainMatPath,'trainData','-v7.3');
imwrite(uint8(trainLabels),trainPngPath);

%% ------------------------------------------------------------------------
% Datastore Construction
% -------------------------------------------------------------------------
imds = imageDatastore(trainMatPath, ...
    'FileExtensions','.mat', ...
    'ReadFcn',@matReader);

pxds = pixelLabelDatastore(trainPngPath, classNames, pixelLabelIds);

patchSize       = [512, 512];
patchesPerImage = 160;

dsTrain = randomPatchExtractionDatastore(imds, pxds, patchSize, ...
    'PatchesPerImage', patchesPerImage);

%% ------------------------------------------------------------------------
% Network Definition
% -------------------------------------------------------------------------
inputTileSize = [patchSize size(trainData,3)];
lgraph = createUnet(inputTileSize);

disp('Network Layers:');
disp(lgraph.Layers);
analyzeNetwork(lgraph); % Optional interactive inspection

%% ------------------------------------------------------------------------
% Training Configuration
% -------------------------------------------------------------------------
initialLearningRate = 5e-2;
maxEpochs           = 30;
miniBatchSize       = 4;
l2reg               = 1e-4;

options = trainingOptions('sgdm', ...
    'InitialLearnRate',         initialLearningRate, ...
    'Momentum',                 0.9, ...
    'L2Regularization',         l2reg, ...
    'MaxEpochs',                maxEpochs, ...
    'MiniBatchSize',            miniBatchSize, ...
    'Shuffle',                  'every-epoch', ...
    'GradientThresholdMethod',  'l2norm', ...
    'GradientThreshold',        0.05, ...
    'LearnRateSchedule',        'piecewise', ...
    'LearnRateDropPeriod',      10, ...
    'LearnRateDropFactor',      0.1, ...
    'Plots',                    'training-progress', ...
    'VerboseFrequency',         20, ...
    'ExecutionEnvironment',     'auto');

%% ------------------------------------------------------------------------
% Model Training
% -------------------------------------------------------------------------
[net, ~] = trainNetwork(dsTrain, lgraph, options);
save('trainedModel.mat','net','options','inputTileSize','-v7.3');

%% ------------------------------------------------------------------------
% Data Loading (Testing)
% -------------------------------------------------------------------------
assert(isfile(testPrePath)  && isfile(testPostPath),  'Testing imagery not found.');
assert(isfile(testLabelPath),                         'Testing labels not found.');

testPreImg   = imread(testPrePath);
testPostImg  = imread(testPostPath);
testLabelRaw = imread(testLabelPath);

testLabels = remapLandslideLabels(testLabelRaw);
testData   = cat(3, testPreImg, testPostImg);
% testData   = im2single(testData);

%% ------------------------------------------------------------------------
% Inference
% -------------------------------------------------------------------------
segmentedImage = segmentImage(testData, net, patchSize);

segmentedImage = medfilt2(segmentedImage, [7 7], 'symmetric');

figure;
imshow(segmentedImage, []);
title('Segmented Image (Median Filtered)');

%% ------------------------------------------------------------------------
% Visualization
% -------------------------------------------------------------------------
rgbBands = [5 3 2];
if size(testData,3) >= max(rgbBands)
    rgbComposite = histeq(testData(:,:,rgbBands));
else
    warning('Insufficient spectral bands for RGB composite; using first three bands.');
    rgbComposite = histeq(testData(:,:,1:3));
end

overlayImage = labeloverlay(rgbComposite, segmentedImage, ...
    'Transparency', 0.5, ...
    'Colormap', cmap);
%% ------------------------------------------------------------------------
% Evaluation
% -------------------------------------------------------------------------
if ~exist(resultsRoot,'dir')
    mkdir(resultsRoot);
end

imwrite(uint8(segmentedImage), segmentationPath);
imwrite(uint8(testLabels),     groundTruthPath);

pxdsResults = pixelLabelDatastore(segmentationPath, classNames, pixelLabelIds);
pxdsTruth   = pixelLabelDatastore(groundTruthPath,  classNames, pixelLabelIds);

metrics = evaluateSemanticSegmentation(pxdsResults, pxdsTruth, 'Metrics', ...
    ["global-accuracy","accuracy","iou","weighted-iou","bfscore"]);

disp('Semantic Segmentation Metrics:');
disp(metrics.DataSetMetrics);

figure;
imshow(overlayImage);
title('Landslide Segmentation Overlay');
pixelLabelColorbar(classNames, cmap);

%% ------------------------------------------------------------------------
% GeoTIFF Export
% -------------------------------------------------------------------------


[~, spatialRef] = geotiffread(testPostPath);
geoInfo = geotiffinfo(testPostPath);

geotiffwrite(geoTiffPath, uint8(segmentedImage), spatialRef, ...
    'GeoKeyDirectoryTag', geoInfo.GeoTIFFTags.GeoKeyDirectoryTag);

fprintf('GeoTIFF written to: %s\n', geoTiffPath);

%% ------------------------------------------------------------------------
% Local Helper Functions
% -------------------------------------------------------------------------
function labels = remapLandslideLabels(labelImg)
    %REMAPLANDSLIDELABELS Convert raw labels to sequential class IDs.
    labels = zeros(size(labelImg), 'uint8');
    labels(labelImg ~= 255) = 1;  % No Landslides
    labels(labelImg == 255) = 2;  % Landslides
end

function iou = computeBinaryIoU(maskTruth, maskPred)
    %COMPUTEBINARYIOU Compute intersection-over-union for binary masks.
    validateattributes(maskTruth, {'logical','numeric'}, {'2d'}, mfilename, 'maskTruth');
    validateattributes(maskPred,  {'logical','numeric'}, {'2d','size',size(maskTruth)}, mfilename, 'maskPred');
    
    maskTruth = logical(maskTruth);
    maskPred  = logical(maskPred);
    
    intersection = nnz(maskTruth & maskPred);
    union        = nnz(maskTruth | maskPred);
    
    if union == 0
        iou = NaN;
    else
        iou = intersection / union;
    end
end