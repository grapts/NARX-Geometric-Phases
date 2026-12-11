MATLAB code and datasets for NARX neural-network prediction of critical parameters in weak-measurement-induced geometric phases.

This repository contains the MATLAB implementation and numerical datasets associated with the manuscript:

A Proficiency Assessment of Nonlinear Autoregressive with Exogenous Inputs Neural Networks in Weak-Measurement-Induced Geometric Phases

Author: Graciana Puentes

1. Overview

This repository provides the computational framework used to investigate the prediction of critical parameters associated with weak-measurement-induced geometric phases using nonlinear autoregressive neural networks with exogenous inputs (NARX-NN).

The implementation employs Bayesian Regularization for network training and evaluates predictive accuracy through regression analysis, error distributions, and statistical performance metrics.

The repository includes the main neural-network implementation, numerical datasets, and MATLAB scripts for generating the figures and evaluating prediction accuracy.

2. Repository contents

File

Description

1. Main_NARXNN.m

Main MATLAB implementation of the NARX neural network, including data preprocessing, network configuration, training, prediction, and performance evaluation.

2. data_cluster_W_c_0_10.txt

Numerical dataset used as input to the NARX-NN implementation.

3. Error_Distribution.m

Analysis and visualization of training and testing prediction-error distributions.

3. Regression.m

Regression analysis comparing network outputs with target values.

regression_density_plot.m

Generation of the regression-density visualization.
