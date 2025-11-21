# Logistic Regression

This project implements a logistic regression classifier from scratch using NumPy, with a focus on binary classification for predicting the 10-year risk of coronary heart disease (CHD) using the Framingham dataset.

## Project Overview

The notebook contains a complete implementation of logistic regression, including:

- Data loading and exploration
- Data preprocessing and train/validation/test splits
- Logistic regression model implementation with gradient descent
- Custom loss function with L2 regularization and class weighting
- Model evaluation metrics (accuracy, precision, recall, F1-score, MSE, log loss)
- ROC curve and precision-recall curve visualization
- Threshold optimization for binary classification

## Key Features

### Model Implementation
- Sigmoid function: For probability estimation
- Gradient descent: Custom implementation with configurable learning rate and iterations
- L2 regularization: To prevent overfitting
- Class weighting: To handle imbalanced datasets
- Loss function: Weighted cross-entropy with L2 penalty

### Data Handling
- Stratified splitting: Maintains class distribution across train/validation/test sets
- Upsampling: (It is optional but has been used) balancing of minority class in training data
- Feature selection: Drops near-constant columns

### Evaluation Metrics
- Confusion matrix calculation
- Accuracy, precision, recall, F1-score
- Mean squared error and log loss
- ROC curves and precision-recall curves
- Threshold optimization for F1-score maximization

## Dataset

The project uses the Framingham Heart Study dataset which contains:
- 16 features
- Target variable: `TenYearCHD` (10-year risk of coronary heart disease)

### Key Features:
- Demographic: `male`, `age`, `education`
- Lifestyle: `currentSmoker`, `cigsPerDay`
- Medical history: `prevalentStroke`, `prevalentHyp`, `diabetes`, `BPMeds`
- Medical measurements: `totChol`, `sysBP`, `diaBP`, `BMI`, `heartRate`, `glucose`

## Model Performance

The implemented logistic regression model achieves:
- Accuracy: 72.67%
- Precision: 30.57%
- Recall: 62.79%
- F1-score: 41.12%
- MSE: 0.295
- Log Loss: 0.811

## Configuration Parameters

Key hyperparameters that can be tuned:
- `test_p = 0.20` - Test set size
- `val_p = 0.20` - Validation set size (from training data)
- `lr = 0.01` - Learning rate
- `it = 10000` - Number of iterations
- `l2 = 1e-2` - L2 regularization strength
- `pos_w = 2.0` - Class weight for positive class

## Usage

1. Load the Framingham dataset (`framingham.csv`)
2. Run the data exploration section to understand the dataset
3. Execute the model training and evaluation cells
4. View performance metrics and visualization plots

## Requirements

- Python 3.x
- NumPy
- Pandas
- Matplotlib

## Files

- `Logistic Regression.ipynb` - Main notebook with implementation(I have also included a .py file which I obtained by File->Save and Export Notebook as-> Executable File however the jupyter notebook was used for creating this project)
- `framingham.csv` - Dataset file
