from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
                             accuracy_score, precision_score, recall_score, f1_score, 
                             confusion_matrix)
import numpy as np
import pandas as pd
import os
from .config import METRICS_DIR

def evaluate_regression(y_true, y_pred):
    """Calculate RMSE, MAE, and R2 score for regression tasks."""
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    return {
        'RMSE': rmse,
        'MAE': mae,
        'R2': r2
    }

def evaluate_classification(y_true, y_pred, average='weighted'):
    """Calculate Accuracy, Precision, Recall, F1, and Confusion Matrix for classification."""
    # If y_pred is probability (from softmax), get class index
    if len(y_pred.shape) > 1 and y_pred.shape[1] > 1:
        y_pred = np.argmax(y_pred, axis=1)
        
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average=average, zero_division=0)
    recall = recall_score(y_true, y_pred, average=average, zero_division=0)
    f1 = f1_score(y_true, y_pred, average=average, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    
    return {
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1,
        'Confusion Matrix': cm
    }

def save_metrics(metrics, filename):
    """Save scalar metrics to a CSV file, excluding complex objects like confusion matrices."""
    # Flat metrics only (exclude confusion matrix for CSV)
    flat_metrics = {k: v for k, v in metrics.items() if k != 'Confusion Matrix'}
    df = pd.DataFrame([flat_metrics])
    
    path = os.path.join(METRICS_DIR, filename)
    df.to_csv(path, index=False)
    print(f"Metrics saved to {path}")
