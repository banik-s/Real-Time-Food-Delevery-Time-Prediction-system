"""
Custom metrics for model evaluation.
"""
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from typing import Dict, Tuple


def calculate_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Calculate comprehensive regression metrics.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        
    Returns:
        Dictionary of metrics
    """
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    
    # Custom business metric: Accuracy within threshold
    accuracy_5min = accuracy_within_threshold(y_true, y_pred, threshold=5.0)
    accuracy_3min = accuracy_within_threshold(y_true, y_pred, threshold=3.0)
    
    # Mean Absolute Percentage Error
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    
    return {
        'mae': mae,
        'rmse': rmse,
        'r2': r2,
        'mape': mape,
        'accuracy_within_5min': accuracy_5min,
        'accuracy_within_3min': accuracy_3min
    }


def accuracy_within_threshold(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float = 5.0
) -> float:
    """
    Calculate percentage of predictions within threshold.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        threshold: Acceptable error threshold (minutes)
        
    Returns:
        Accuracy percentage (0-1)
    """
    errors = np.abs(y_true - y_pred)
    within_threshold = (errors <= threshold).sum()
    return within_threshold / len(y_true)


def calculate_prediction_intervals(
    y_pred: np.ndarray,
    std: float = 5.0,
    confidence: float = 0.95
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calculate prediction intervals.
    
    Args:
        y_pred: Predicted values
        std: Standard deviation of predictions
        confidence: Confidence level (default 95%)
        
    Returns:
        Tuple of (lower_bound, upper_bound)
    """
    # Simple approach: use normal distribution
    from scipy.stats import norm
    
    z_score = norm.ppf((1 + confidence) / 2)
    margin = z_score * std
    
    lower_bound = y_pred - margin
    upper_bound = y_pred + margin
    
    return lower_bound, upper_bound
