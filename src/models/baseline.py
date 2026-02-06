"""
Baseline model - Simple Linear Regression.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from typing import Dict
from ..utils.logger import setup_logger

logger = setup_logger(__name__)


class BaselineModel:
    """
    Simple baseline using Linear Regression with distance and prep time.
    """
    
    def __init__(self):
        """Initialize baseline model."""
        self.model = LinearRegression()
        self.feature_names = ['distance_km', 'prep_time']
        self.is_trained = False
        logger.info("BaselineModel initialized (Linear Regression)")
    
    def fit(self, X: pd.DataFrame, y: pd.Series):
        """
        Train the baseline model.
        
        Args:
            X: Feature DataFrame
            y: Target Series
        """
        logger.info("Training baseline model...")
        
        # Select only required features
        X_subset = X[self.feature_names]
        
        # Train model
        self.model.fit(X_subset, y)
        self.is_trained = True
        
        # Log coefficients
        logger.info(f"Model coefficients:")
        for feat, coef in zip(self.feature_names, self.model.coef_):
            logger.info(f"  {feat}: {coef:.4f}")
        logger.info(f"  Intercept: {self.model.intercept_:.4f}")
        
        logger.info("Baseline model training complete")
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            Predictions array
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        X_subset = X[self.feature_names]
        return self.model.predict(X_subset)
    
    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """
        Evaluate model performance.
        
        Args:
            X: Feature DataFrame
            y: True target values
            
        Returns:
            Dictionary of metrics
        """
        predictions = self.predict(X)
        
        metrics = {
            'mae': mean_absolute_error(y, predictions),
            'rmse': np.sqrt(mean_squared_error(y, predictions)),
            'r2': r2_score(y, predictions)
        }
        
        # Accuracy within threshold
        errors = np.abs(y - predictions)
        metrics['accuracy_5min'] = (errors <= 5.0).sum() / len(y)
        metrics['accuracy_3min'] = (errors <= 3.0).sum() / len(y)
        
        return metrics
    
    def get_params(self) -> Dict:
        """Get model parameters."""
        return {
            'model_type': 'LinearRegression',
            'features_used': self.feature_names,
            'n_features': len(self.feature_names)
        }
