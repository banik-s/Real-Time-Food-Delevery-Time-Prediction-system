"""
Ensemble model combining multiple base models.
"""
import numpy as np
import pandas as pd
from typing import List, Dict, Optional
from ..utils.logger import setup_logger

logger = setup_logger(__name__)


class EnsembleModel:
    """
    Weighted ensemble of multiple models.
    """
    
    def __init__(self, models: List, weights: Optional[List[float]] = None):
        """
        Initialize ensemble model.
        
        Args:
            models: List of trained model objects
            weights: Weights for each model (must sum to 1)
        """
        self.models = models
        
        # Default to equal weights
        if weights is None:
            self.weights = [1.0 / len(models)] * len(models)
        else:
            # Normalize weights
            total = sum(weights)
            self.weights = [w / total for w in weights]
        
        logger.info(f"EnsembleModel initialized with {len(models)} models")
        logger.info(f"Weights: {self.weights}")
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make ensemble predictions.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            Weighted average predictions
        """
        predictions = []
        
        for model in self.models:
            pred = model.predict(X)
            predictions.append(pred)
        
        # Stack predictions and calculate weighted average
        predictions = np.array(predictions)
        ensemble_pred = np.average(predictions, axis=0, weights=self.weights)
        
        return ensemble_pred
    
    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """
        Evaluate ensemble performance.
        
        Args:
            X: Feature DataFrame
            y: True target values
            
        Returns:
            Dictionary of metrics
        """
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
        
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
    
    def get_individual_predictions(self, X: pd.DataFrame) -> Dict[str, np.ndarray]:
        """
        Get predictions from each individual model.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            Dictionary with predictions from each model
        """
        individual_preds = {}
        
        for idx, model in enumerate(self.models):
            model_name = f"model_{idx}_{model.__class__.__name__}"
            individual_preds[model_name] = model.predict(X)
        
        return individual_preds
    
    def optimize_weights(
        self,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        method: str = 'grid_search'
    ) -> List[float]:
        """
        Optimize ensemble weights on validation set.
        
        Args:
            X_val: Validation features
            y_val: Validation target
            method: Optimization method ('grid_search' or 'minimize')
            
        Returns:
            Optimized weights
        """
        from sklearn.metrics import mean_absolute_error
        from itertools import product
        
        logger.info("Optimizing ensemble weights...")
        
        # Get predictions from all models
        predictions = [model.predict(X_val) for model in self.models]
        predictions = np.array(predictions)
        
        if method == 'grid_search':
            # Grid search over possible weight combinations
            best_mae = float('inf')
            best_weights = self.weights
            
            # Generate weight combinations (resolution: 0.1)
            weight_options = np.arange(0, 1.1, 0.1)
            
            for combo in product(weight_options, repeat=len(self.models)):
                if abs(sum(combo) - 1.0) < 0.01:  # Weights must sum to 1
                    weighted_pred = np.average(predictions, axis=0, weights=combo)
                    mae = mean_absolute_error(y_val, weighted_pred)
                    
                    if mae < best_mae:
                        best_mae = mae
                        best_weights = list(combo)
            
            self.weights = best_weights
            logger.info(f"Optimized weights: {self.weights} (MAE: {best_mae:.4f})")
            
            return self.weights
        
        else:
            raise ValueError(f"Unknown optimization method: {method}")
