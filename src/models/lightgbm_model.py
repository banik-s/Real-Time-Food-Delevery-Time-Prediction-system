"""
LightGBM model implementation.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from typing import Dict, List, Optional
from ..utils.logger import setup_logger

logger = setup_logger(__name__)


class LightGBMModel:
    """
    LightGBM model for delivery time prediction.
    """
    
    def __init__(self, params: Optional[Dict] = None):
        """
        Initialize LightGBM model.
        
        Args:
            params: Model hyperparameters
        """
        default_params = {
            'objective': 'regression',
            'metric': 'mae',
            'max_depth': 8,
            'learning_rate': 0.05,
            'n_estimators': 500,
            'num_leaves': 64,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'min_child_samples': 20,
            'reg_alpha': 0.1,
            'reg_lambda': 1.0,
            'random_state': 42,
            'n_jobs': -1,
            'verbose': -1
        }
        
        self.params = params if params else default_params
        self.model = lgb.LGBMRegressor(**self.params)
        self.is_trained = False
        self.feature_names = None
        self.categorical_features = None
        
        logger.info("LightGBMModel initialized")
        logger.info(f"Parameters: {self.params}")
    
    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        categorical_features: Optional[List[str]] = None,
        early_stopping_rounds: int = 50
    ):
        """
        Train the LightGBM model.
        
        Args:
            X: Training features
            y: Training target
            X_val: Validation features (optional)
            y_val: Validation target (optional)
            categorical_features: List of categorical feature names
            early_stopping_rounds: Early stopping patience
        """
        logger.info("Training LightGBM model...")
        logger.info(f"Training samples: {len(X)}, Features: {len(X.columns)}")
        
        self.feature_names = list(X.columns)
        self.categorical_features = categorical_features
        
        # Prepare evaluation set
        eval_set = None
        if X_val is not None and y_val is not None:
            eval_set = [(X_val, y_val)]
            logger.info(f"Validation samples: {len(X_val)}")
        
        # Train model
        callbacks = [lgb.early_stopping(early_stopping_rounds)] if eval_set else None
        
        self.model.fit(
            X, y,
            eval_set=eval_set,
            categorical_feature=categorical_features,
            callbacks=callbacks
        )
        
        self.is_trained = True
        logger.info("LightGBM training complete")
    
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
        
        return self.model.predict(X)
    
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
    
    def get_feature_importance(self, importance_type: str = 'gain') -> pd.DataFrame:
        """
        Get feature importance scores.
        
        Args:
            importance_type: Type of importance ('split' or 'gain')
            
        Returns:
            DataFrame with feature importance
        """
        if not self.is_trained:
            raise ValueError("Model must be trained first")
        
        if importance_type == 'gain':
            importance = self.model.booster_.feature_importance(importance_type='gain')
        else:
            importance = self.model.feature_importances_
        
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance
        })
        
        importance_df = importance_df.sort_values('importance', ascending=False)
        
        return importance_df
    
    def get_params(self) -> Dict:
        """Get model parameters."""
        return self.params.copy()
