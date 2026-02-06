"""
XGBoost model implementation.
"""
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from typing import Dict, List, Optional
from ..utils.logger import setup_logger

logger = setup_logger(__name__)


class XGBoostModel:
    """
    XGBoost model for delivery time prediction.
    """
    
    def __init__(self, params: Optional[Dict] = None):
        """
        Initialize XGBoost model.
        
        Args:
            params: Model hyperparameters
        """
        default_params = {
            'objective': 'reg:squarederror',
            'max_depth': 8,
            'learning_rate': 0.05,
            'n_estimators': 500,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'min_child_weight': 3,
            'gamma': 0.1,
            'reg_alpha': 0.1,
            'reg_lambda': 1.0,
            'random_state': 42,
            'n_jobs': -1
        }
        
        self.params = params if params else default_params
        self.model = xgb.XGBRegressor(**self.params)
        self.is_trained = False
        self.feature_names = None
        
        logger.info("XGBoostModel initialized")
        logger.info(f"Parameters: {self.params}")
    
    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        early_stopping_rounds: int = 50
    ):
        """
        Train the XGBoost model.
        
        Args:
            X: Training features
            y: Training target
            X_val: Validation features (optional)
            y_val: Validation target (optional)
            early_stopping_rounds: Early stopping patience
        """
        logger.info("Training XGBoost model...")
        logger.info(f"Training samples: {len(X)}, Features: {len(X.columns)}")
        
        self.feature_names = list(X.columns)
        
        # Prepare evaluation set
        eval_set = [(X, y)]
        if X_val is not None and y_val is not None:
            eval_set.append((X_val, y_val))
            logger.info(f"Validation samples: {len(X_val)}")
        
        # Train model - handle different XGBoost API versions
        try:
            # Try new API (XGBoost >= 2.0) - no early_stopping_rounds in fit()
            self.model.set_params(early_stopping_rounds=early_stopping_rounds)
            self.model.fit(
                X, y,
                eval_set=eval_set,
                verbose=False
            )
        except TypeError:
            # Fallback to old API (XGBoost < 2.0)
            self.model.fit(
                X, y,
                eval_set=eval_set,
                early_stopping_rounds=early_stopping_rounds,
                verbose=False
            )
        
        self.is_trained = True
        logger.info(f"XGBoost training complete. Best iteration: {self.model.best_iteration}")
    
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
            importance_type: Type of importance ('gain', 'weight', 'cover')
            
        Returns:
            DataFrame with feature importance
        """
        if not self.is_trained:
            raise ValueError("Model must be trained first")
        
        importance = self.model.get_booster().get_score(importance_type=importance_type)
        
        # Convert to DataFrame
        importance_df = pd.DataFrame({
            'feature': list(importance.keys()),
            'importance': list(importance.values())
        })
        
        importance_df = importance_df.sort_values('importance', ascending=False)
        
        return importance_df
    
    def get_params(self) -> Dict:
        """Get model parameters."""
        return self.params.copy()
