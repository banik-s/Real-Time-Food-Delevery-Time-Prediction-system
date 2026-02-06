"""
Model training script with all models.

Usage:
    python scripts/train.py
"""
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

from src.models.baseline import BaselineModel
from src.models.xgboost_model import XGBoostModel
from src.models.lightgbm_model import LightGBMModel
from src.models.ensemble import EnsembleModel
from src.utils.logger import setup_logger
from src.utils.metrics import calculate_regression_metrics
from src.features.feature_engineer import FeatureEngineer

logger = setup_logger(__name__)


def load_features():
    """Load preprocessed features."""
    logger.info("Loading preprocessed features...")
    
    train_df = pd.read_csv('data/features/train_features.csv')
    logger.info(f"Loaded training data: {train_df.shape}")
    
    return train_df


def prepare_data(df: pd.DataFrame):
    """Prepare training and validation sets."""
    logger.info("Preparing train/validation split...")
    
    # Get feature names
    feature_engineer = FeatureEngineer()
    feature_names = feature_engineer.get_feature_names()
    
    # Filter to only available features
    available_features = [f for f in feature_names if f in df.columns]
    logger.info(f"Using {len(available_features)} features")
    
    # Split features and target
    X = df[available_features]
    y = df['delivery_time']
    
    # Train/validation split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.15, random_state=42
    )
    
    logger.info(f"Train: {len(X_train)}, Validation: {len(X_val)}")
    
    return X_train, X_val, y_train, y_val, available_features


def train_baseline(X_train, X_val, y_train, y_val):
    """Train baseline model."""
    logger.info("\n" + "="*80)
    logger.info("TRAINING BASELINE MODEL")
    logger.info("="*80)
    
    model = BaselineModel()
    model.fit(X_train, y_train)
    
    # Evaluate
    train_metrics = model.evaluate(X_train, y_train)
    val_metrics = model.evaluate(X_val, y_val)
    
    logger.info("\nBaseline Performance:")
    logger.info(f"  Train MAE: {train_metrics['mae']:.3f} min")
    logger.info(f"  Val MAE: {val_metrics['mae']:.3f} min")
    logger.info(f"  Val RMSE: {val_metrics['rmse']:.3f} min")
    logger.info(f"  Val R²: {val_metrics['r2']:.3f}")
    logger.info(f"  Val Accuracy (±5 min): {val_metrics['accuracy_5min']:.1%}")
    
    return model, val_metrics


def train_xgboost(X_train, X_val, y_train, y_val):
    """Train XGBoost model."""
    logger.info("\n" + "="*80)
    logger.info("TRAINING XGBOOST MODEL")
    logger.info("="*80)
    
    model = XGBoostModel()
    model.fit(X_train, y_train, X_val, y_val, early_stopping_rounds=50)
    
    # Evaluate
    train_metrics = model.evaluate(X_train, y_train)
    val_metrics = model.evaluate(X_val, y_val)
    
    logger.info("\nXGBoost Performance:")
    logger.info(f"  Train MAE: {train_metrics['mae']:.3f} min")
    logger.info(f"  Val MAE: {val_metrics['mae']:.3f} min")
    logger.info(f"  Val RMSE: {val_metrics['rmse']:.3f} min")
    logger.info(f"  Val R²: {val_metrics['r2']:.3f}")
    logger.info(f"  Val Accuracy (±5 min): {val_metrics['accuracy_5min']:.1%}")
    logger.info(f"  Val Accuracy (±3 min): {val_metrics['accuracy_3min']:.1%}")
    
    # Feature importance
    logger.info("\nTop 10 Important Features:")
    importance_df = model.get_feature_importance()
    for idx, row in importance_df.head(10).iterrows():
        logger.info(f"  {idx+1}. {row['feature']}: {row['importance']:.2f}")
    
    return model, val_metrics


def train_lightgbm(X_train, X_val, y_train, y_val):
    """Train LightGBM model."""
    logger.info("\n" + "="*80)
    logger.info("TRAINING LIGHTGBM MODEL")
    logger.info("="*80)
    
    model = LightGBMModel()
    model.fit(X_train, y_train, X_val, y_val, early_stopping_rounds=50)
    
    # Evaluate
    train_metrics = model.evaluate(X_train, y_train)
    val_metrics = model.evaluate(X_val, y_val)
    
    logger.info("\nLightGBM Performance:")
    logger.info(f"  Train MAE: {train_metrics['mae']:.3f} min")
    logger.info(f"  Val MAE: {val_metrics['mae']:.3f} min")
    logger.info(f"  Val RMSE: {val_metrics['rmse']:.3f} min")
    logger.info(f"  Val R²: {val_metrics['r2']:.3f}")
    logger.info(f"  Val Accuracy (±5 min): {val_metrics['accuracy_5min']:.1%}")
    logger.info(f"  Val Accuracy (±3 min): {val_metrics['accuracy_3min']:.1%}")
    
    # Feature importance
    logger.info("\nTop 10 Important Features:")
    importance_df = model.get_feature_importance()
    for idx, row in importance_df.head(10).iterrows():
        logger.info(f"  {idx+1}. {row['feature']}: {row['importance']:.2f}")
    
    return model, val_metrics


def train_ensemble(models, X_val, y_val):
    """Train ensemble model."""
    logger.info("\n" + "="*80)
    logger.info("TRAINING ENSEMBLE MODEL")
    logger.info("="*80)
    
    # Initial equal weights
    ensemble = EnsembleModel(models)
    
    # Optimize weights
    optimized_weights = ensemble.optimize_weights(X_val, y_val)
    logger.info(f"Optimized weights: {optimized_weights}")
    
    # Evaluate
    val_metrics = ensemble.evaluate(X_val, y_val)
    
    logger.info("\nEnsemble Performance:")
    logger.info(f"  Val MAE: {val_metrics['mae']:.3f} min")
    logger.info(f"  Val RMSE: {val_metrics['rmse']:.3f} min")
    logger.info(f"  Val R²: {val_metrics['r2']:.3f}")
    logger.info(f"  Val Accuracy (±5 min): {val_metrics['accuracy_5min']:.1%}")
    logger.info(f"  Val Accuracy (±3 min): {val_metrics['accuracy_3min']:.1%}")
    
    return ensemble, val_metrics


def save_models(baseline, xgboost_model, lgbm_model, ensemble):
    """Save trained models."""
    import joblib
    
    models_dir = Path('models')
    models_dir.mkdir(exist_ok=True)
    
    joblib.dump(baseline, models_dir / 'baseline_model.pkl')
    joblib.dump(xgboost_model, models_dir / 'xgboost_model.pkl')
    joblib.dump(lgbm_model, models_dir / 'lightgbm_model.pkl')
    joblib.dump(ensemble, models_dir / 'ensemble_model.pkl')
    
    logger.info(f"\nModels saved to {models_dir}/")


def main():
    """Run the training pipeline."""
    logger.info("=" * 80)
    logger.info("MODEL TRAINING PIPELINE")
    logger.info("=" * 80)
    
    # Load data
    train_df = load_features()
    
    # Prepare data
    X_train, X_val, y_train, y_val, features = prepare_data(train_df)
    
    # Train all models
    baseline, baseline_metrics = train_baseline(X_train, X_val, y_train, y_val)
    xgb_model, xgb_metrics = train_xgboost(X_train, X_val, y_train, y_val)
    lgbm_model, lgbm_metrics = train_lightgbm(X_train, X_val, y_train, y_val)
    
    # Train ensemble (exclude baseline for better performance)
    ensemble, ensemble_metrics = train_ensemble(
        [xgb_model, lgbm_model],
        X_val, y_val
    )
    
    # Final comparison
    logger.info("\n" + "="*80)
    logger.info("FINAL MODEL COMPARISON")
    logger.info("="*80)
    
    results = pd.DataFrame({
        'Model': ['Baseline', 'XGBoost', 'LightGBM', 'Ensemble'],
        'MAE': [
            baseline_metrics['mae'],
            xgb_metrics['mae'],
            lgbm_metrics['mae'],
            ensemble_metrics['mae']
        ],
        'RMSE': [
            baseline_metrics['rmse'],
            xgb_metrics['rmse'],
            lgbm_metrics['rmse'],
            ensemble_metrics['rmse']
        ],
        'R²': [
            baseline_metrics['r2'],
            xgb_metrics['r2'],
            lgbm_metrics['r2'],
            ensemble_metrics['r2']
        ],
        'Acc (±5min)': [
            baseline_metrics['accuracy_5min'],
            xgb_metrics['accuracy_5min'],
            lgbm_metrics['accuracy_5min'],
            ensemble_metrics['accuracy_5min']
        ]
    })
    
    print("\n" + results.to_string(index=False))
    
    # Save models
    save_models(baseline, xgb_model, lgbm_model, ensemble)
    
    # Save results
    results.to_csv('reports/model_comparison.csv', index=False)
    logger.info("\nResults saved to reports/model_comparison.csv")
    
    logger.info("\n" + "="*80)
    logger.info("TRAINING COMPLETE!")
    logger.info("="*80)


if __name__ == "__main__":
    main()
