"""
Preprocessing script to clean and prepare data.

Usage:
    python scripts/preprocess.py
"""
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.data.data_loader import DataLoader
from src.data.preprocessor import DataPreprocessor
from src.features.feature_engineer import FeatureEngineer
from src.utils.logger import setup_logger
import pandas as pd

logger = setup_logger(__name__)


def main():
    """Run the preprocessing pipeline."""
    logger.info("=" * 80)
    logger.info("STARTING DATA PREPROCESSING PIPELINE")
    logger.info("=" * 80)
    
    # 1. Load data
    logger.info("\n[1/4] Loading data...")
    data_loader = DataLoader()
    train_df, test_df = data_loader.load_data()
    
    # 2. Preprocess data
    logger.info("\n[2/4] Preprocessing data...")
    preprocessor = DataPreprocessor()
    
    train_clean = preprocessor.preprocess(train_df, is_train=True)
    test_clean = preprocessor.preprocess(test_df, is_train=False)
    
    # Save preprocessed data
    preprocessor.save_processed_data(train_clean, 'train_preprocessed.csv')
    preprocessor.save_processed_data(test_clean, 'test_preprocessed.csv')
    
    # 3. Feature engineering
    logger.info("\n[3/4] Engineering features...")
    feature_engineer = FeatureEngineer()
    
    train_features = feature_engineer.create_features(train_clean, is_train=True)
    test_features = feature_engineer.create_features(test_clean, is_train=False)
    
    # Save features
    output_path = Path('data/features')
    output_path.mkdir(parents=True, exist_ok=True)
    
    train_features.to_csv(output_path / 'train_features.csv', index=False)
    test_features.to_csv(output_path / 'test_features.csv', index=False)
    
    logger.info(f"Saved train features: {train_features.shape}")
    logger.info(f"Saved test features: {test_features.shape}")
    
    # 4. Summary
    logger.info("\n[4/4] Preprocessing Summary")
    logger.info("=" * 80)
    logger.info(f"Training samples: {len(train_features):,}")
    logger.info(f"Test samples: {len(test_features):,}")
    logger.info(f"Total features: {len(train_features.columns)}")
    logger.info(f"Target variable: delivery_time")
    logger.info(f"Target range: {train_features['delivery_time'].min():.1f} - {train_features['delivery_time'].max():.1f} minutes")
    logger.info(f"Target mean: {train_features['delivery_time'].mean():.2f} minutes")
    
    # Feature list
    feature_names = feature_engineer.get_feature_names()
    logger.info(f"\nEngineered features ({len(feature_names)}):")
    for idx, feat in enumerate(feature_names, 1):
        logger.info(f"  {idx:2d}. {feat}")
    
    logger.info("\n" + "=" * 80)
    logger.info("PREPROCESSING COMPLETE!")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
