"""
Feature store for versioning and managing features.
"""
import pandas as pd
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List
from ..utils.logger import setup_logger

logger = setup_logger(__name__)


class FeatureStore:
    """Version and manage features for reproducibility."""
    
    def __init__(self, base_path: str = 'data/features'):
        """
        Initialize feature store.
        
        Args:
            base_path: Base path for storing features
        """
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)
        logger.info(f"FeatureStore initialized at {self.base_path}")
    
    def save_features(
        self,
        df: pd.DataFrame,
        version: str = 'v1',
        metadata: Dict[str, Any] = None
    ):
        """
        Save feature set with version and metadata.
        
        Args:
            df: Feature DataFrame
            version: Version identifier
            metadata: Additional metadata
        """
        # Save features as parquet (more efficient than CSV)
        feature_path = self.base_path / f"features_{version}.parquet"
        df.to_parquet(feature_path, index=False)
        logger.info(f"Saved features to {feature_path}")
        
        # Create metadata
        feature_metadata = {
            'version': version,
            'created_at': datetime.now().isoformat(),
            'num_samples': len(df),
            'num_features': len(df.columns),
            'feature_names': list(df.columns),
            'feature_types': {col: str(dtype) for col, dtype in df.dtypes.items()},
            'target_column': 'delivery_time' if 'delivery_time' in df.columns else None
        }
        
        # Add custom metadata
        if metadata:
            feature_metadata.update(metadata)
        
        # Save metadata
        metadata_path = self.base_path / f"metadata_{version}.json"
        with open(metadata_path, 'w') as f:
            json.dump(feature_metadata, f, indent=2)
        
        logger.info(f"Saved metadata to {metadata_path}")
        logger.info(f"Feature version {version}: {len(df)} samples, {len(df.columns)} features")
    
    def load_features(self, version: str = 'v1') -> pd.DataFrame:
        """
        Load feature set by version.
        
        Args:
            version: Version identifier
            
        Returns:
            Feature DataFrame
        """
        feature_path = self.base_path / f"features_{version}.parquet"
        
        if not feature_path.exists():
            raise FileNotFoundError(f"Feature version {version} not found: {feature_path}")
        
        logger.info(f"Loading features from {feature_path}")
        df = pd.read_parquet(feature_path)
        logger.info(f"Loaded {len(df)} samples with {len(df.columns)} features")
        
        return df
    
    def load_metadata(self, version: str = 'v1') -> Dict[str, Any]:
        """
        Load metadata for a feature version.
        
        Args:
            version: Version identifier
            
        Returns:
            Metadata dictionary
        """
        metadata_path = self.base_path / f"metadata_{version}.json"
        
        if not metadata_path.exists():
            raise FileNotFoundError(f"Metadata for version {version} not found")
        
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        return metadata
    
    def list_versions(self) -> List[str]:
        """
        List all available feature versions.
        
        Returns:
            List of version identifiers
        """
        versions = []
        
        for file_path in self.base_path.glob("features_*.parquet"):
            version = file_path.stem.replace('features_', '')
            versions.append(version)
        
        return sorted(versions)
    
    def compare_versions(self, version1: str, version2: str) -> Dict[str, Any]:
        """
        Compare two feature versions.
        
        Args:
            version1: First version
            version2: Second version
            
        Returns:
            Comparison report
        """
        meta1 = self.load_metadata(version1)
        meta2 = self.load_metadata(version2)
        
        comparison = {
            'version1': version1,
            'version2': version2,
            'sample_count_diff': meta2['num_samples'] - meta1['num_samples'],
            'feature_count_diff': meta2['num_features'] - meta1['num_features'],
            'new_features': list(set(meta2['feature_names']) - set(meta1['feature_names'])),
            'removed_features': list(set(meta1['feature_names']) - set(meta2['feature_names']))
        }
        
        return comparison
