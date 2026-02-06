"""
Data loading utilities.
"""
import pandas as pd
from pathlib import Path
from typing import Tuple
from ..utils.logger import setup_logger
from ..utils.config import config

logger = setup_logger(__name__)


class DataLoader:
    """Load raw data from CSV files."""
    
    def __init__(self, data_path: str = None):
        """
        Initialize DataLoader.
        
        Args:
            data_path: Path to data directory (default from config)
        """
        raw_path = data_path or config.get('data.raw_data_path', 'data/raw')
        
        # If it's not an absolute path, resolve it relative to project root
        if not Path(raw_path).is_absolute():
            # Get project root (same logic as config)
            current_file = Path(__file__).resolve()
            project_root = current_file.parent.parent.parent
            self.data_path = project_root / raw_path
        else:
            self.data_path = Path(raw_path)
        
        logger.info(f"DataLoader initialized with path: {self.data_path}")
    
    def load_train_data(self) -> pd.DataFrame:
        """
        Load training data.
        
        Returns:
            Training DataFrame
        """
        train_file = config.get('data.train_file', 'train.csv')
        train_path = self.data_path / train_file
        
        if not train_path.exists():
            raise FileNotFoundError(f"Training file not found: {train_path}")
        
        logger.info(f"Loading training data from {train_path}")
        df = pd.read_csv(train_path)
        logger.info(f"Loaded {len(df):,} training samples with {len(df.columns)} columns")
        
        return df
    
    def load_test_data(self) -> pd.DataFrame:
        """
        Load test data.
        
        Returns:
            Test DataFrame
        """
        test_file = config.get('data.test_file', 'test.csv')
        test_path = self.data_path / test_file
        
        if not test_path.exists():
            raise FileNotFoundError(f"Test file not found: {test_path}")
        
        logger.info(f"Loading test data from {test_path}")
        df = pd.read_csv(test_path)
        logger.info(f"Loaded {len(df):,} test samples with {len(df.columns)} columns")
        
        return df
    
    def load_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load both training and test data.
        
        Returns:
            Tuple of (train_df, test_df)
        """
        train_df = self.load_train_data()
        test_df = self.load_test_data()
        
        return train_df, test_df
