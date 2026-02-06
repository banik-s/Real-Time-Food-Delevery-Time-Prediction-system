"""
Data preprocessing pipeline.
"""
import pandas as pd
import numpy as np
import re
from pathlib import Path
from typing import Optional
from ..utils.logger import setup_logger
from ..utils.config import config

logger = setup_logger(__name__)


class DataPreprocessor:
    """
    Handles all data cleaning and preprocessing steps.
    """
    
    def __init__(self):
        """Initialize preprocessor with configuration."""
        self.config = config
        logger.info("DataPreprocessor initialized")
    
    def preprocess(self, df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
        """
        Apply all preprocessing steps.
        
        Args:
            df: Input DataFrame
            is_train: Whether this is training data (has target column)
            
        Returns:
            Preprocessed DataFrame
        """
        logger.info(f"Starting preprocessing for {'training' if is_train else 'test'} data")
        logger.info(f"Initial shape: {df.shape}")
        
        # Create a copy to avoid modifying original
        df = df.copy()
        
        # Step 1: Fix 'NaN' strings
        df = self._fix_nan_strings(df)
        
        # Step 2: Extract numeric target (only for training data)
        if is_train and 'Time_taken(min)' in df.columns:
            df['delivery_time'] = df['Time_taken(min)'].apply(self._extract_time)
            logger.info(f"Extracted delivery_time: min={df['delivery_time'].min()}, max={df['delivery_time'].max()}")
        
        # Step 3: Convert data types
        df = self._convert_data_types(df)
        
        # Step 4: Strip spaces from categorical columns
        df = self._clean_categorical_columns(df)
        
        # Step 5: Handle missing values
        if config.get('preprocessing.handle_missing', True):
            df = self._handle_missing_values(df)
        
        # Step 6: Cap outliers (distance will be calculated later)
        # We'll handle this in feature engineering after distance calculation
        
        logger.info(f"Preprocessing complete. Final shape: {df.shape}")
        return df
    
    def _fix_nan_strings(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Replace 'NaN', 'conditions NaN' strings with actual np.nan.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with fixed NaN values
        """
        logger.info("Fixing 'NaN' string values")
        
        # Columns that might have 'NaN' strings
        columns_to_fix = [
            'Weatherconditions', 'Road_traffic_density', 
            'Festival', 'City', 'multiple_deliveries'
        ]
        
        for col in columns_to_fix:
            if col in df.columns:
                # Replace various forms of 'NaN' strings
                df[col] = df[col].replace({
                    'NaN': np.nan,
                    'conditions NaN': np.nan,
                    ' NaN': np.nan,
                    'NaN ': np.nan
                })
        
        return df
    
    def _extract_time(self, time_str) -> Optional[float]:
        """
        Extract numeric value from time string like '(min) 24'.
        
        Args:
            time_str: Time string
            
        Returns:
            Numeric time value or np.nan
        """
        if pd.isna(time_str):
            return np.nan
        
        # Extract digits from the string
        match = re.search(r'(\d+)', str(time_str))
        return float(match.group(1)) if match else np.nan
    
    def _convert_data_types(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Convert string columns to appropriate data types.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with corrected data types
        """
        logger.info("Converting data types")
        
        # Numeric columns that might be stored as strings
        numeric_columns = {
            'Delivery_person_Age': 'delivery_person_age',
            'Delivery_person_Ratings': 'delivery_person_rating',
            'multiple_deliveries': 'multiple_deliveries'
        }
        
        for old_col, new_col in numeric_columns.items():
            if old_col in df.columns:
                df[new_col] = pd.to_numeric(df[old_col], errors='coerce')
        
        # Vehicle condition should be int
        if 'Vehicle_condition' in df.columns:
            df['vehicle_condition'] = df['Vehicle_condition'].astype('int64')
        
        return df
    
    def _clean_categorical_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Strip leading/trailing spaces from categorical columns.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with cleaned categorical columns
        """
        logger.info("Cleaning categorical columns")
        
        categorical_cols = [
            'Weatherconditions', 'Road_traffic_density', 'Type_of_order',
            'Type_of_vehicle', 'Festival', 'City'
        ]
        
        for col in categorical_cols:
            if col in df.columns:
                # Strip spaces and clean 'conditions' prefix from weather
                df[col] = df[col].str.strip()
                if col == 'Weatherconditions':
                    df[col] = df[col].str.replace('conditions ', '', regex=False)
        
        return df
    
    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing values based on configuration strategy.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with imputed missing values
        """
        logger.info("Handling missing values")
        
        missing_before = df.isnull().sum().sum()
        logger.info(f"Total missing values before imputation: {missing_before}")
        
        # Get strategies from config
        numerical_strategy = config.get('preprocessing.missing_strategy.numerical', 'median')
        categorical_strategy = config.get('preprocessing.missing_strategy.categorical', 'mode')
        
        # Numerical columns
        numerical_cols = [
            'delivery_person_age', 'delivery_person_rating', 
            'vehicle_condition', 'multiple_deliveries'
        ]
        
        for col in numerical_cols:
            if col in df.columns and df[col].isnull().any():
                if numerical_strategy == 'median':
                    fill_value = df[col].median()
                elif numerical_strategy == 'mean':
                    fill_value = df[col].mean()
                else:
                    fill_value = 0
                
                df[col].fillna(fill_value, inplace=True)
                logger.info(f"Filled {col} with {numerical_strategy}: {fill_value}")
        
        # Categorical columns
        categorical_cols = [
            'Weatherconditions', 'Road_traffic_density', 
            'Type_of_order', 'Type_of_vehicle', 'Festival', 'City'
        ]
        
        for col in categorical_cols:
            if col in df.columns and df[col].isnull().any():
                if categorical_strategy == 'mode' and not df[col].mode().empty:
                    fill_value = df[col].mode()[0]
                else:
                    fill_value = 'Unknown'
                
                df[col].fillna(fill_value, inplace=True)
                logger.info(f"Filled {col} with: {fill_value}")
        
        missing_after = df.isnull().sum().sum()
        logger.info(f"Total missing values after imputation: {missing_after}")
        
        return df
    
    def save_processed_data(self, df: pd.DataFrame, filename: str):
        """
        Save preprocessed data.
        
        Args:
            df: Processed DataFrame
            filename: Output filename
        """
        output_path_str = config.get('data.processed_data_path', 'data/processed')
        
        # Resolve path relative to project root
        if not Path(output_path_str).is_absolute():
            current_file = Path(__file__).resolve()
            project_root = current_file.parent.parent.parent
            output_path = project_root / output_path_str
        else:
            output_path = Path(output_path_str)
        
        output_path.mkdir(parents=True, exist_ok=True)
        
        file_path = output_path / filename
        df.to_csv(file_path, index=False)
        logger.info(f"Saved processed data to {file_path}")

