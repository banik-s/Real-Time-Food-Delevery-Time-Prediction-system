"""
Data validation utilities.
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from ..utils.logger import setup_logger

logger = setup_logger(__name__)


class DataValidator:
    """Validate data quality and integrity."""
    
    def __init__(self):
        """Initialize validator."""
        self.validation_report = {}
        logger.info("DataValidator initialized")
    
    def validate(self, df: pd.DataFrame, is_train: bool = True) -> Tuple[bool, Dict]:
        """
        Run all validation checks.
        
        Args:
            df: DataFrame to validate
            is_train: Whether this is training data
            
        Returns:
            Tuple of (is_valid, validation_report)
        """
        logger.info(f"Validating {'training' if is_train else 'test'} data")
        
        self.validation_report = {
            'shape': self._check_shape(df),
            'missing_values': self._check_missing_values(df),
            'data_types': self._check_data_types(df),
            'value_ranges': self._check_value_ranges(df, is_train),
            'duplicates': self._check_duplicates(df)
        }
        
        # Check if all validations passed
        is_valid = all(
            check.get('passed', False) 
            for check in self.validation_report.values()
        )
        
        self._log_report(is_valid)
        return is_valid, self.validation_report
    
    def _check_shape(self, df: pd.DataFrame) -> Dict:
        """Check dataset shape."""
        return {
            'passed': len(df) > 0 and len(df.columns) > 0,
            'rows': len(df),
            'columns': len(df.columns)
        }
    
    def _check_missing_values(self, df: pd.DataFrame) -> Dict:
        """Check for missing values."""
        missing_count = df.isnull().sum().sum()
        missing_pct = (missing_count / (len(df) * len(df.columns))) * 100
        
        return {
            'passed': missing_pct < 50,  # Fail if >50% missing
            'total_missing': int(missing_count),
            'missing_percentage': float(missing_pct)
        }
    
    def _check_data_types(self, df: pd.DataFrame) -> Dict:
        """Check data types are appropriate."""
        type_issues = []
        
        # Check for unexpected types
        for col in df.columns:
            if df[col].dtype == 'object':
                # Skip expected string columns
                if col not in ['ID', 'Delivery_person_ID', 'Order_Date', 
                              'Time_Orderd', 'Time_Order_picked', 'Weatherconditions',
                              'Road_traffic_density', 'Type_of_order', 'Type_of_vehicle',
                              'Festival', 'City', 'Time_taken(min)']:
                    type_issues.append(f"{col}: unexpected object type")
        
        return {
            'passed': len(type_issues) == 0,
            'issues': type_issues
        }
    
    def _check_value_ranges(self, df: pd.DataFrame, is_train: bool) -> Dict:
        """Check value ranges are reasonable."""
        issues = []
        
        # Check latitude/longitude ranges
        if 'Restaurant_latitude' in df.columns:
            if not df['Restaurant_latitude'].between(-90, 90).all():
                issues.append("Restaurant_latitude out of range")
        
        if 'Restaurant_longitude' in df.columns:
            if not df['Restaurant_longitude'].between(-180, 180).all():
                issues.append("Restaurant_longitude out of range")
        
        # Check delivery time (only for training)
        if is_train and 'delivery_time' in df.columns:
            if df['delivery_time'].min() < 5:
                issues.append(f"Delivery time too low: {df['delivery_time'].min()}")
            if df['delivery_time'].max() > 100:
                issues.append(f"Delivery time too high: {df['delivery_time'].max()}")
        
        return {
            'passed': len(issues) == 0,
            'issues': issues
        }
    
    def _check_duplicates(self, df: pd.DataFrame) -> Dict:
        """Check for duplicate rows."""
        duplicate_count = df.duplicated().sum()
        
        return {
            'passed': duplicate_count == 0,
            'duplicate_rows': int(duplicate_count)
        }
    
    def _log_report(self, is_valid: bool):
        """Log validation report."""
        logger.info("=" * 60)
        logger.info("VALIDATION REPORT")
        logger.info("=" * 60)
        logger.info(f"Overall Status: {'PASSED' if is_valid else 'FAILED'}")
        
        for check_name, result in self.validation_report.items():
            status = "PASS" if result['passed'] else "FAIL"
            logger.info(f"\n{status} {check_name.replace('_', ' ').title()}:")
            for key, value in result.items():
                if key != 'passed':
                    logger.info(f"  - {key}: {value}")
        
        logger.info("=" * 60)
