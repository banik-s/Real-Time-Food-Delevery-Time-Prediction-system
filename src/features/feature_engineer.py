"""
Feature engineering pipeline.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from sklearn.preprocessing import LabelEncoder
from typing import Dict, List
from ..utils.logger import setup_logger
from ..utils.config import config

logger = setup_logger(__name__)


class FeatureEngineer:
    """
    Creates all features for model training.
    """
    
    def __init__(self):
        """Initialize feature engineer."""
        self.label_encoders: Dict[str, LabelEncoder] = {}
        logger.info("FeatureEngineer initialized")
    
    def create_features(self, df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
        """
        Master feature creation pipeline.
        
        Args:
            df: Input DataFrame (preprocessed)
            is_train: Whether this is training data
            
        Returns:
            DataFrame with all engineered features
        """
        logger.info(f"Creating features for {'training' if is_train else 'test'} data")
        logger.info(f"Initial columns: {len(df.columns)}")
        
        df = df.copy()
        
        # 1. Distance features
        df = self._create_distance_features(df)
        
        # 2. Time features
        df = self._create_time_features(df)
        
        # 3. Preparation time features
        df = self._create_prep_time_features(df)
        
        # 4. Categorical encoding
        df = self._encode_categorical_features(df, is_train=is_train)
        
        # 5. Interaction features
        df = self._create_interaction_features(df)
        
        # 6. Cap outliers (distance)
        if config.get('preprocessing.outlier_handling', True):
            df = self._cap_distance_outliers(df)
        
        logger.info(f"Feature engineering complete. Total columns: {len(df.columns)}")
        
        return df
    
    def _create_distance_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create distance-based features using Haversine formula.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with distance features
        """
        logger.info("Creating distance features")
        
        # Haversine distance
        df['distance_km'] = self._haversine_distance(
            df['Restaurant_latitude'],
            df['Restaurant_longitude'],
            df['Delivery_location_latitude'],
            df['Delivery_location_longitude']
        )
        
        # Log distance (handle skewness)
        df['log_distance'] = np.log1p(df['distance_km'])
        
        # Distance bins (will be created after capping outliers)
        # Done in separate method
        
        return df
    
    def _haversine_distance(
        self,
        lat1: pd.Series,
        lon1: pd.Series,
        lat2: pd.Series,
        lon2: pd.Series
    ) -> pd.Series:
        """
        Calculate Haversine distance between two points.
        
        Args:
            lat1, lon1: Origin coordinates
            lat2, lon2: Destination coordinates
            
        Returns:
            Distance in kilometers
        """
        R = 6371  # Earth radius in km
        
        lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
        
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        
        a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
        c = 2 * np.arcsin(np.sqrt(a))
        
        return R * c
    
    def _create_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create time-based features.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with time features
        """
        logger.info("Creating time features")
        
        # Parse datetime
        df['order_datetime'] = pd.to_datetime(
            df['Order_Date'] + ' ' + df['Time_Orderd'],
            format='%d-%m-%Y %H:%M:%S',
            errors='coerce'
        )
        
        # Extract time components
        df['hour'] = df['order_datetime'].dt.hour
        df['day_of_week'] = df['order_datetime'].dt.dayofweek
        df['day_of_month'] = df['order_datetime'].dt.day
        df['month'] = df['order_datetime'].dt.month
        
        # Derived time features
        df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
        df['is_rush_hour'] = df['hour'].isin([12, 13, 19, 20, 21]).astype(int)
        
        # Time of day
        df['time_of_day'] = pd.cut(
            df['hour'],
            bins=[-1, 6, 12, 18, 24],
            labels=['Night', 'Morning', 'Afternoon', 'Evening']
        )
        
        # Lunch vs Dinner rush
        df['is_lunch_rush'] = df['hour'].isin([12, 13]).astype(int)
        df['is_dinner_rush'] = df['hour'].isin([19, 20, 21]).astype(int)
        
        return df
    
    def _create_prep_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create preparation time features.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with prep time features
        """
        logger.info("Creating preparation time features")
        
        # Parse pickup datetime
        df['pickup_datetime'] = pd.to_datetime(
            df['Order_Date'] + ' ' + df['Time_Order_picked'],
            format='%d-%m-%Y %H:%M:%S',
            errors='coerce'
        )
        
        # Calculate prep time in minutes
        df['prep_time'] = (
            df['pickup_datetime'] - df['order_datetime']
        ).dt.total_seconds() / 60
        
        # Handle negative prep times (data quality issue)
        df['prep_time'] = df['prep_time'].clip(lower=0)
        
        # Prep time bins
        df['prep_time_bin'] = pd.cut(
            df['prep_time'],
            bins=[0, 10, 20, 30, 100],
            labels=['Quick', 'Normal', 'Slow', 'Very Slow']
        )
        
        return df
    
    def _encode_categorical_features(
        self,
        df: pd.DataFrame,
        is_train: bool = True
    ) -> pd.DataFrame:
        """
        Encode categorical features using Label Encoding.
        
        Args:
            df: Input DataFrame
            is_train: Whether this is training data
            
        Returns:
            DataFrame with encoded features
        """
        logger.info("Encoding categorical features")
        
        categorical_features = [
            'Weatherconditions',
            'Road_traffic_density',
            'Type_of_order',
            'Type_of_vehicle',
            'Festival',
            'City',
            'time_of_day',
            'prep_time_bin'
        ]
        
        for col in categorical_features:
            if col in df.columns:
                # Convert categorical dtype to string first (for pd.cut results)
                # This prevents "Cannot setitem on a Categorical" error
                if pd.api.types.is_categorical_dtype(df[col]):
                    df[col] = df[col].astype(str)
                
                # Now handle NaN values
                df[col] = df[col].fillna('Unknown').astype(str)
                
                if is_train:
                    # Fit new encoder
                    le = LabelEncoder()
                    df[f'{col}_encoded'] = le.fit_transform(df[col])
                    self.label_encoders[col] = le
                    logger.info(f"Encoded {col}: {len(le.classes_)} unique values")
                else:
                    # Use existing encoder
                    if col in self.label_encoders:
                        le = self.label_encoders[col]
                        # Handle unseen categories
                        df[f'{col}_encoded'] = df[col].apply(
                            lambda x: le.transform([x])[0] if x in le.classes_ else -1
                        )
                    else:
                        logger.warning(f"No encoder found for {col}, skipping")
        
        return df
    
    def _create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create interaction features.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with interaction features
        """
        logger.info("Creating interaction features")
        
        # Weather + Traffic
        if 'Weatherconditions' in df.columns and 'Road_traffic_density' in df.columns:
            df['weather_traffic'] = df['Weatherconditions'] + '_' + df['Road_traffic_density']
        
        # Distance + Traffic (using encoded values)
        if 'distance_km' in df.columns and 'Road_traffic_density_encoded' in df.columns:
            df['distance_traffic_score'] = (
                df['distance_km'] * (df['Road_traffic_density_encoded'] + 1)
            )
        
        # Hour + Traffic
        if 'hour' in df.columns and 'Road_traffic_density' in df.columns:
            df['hour_traffic'] = df['hour'].astype(str) + '_' + df['Road_traffic_density']
        
        # Vehicle appropriateness for distance
        if 'Type_of_vehicle' in df.columns and 'distance_km' in df.columns:
            df['vehicle_distance_mismatch'] = (
                ((df['Type_of_vehicle'] == 'bicycle') & (df['distance_km'] > 10)) |
                ((df['Type_of_vehicle'] == 'electric_scooter') & (df['distance_km'] > 20))
            ).astype(int)
        
        # Prep time + distance (estimated speed)
        if 'prep_time' in df.columns and 'distance_km' in df.columns:
            # Avoid division by zero
            df['estimated_speed'] = df['distance_km'] / (df['prep_time'] + 1)
        
        # Encode new categorical interactions
        interaction_cats = ['weather_traffic', 'hour_traffic']
        for col in interaction_cats:
            if col in df.columns:
                # Convert categorical dtype to string first if needed
                if pd.api.types.is_categorical_dtype(df[col]):
                    df[col] = df[col].astype(str)
                
                df[col] = df[col].fillna('Unknown').astype(str)
                
                if col not in self.label_encoders:
                    le = LabelEncoder()
                    df[f'{col}_encoded'] = le.fit_transform(df[col])
                    self.label_encoders[col] = le
        
        return df
    
    def _cap_distance_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Cap distance outliers at specified percentile.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with capped distances
        """
        if 'distance_km' not in df.columns:
            return df
        
        percentile = config.get('preprocessing.distance_cap_percentile', 99)
        cap_value = df['distance_km'].quantile(percentile / 100)
        
        outliers_count = (df['distance_km'] > cap_value).sum()
        
        if outliers_count > 0:
            logger.info(f"Capping {outliers_count} distance outliers at {percentile}th percentile ({cap_value:.2f} km)")
            df['distance_km'] = df['distance_km'].clip(upper=cap_value)
            
            # Recalculate log_distance
            df['log_distance'] = np.log1p(df['distance_km'])
        
        # Now create distance bins
        df['distance_bin'] = pd.cut(
            df['distance_km'],
            bins=[0, 5, 15, cap_value + 1],
            labels=['Short', 'Medium', 'Long']
        )
        
        # Encode distance bin
        if 'distance_bin' not in self.label_encoders:
            le = LabelEncoder()
            # Convert categorical to string first to avoid TypeError
            distance_bin_str = df['distance_bin'].astype(str).fillna('Unknown')
            df['distance_bin_encoded'] = le.fit_transform(distance_bin_str)
            self.label_encoders['distance_bin'] = le
        
        return df
    
    def get_feature_names(self) -> List[str]:
        """
        Get list of all engineered feature names.
        
        Returns:
            List of feature names
        """
        return [
            # Base features (cleaned)
            'delivery_person_age',
            'delivery_person_rating',
            'vehicle_condition',
            'multiple_deliveries',
            
            # Distance features
            'distance_km',
            'log_distance',
            'distance_bin_encoded',
            
            # Time features
            'hour',
            'day_of_week',
            'day_of_month',
            'month',
            'is_weekend',
            'is_rush_hour',
            'is_lunch_rush',
            'is_dinner_rush',
            'time_of_day_encoded',
            
            # Prep time features
            'prep_time',
            'prep_time_bin_encoded',
            
            # Categorical features (encoded)
            'Weatherconditions_encoded',
            'Road_traffic_density_encoded',
            'Type_of_order_encoded',
            'Type_of_vehicle_encoded',
            'Festival_encoded',
            'City_encoded',
            
            # Interaction features
            'distance_traffic_score',
            'vehicle_distance_mismatch',
            'estimated_speed',
            'weather_traffic_encoded',
            'hour_traffic_encoded',
        ]
