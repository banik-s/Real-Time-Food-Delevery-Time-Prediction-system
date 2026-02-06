"""
Prediction logic for the delivery time prediction API.
"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, Any, Tuple
import joblib

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.features.feature_engineer import FeatureEngineer
from src.api.schemas import PredictionInput, PredictionOutput
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


class ModelPredictor:
    """Handles model loading and predictions."""
    
    def __init__(self, model_path: str = None):
        """
        Initialize predictor.
        
        Args:
            model_path: Path to saved model file
        """
        self.model = None
        self.feature_engineer = FeatureEngineer()
        self.model_path = model_path or str(project_root / 'models' / 'baseline_model.pkl')
        self.model_info = {}
        self.load_model()
    
    def load_model(self):
        """Load the trained model from disk."""
        try:
            logger.info(f"Loading model from {self.model_path}")
            self.model = joblib.load(self.model_path)
            
            # Extract model info
            self.model_info = {
                'model_type': type(self.model).__name__,
                'model_path': self.model_path,
                'loaded_at': datetime.now().isoformat()
            }
            
            logger.info(f"Model loaded successfully: {self.model_info['model_type']}")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise RuntimeError(f"Model loading failed: {e}")
    
    def prepare_features(self, input_data: PredictionInput) -> pd.DataFrame:
        """
        Convert API input to feature DataFrame.
        
        Args:
            input_data: Validated input from API
            
        Returns:
            DataFrame with required features
        """
        # Create a raw data dictionary matching the expected format
        raw_data = {
            'Restaurant_latitude': input_data.restaurant_latitude,
            'Restaurant_longitude': input_data.restaurant_longitude,
            'Delivery_location_latitude': input_data.delivery_latitude,
            'Delivery_location_longitude': input_data.delivery_longitude,
            'Delivery_person_Age': input_data.delivery_person_age,
            'Delivery_person_Ratings': input_data.delivery_person_rating,
            'Weatherconditions': input_data.weather,
            'Road_traffic_density': input_data.traffic,
            'Type_of_vehicle': input_data.vehicle_type,
            'Type_of_order': input_data.order_type,
            'Festival': input_data.festival,
            'City': input_data.city,
            'Vehicle_condition': input_data.vehicle_condition,
            'multiple_deliveries': input_data.multiple_deliveries,
            'Order_Date': input_data.order_date,
            'Time_Orderd': input_data.order_time,
            'Time_Order_picked': input_data.pickup_time
        }
        
        # Convert to DataFrame
        df = pd.DataFrame([raw_data])
        
        # Apply feature engineering
        logger.info("Applying feature engineering...")
        engineered_df = self.feature_engineer.create_features(df, is_train=False)
        
        # Get the feature names that the model expects
        feature_names = self.feature_engineer.get_feature_names()
        available_features = [f for f in feature_names if f in engineered_df.columns]
        
        # Handle any NaN values
        features_df = engineered_df[available_features].fillna(0)
        
        logger.info(f"Features prepared: {features_df.shape}")
        return features_df
    
    def predict(self, input_data: PredictionInput) -> PredictionOutput:
        """
        Make a single prediction.
        
        Args:
            input_data: Validated prediction input
            
        Returns:
            Prediction output with estimated delivery time
        """
        try:
            # Prepare features
            features_df = self.prepare_features(input_data)
            
            # Make prediction
            prediction = self.model.predict(features_df)[0]
            
            # Round to 1 decimal place
            predicted_time = round(float(prediction), 1)
            
            # Calculate confidence interval (simplified - assuming ±20% for baseline)
            margin = predicted_time * 0.15
            confidence_interval = {
                'lower': round(max(0, predicted_time - margin), 1),
                'upper': round(predicted_time + margin, 1)
            }
            
            # Extract key features that influenced prediction
            features_used = {
                'distance_km': round(features_df['distance_km'].values[0], 2) if 'distance_km' in features_df.columns else None,
                'prep_time': round(features_df['prep_time'].values[0], 1) if 'prep_time' in features_df.columns else None,
                'hour': int(features_df['hour'].values[0]) if 'hour' in features_df.columns else None,
                'traffic': input_data.traffic,
                'weather': input_data.weather
            }
            
            # Create response
            response = PredictionOutput(
                predicted_time=predicted_time,
                confidence_interval=confidence_interval,
                features_used=features_used,
                model_version=Path(self.model_path).stem,
                prediction_timestamp=datetime.now().isoformat()
            )
            
            logger.info(f"Prediction successful: {predicted_time} minutes")
            return response
            
        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            raise RuntimeError(f"Prediction error: {e}")
    
    def predict_batch(self, inputs: list) -> list:
        """
        Make predictions for multiple inputs.
        
        Args:
            inputs: List of PredictionInput objects
            
        Returns:
            List of PredictionOutput objects
        """
        logger.info(f"Starting batch prediction for {len(inputs)} inputs")
        results = []
        
        for idx, input_data in enumerate(inputs):
            try:
                result = self.predict(input_data)
                results.append(result)
            except Exception as e:
                logger.error(f"Batch prediction failed for input {idx}: {e}")
                # Create error response
                results.append(PredictionOutput(
                    predicted_time=-1.0,
                    confidence_interval=None,
                    features_used=None,
                    model_version="error",
                    prediction_timestamp=datetime.now().isoformat()
                ))
        
        logger.info(f"Batch prediction complete: {len(results)} results")
        return results
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the loaded model.
        
        Returns:
            Dictionary with model metadata
        """
        feature_names = self.feature_engineer.get_feature_names()
        
        info = {
            'model_name': Path(self.model_path).stem,
            'model_type': self.model_info.get('model_type', 'Unknown'),
            'version': '1.0',
            'trained_date': None,  # Could extract from model metadata
            'metrics': None,  # Could load from saved metrics file
            'features_count': len(feature_names),
            'feature_names': feature_names[:10]  # Show first 10 features
        }
        
        return info
    
    def is_healthy(self) -> bool:
        """Check if the model is loaded and ready."""
        return self.model is not None


# Global predictor instance
_predictor: ModelPredictor = None


def get_predictor() -> ModelPredictor:
    """Get or create the global predictor instance."""
    global _predictor
    if _predictor is None:
        _predictor = ModelPredictor()
    return _predictor
