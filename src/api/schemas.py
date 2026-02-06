"""
Pydantic schemas for API request/response validation.
"""
from pydantic import BaseModel, Field, validator
from typing import Optional, List
from datetime import datetime


class PredictionInput(BaseModel):
    """Input schema for single delivery time prediction."""
    
    # Location data
    restaurant_latitude: float = Field(..., ge=-90, le=90, description="Restaurant latitude")
    restaurant_longitude: float = Field(..., ge=-180, le=180, description="Restaurant longitude")
    delivery_latitude: float = Field(..., ge=-90, le=90, description="Delivery location latitude")
    delivery_longitude: float = Field(..., ge=-180, le=180, description="Delivery location longitude")
    
    # Delivery person data
    delivery_person_age: int = Field(..., ge=18, le=70, description="Delivery person age")
    delivery_person_rating: float = Field(..., ge=1.0, le=5.0, description="Delivery person rating")
    
    # Order context
    weather: str = Field(..., description="Weather conditions (e.g., Sunny, Rainy, Cloudy)")
    traffic: str = Field(..., description="Traffic density (e.g., Low, Medium, High, Jam)")
    vehicle_type: str = Field(..., description="Type of vehicle (e.g., motorcycle, scooter, bicycle)")
    order_type: str = Field(..., description="Type of order (e.g., Snack, Meal, Drinks, Buffet)")
    festival: str = Field(..., description="Is it a festival? (Yes/No)")
    city: str = Field(..., description="City name")
    
    # Vehicle & delivery info
    vehicle_condition: int = Field(..., ge=0, le=3, description="Vehicle condition (0-3)")
    multiple_deliveries: int = Field(..., ge=0, le=3, description="Number of simultaneous deliveries")
    
    # Time data
    order_date: str = Field(..., description="Order date (DD-MM-YYYY)")
    order_time: str = Field(..., description="Order time (HH:MM:SS)")
    pickup_time: str = Field(..., description="Pickup time (HH:MM:SS)")
    
    class Config:
        schema_extra = {
            "example": {
                "restaurant_latitude": 12.9716,
                "restaurant_longitude": 77.5946,
                "delivery_latitude": 12.9352,
                "delivery_longitude": 77.6245,
                "delivery_person_age": 28,
                "delivery_person_rating": 4.5,
                "weather": "Sunny",
                "traffic": "Medium",
                "vehicle_type": "motorcycle",
                "order_type": "Meal",
                "festival": "No",
                "city": "Bangalore",
                "vehicle_condition": 2,
                "multiple_deliveries": 1,
                "order_date": "04-02-2026",
                "order_time": "19:30:00",
                "pickup_time": "19:45:00"
            }
        }


class PredictionOutput(BaseModel):
    """Output schema for delivery time prediction."""
    
    predicted_time: float = Field(..., description="Predicted delivery time in minutes")
    confidence_interval: Optional[dict] = Field(None, description="95% confidence interval")
    features_used: Optional[dict] = Field(None, description="Key features that influenced prediction")
    model_version: str = Field(..., description="Model version used")
    prediction_timestamp: str = Field(..., description="When the prediction was made")
    
    class Config:
        schema_extra = {
            "example": {
                "predicted_time": 28.5,
                "confidence_interval": {"lower": 25.0, "upper": 32.0},
                "features_used": {
                    "distance_km": 5.2,
                    "traffic": "Medium",
                    "prep_time": 15
                },
                "model_version": "baseline_v1.0",
                "prediction_timestamp": "2026-02-04T19:30:00"
            }
        }


class BatchPredictionInput(BaseModel):
    """Input schema for batch predictions."""
    
    predictions: List[PredictionInput] = Field(..., description="List of prediction requests")
    
    @validator('predictions')
    def check_batch_size(cls, v):
        if len(v) > 100:
            raise ValueError("Batch size cannot exceed 100 predictions")
        return v


class BatchPredictionOutput(BaseModel):
    """Output schema for batch predictions."""
    
    predictions: List[PredictionOutput]
    total_predictions: int
    processing_time_seconds: float


class HealthResponse(BaseModel):
    """Health check response."""
    
    status: str = Field(..., description="API status")
    model_loaded: bool = Field(..., description="Whether model is loaded")
    version: str = Field(..., description="API version")
    timestamp: str = Field(..., description="Current timestamp")


class ModelInfoResponse(BaseModel):
    """Model information response."""
    
    model_name: str
    model_type: str
    version: str
    trained_date: Optional[str] = None
    metrics: Optional[dict] = None
    features_count: int
    feature_names: Optional[List[str]] = None
    
    class Config:
        schema_extra = {
            "example": {
                "model_name": "baseline_model",
                "model_type": "LinearRegression",
                "version": "1.0",
                "trained_date": "2026-02-04",
                "metrics": {
                    "mae": 3.5,
                    "rmse": 4.8,
                    "r2": 0.75
                },
                "features_count": 29,
                "feature_names": ["distance_km", "prep_time", "hour", "traffic_encoded"]
            }
        }


class ErrorResponse(BaseModel):
    """Error response schema."""
    
    error: str = Field(..., description="Error type")
    message: str = Field(..., description="Error message")
    details: Optional[dict] = Field(None, description="Additional error details")
    timestamp: str = Field(..., description="Error timestamp")
