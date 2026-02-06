"""
FastAPI application for Real-Time Food Delivery Time Prediction.
"""
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
import time
from datetime import datetime

from src.api.schemas import (
    PredictionInput,
    PredictionOutput,
    BatchPredictionInput,
    BatchPredictionOutput,
    HealthResponse,
    ModelInfoResponse,
    ErrorResponse
)
from src.api.predict import get_predictor
from src.api.utils import format_error_response, get_current_timestamp, setup_api_logger

logger = setup_api_logger(__name__)


# Lifespan context manager for startup/shutdown events
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handle startup and shutdown events."""
    # Startup
    logger.info("Starting up API...")
    try:
        predictor = get_predictor()
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load model on startup: {e}")
    
    yield
    
    # Shutdown
    logger.info("Shutting down API...")


# Create FastAPI app
app = FastAPI(
    title="Food Delivery Time Prediction API",
    description="Real-time delivery time prediction for food orders using ML",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)


# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify allowed origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Middleware for logging requests
@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log all incoming requests."""
    start_time = time.time()
    
    # Log request
    logger.info(f"Request: {request.method} {request.url.path}")
    
    # Process request
    response = await call_next(request)
    
    # Log response time
    process_time = time.time() - start_time
    logger.info(f"Completed in {process_time:.3f}s - Status: {response.status_code}")
    
    return response


# Exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Handle unexpected exceptions."""
    logger.error(f"Unexpected error: {exc}")
    error_response = format_error_response(
        error_type="InternalServerError",
        message=str(exc),
        details={"path": str(request.url)}
    )
    return JSONResponse(
        status_code=500,
        content=error_response
    )


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Food Delivery Time Prediction API",
        "version": "1.0.0",
        "status": "running",
        "docs": "/docs",
        "health": "/health",
        "endpoints": {
            "prediction": "/predict",
            "batch_prediction": "/predict/batch",
            "model_info": "/model/info"
        }
    }


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """
    Health check endpoint.
    
    Returns the health status of the API and model.
    """
    try:
        predictor = get_predictor()
        model_loaded = predictor.is_healthy()
        status = "healthy" if model_loaded else "degraded"
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        model_loaded = False
        status = "unhealthy"
    
    return HealthResponse(
        status=status,
        model_loaded=model_loaded,
        version="1.0.0",
        timestamp=get_current_timestamp()
    )


@app.get("/model/info", response_model=ModelInfoResponse, tags=["Model"])
async def get_model_info():
    """
    Get information about the loaded model.
    
    Returns model metadata, version, and performance metrics.
    """
    try:
        predictor = get_predictor()
        model_info = predictor.get_model_info()
        return ModelInfoResponse(**model_info)
    except Exception as e:
        logger.error(f"Failed to get model info: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict", response_model=PredictionOutput, tags=["Predictions"])
async def predict_delivery_time(input_data: PredictionInput):
    """
    Predict delivery time for a single order.
    
    Takes order details including location, delivery person info, and context
    (weather, traffic, etc.) and returns the predicted delivery time in minutes.
    
    **Example Request:**
    ```json
    {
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
    ```
    """
    try:
        # Get predictor
        predictor = get_predictor()
        
        # Make prediction
        prediction = predictor.predict(input_data)
        
        logger.info(f"Prediction successful: {prediction.predicted_time} minutes")
        return prediction
        
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {str(e)}"
        )


@app.post("/predict/batch", response_model=BatchPredictionOutput, tags=["Predictions"])
async def predict_batch(batch_input: BatchPredictionInput):
    """
    Predict delivery times for multiple orders in batch.
    
    Takes a list of order details and returns predictions for all of them.
    Maximum batch size: 100 predictions.
    
    **Example Request:**
    ```json
    {
      "predictions": [
        {
          "restaurant_latitude": 12.9716,
          "restaurant_longitude": 77.5946,
          ...
        },
        {
          "restaurant_latitude": 12.8850,
          "restaurant_longitude": 77.5936,
          ...
        }
      ]
    }
    ```
    """
    try:
        start_time = time.time()
        
        # Get predictor
        predictor = get_predictor()
        
        # Make batch predictions
        predictions = predictor.predict_batch(batch_input.predictions)
        
        # Calculate processing time
        processing_time = time.time() - start_time
        
        logger.info(f"Batch prediction complete: {len(predictions)} predictions in {processing_time:.2f}s")
        
        return BatchPredictionOutput(
            predictions=predictions,
            total_predictions=len(predictions),
            processing_time_seconds=round(processing_time, 3)
        )
        
    except Exception as e:
        logger.error(f"Batch prediction failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Batch prediction error: {str(e)}"
        )


@app.get("/stats", tags=["System"])
async def get_api_stats():
    """
    Get API statistics (placeholder for future implementation).
    
    This endpoint can be extended to track:
    - Total predictions made
    - Average response time
    - Error rate
    - Model performance metrics
    """
    return {
        "message": "Statistics endpoint - to be implemented",
        "suggestion": "Integrate with monitoring system like Prometheus",
        "timestamp": get_current_timestamp()
    }


# For local development
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "src.api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
