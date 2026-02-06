"""
Utility functions for the API.
"""
from datetime import datetime
from typing import Dict, Any
import logging


def get_current_timestamp() -> str:
    """Get current timestamp in ISO format."""
    return datetime.now().isoformat()


def format_error_response(error_type: str, message: str, details: Dict[str, Any] = None) -> Dict:
    """
    Format a standardized error response.
    
    Args:
        error_type: Type of error
        message: Error message
        details: Additional error details
        
    Returns:
        Formatted error dictionary
    """
    return {
        'error': error_type,
        'message': message,
        'details': details or {},
        'timestamp': get_current_timestamp()
    }


def validate_coordinates(lat: float, lon: float) -> bool:
    """
    Validate latitude and longitude values.
    
    Args:
        lat: Latitude value
        lon: Longitude value
        
    Returns:
        True if valid, False otherwise
    """
    return -90 <= lat <= 90 and -180 <= lon <= 180


def calculate_distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Calculate Haversine distance between two coordinates.
    
    Args:
        lat1, lon1: Origin coordinates
        lat2, lon2: Destination coordinates
        
    Returns:
        Distance in kilometers
    """
    import math
    
    R = 6371  # Earth radius in km
    
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
    
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    
    a = math.sin(dlat/2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon/2)**2
    c = 2 * math.asin(math.sqrt(a))
    
    return R * c


def setup_api_logger(name: str) -> logging.Logger:
    """
    Set up logger for API components.
    
    Args:
        name: Logger name
        
    Returns:
        Configured logger
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    
    return logger
