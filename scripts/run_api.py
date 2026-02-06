#!/usr/bin/env python
"""
Script to run the Fast API application.
"""
import uvicorn
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

if __name__ == "__main__":
    print("=" * 80)
    print("Starting Food Delivery Time Prediction API")
    print("=" * 80)
    print("\nAPI will be available at:")
    print("  - Main API: http://localhost:8000")
    print("  - Swagger Docs: http://localhost:8000/docs")
    print("  - ReDoc: http://localhost:8000/redoc")
    print("\nPress CTRL+C to stop the server")
    print("=" * 80)
    print()
    
    uvicorn.run(
        "src.api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
