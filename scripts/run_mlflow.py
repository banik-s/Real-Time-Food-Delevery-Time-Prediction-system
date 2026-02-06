#!/usr/bin/env python
"""
Script to start MLflow UI for experiment tracking.
"""
import subprocess
import sys

def start_mlflow_ui(port: int = 5000):
    """
    Start MLflow UI server.
    
    Args:
        port: Port to run MLflow UI on
    """
    print("=" * 80)
    print("Starting MLflow UI")
    print("=" * 80)
    print(f"MLflow UI will be available at: http://localhost:{port}")
    print("\nPress CTRL+C to stop the server")
    print("=" * 80)
    print()
    
    try:
        subprocess.run([
            "mlflow", "ui",
            "--port", str(port),
            "--backend-store-uri", "file:./mlruns"
        ])
    except KeyboardInterrupt:
        print("\n\nStopping MLflow UI...")
    except Exception as e:
        print(f"Error starting MLflow UI: {e}")
        sys.exit(1)

if __name__ == "__main__":
    start_mlflow_ui()
