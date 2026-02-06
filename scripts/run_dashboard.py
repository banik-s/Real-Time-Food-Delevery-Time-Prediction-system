#!/usr/bin/env python
"""
Script to run the Streamlit dashboard.
"""
import subprocess
import sys

def start_streamlit():
    """Start Streamlit dashboard."""
    print("=" * 80)
    print("Starting Streamlit Dashboard")
    print("=" * 80)
    print(f"Dashboard will be available at: http://localhost:8501")
    print("\nPress CTRL+C to stop the server")
    print("=" * 80)
    print()
    
    try:
        subprocess.run([
            "streamlit", "run",
            "monitoring/streamlit_dashboard.py",
            "--server.port", "8501",
            "--server.address", "0.0.0.0"
        ])
    except KeyboardInterrupt:
        print("\n\nStopping Streamlit dashboard...")
    except Exception as e:
        print(f"Error starting Streamlit: {e}")
        sys.exit(1)

if __name__ == "__main__":
    start_streamlit()
