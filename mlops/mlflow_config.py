"""
MLflow configuration and utilities for experiment tracking.
"""
import mlflow
import mlflow.sklearn
from pathlib import Path
from typing import Dict, Any, Optional
import os


# MLflow configuration
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "file:./mlartifacts")
EXPERIMENT_NAME = "delivery-time-prediction"


def setup_mlflow(tracking_uri: str = None, experiment_name: str = None):
    """
    Set up MLflow tracking.
    
    Args:
        tracking_uri: MLflow tracking server URI
        experiment_name: Name of the experiment
    """
    # Set tracking URI
    uri = tracking_uri or MLFLOW_TRACKING_URI
    mlflow.set_tracking_uri(uri)
    
    # Set experiment
    exp_name = experiment_name or EXPERIMENT_NAME
    mlflow.set_experiment(exp_name)
    
    print(f"MLflow configured:")
    print(f"   Tracking URI: {uri}")
    print(f"   Experiment: {exp_name}")


def log_params(params: Dict[str, Any]):
    """
    Log parameters to MLflow.
    
    Args:
        params: Dictionary of parameters
    """
    for key, value in params.items():
        mlflow.log_param(key, value)


def log_metrics(metrics: Dict[str, float], step: Optional[int] = None):
    """
    Log metrics to MLflow.
    
    Args:
        metrics: Dictionary of metrics
        step: Optional step number
    """
    for key, value in metrics.items():
        mlflow.log_metric(key, value, step=step)


def log_model(model, artifact_path:str = "model", **kwargs):
    """
    Log model to MLflow.
    
    Args:
        model: Model to log
        artifact_path: Path within the run's artifact directory
        **kwargs: Additional arguments for mlflow.sklearn.log_model
    """
    mlflow.sklearn.log_model(model, artifact_path, **kwargs)


def log_artifact(local_path: str, artifact_path: str = None):
    """
    Log an artifact to MLflow.
    
    Args:
        local_path: Local file path
        artifact_path: Path within the run's artifact directory
    """
    mlflow.log_artifact(local_path, artifact_path)


def get_mlflow_run_info() -> Dict[str, Any]:
    """
    Get information about the current MLflow run.
    
    Returns:
        Dictionary with run information
    """
    run = mlflow.active_run()
    if run:
        return {
            "run_id": run.info.run_id,
            "experiment_id": run.info.experiment_id,
            "status": run.info.status,
            "start_time": run.info.start_time,
            "artifact_uri": run.info.artifact_uri
        }
    return {}


class MLflowLogger:
    """Context manager for MLflow logging."""
    
    def __init__(self, run_name: str = None, tags: Dict[str, str] = None):
        """
        Initialize MLflow logger.
        
        Args:
            run_name: Name for the MLflow run
            tags: Tags for the run
        """
        self.run_name = run_name
        self.tags = tags or {}
    
    def __enter__(self):
        """Start MLflow run."""
        mlflow.start_run(run_name=self.run_name)
        mlflow.set_tags(self.tags)
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """End MLflow run."""
        if exc_type:
            mlflow.end_run(status="FAILED")
        else:
            mlflow.end_run(status="FINISHED")
    
    def log(self, params: Dict = None, metrics: Dict = None):
        """
        Log parameters and metrics.
        
        Args:
            params: Dictionary of parameters
            metrics: Dictionary of metrics
        """
        if params:
            log_params(params)
        if metrics:
            log_metrics(metrics)


# Initialize MLflow on import
setup_mlflow()
