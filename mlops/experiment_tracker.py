"""
Experiment tracker for MLflow integration with model training.
"""
import mlflow
import mlflow.sklearn
from pathlib import Path
from typing import Dict, Any, Optional
import pandas as pd
import numpy as np
from datetime import datetime

from mlops.mlflow_config import MLflowLogger, log_artifact


class ExperimentTracker:
    """Track ML experiments with MLflow."""
    
    def __init__(self, experiment_name: str = "delivery-time-prediction"):
        """
        Initialize experiment tracker.
        
        Args:
            experiment_name: Name of the MLflow experiment
        """
        self.experiment_name = experiment_name
        mlflow.set_experiment(experiment_name)
    
    def log_training_run(
        self,
        model,
        model_name: str,
        params: Dict[str, Any],
        metrics: Dict[str, float],
        artifacts: Dict[str, str] = None,
        feature_importance: pd.DataFrame = None
    ):
        """
        Log a complete training run to MLflow.
        
        Args:
            model: Trained model object
            model_name: Name of the model
            params: Model hyperparameters
            metrics: Performance metrics
            artifacts: Additional artifacts to log (path -> artifact_name)
            feature_importance: Feature importance DataFrame
        """
        with MLflowLogger(run_name=f"{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}") as logger:
            # Log parameters
            logger.log(params=params)
            
            # Log metrics
            logger.log(metrics=metrics)
            
            # Log model
            mlflow.sklearn.log_model(
                model,
                "model",
                registered_model_name=model_name
            )
            
            # Log feature importance
            if feature_importance is not None:
                importance_path = f"/tmp/{model_name}_feature_importance.csv"
                feature_importance.to_csv(importance_path, index=False)
                log_artifact(importance_path, "feature_importance")
            
            # Log additional artifacts
            if artifacts:
                for local_path, artifact_name in artifacts.items():
                    if Path(local_path).exists():
                        log_artifact(local_path, artifact_name)
            
            # Log model metadata
            mlflow.set_tags({
                "model_type": type(model).__name__,
                "framework": "scikit-learn",
                "training_date": datetime.now().isoformat()
            })
            
            print(f"Logged experiment: {model_name}")
            print(f"   Run ID: {mlflow.active_run().info.run_id}")
    
    def compare_models(self, metric: str = "mae") -> pd.DataFrame:
        """
        Compare all models in the experiment.
        
        Args:
            metric: Metric to compare by
            
        Returns:
            DataFrame with model comparison
        """
        experiment = mlflow.get_experiment_by_name(self.experiment_name)
        runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
        
        if runs.empty:
            print("No runs found in experiment")
            return pd.DataFrame()
        
        # Select relevant columns
        cols_to_show = [
            'run_id',
            'start_time',
            'tags.mlflow.runName',
            f'metrics.{metric}',
            'metrics.rmse',
            'metrics.r2'
        ]
        
        available_cols = [col for col in cols_to_show if col in runs.columns]
        comparison = runs[available_cols].sort_values(f'metrics.{metric}')
        
        return comparison
    
    def get_best_model(self, metric: str = "mae", ascending: bool = True):
        """
        Get the best model based on a metric.
        
        Args:
            metric: Metric to use for selection
            ascending: True if lower is better
            
        Returns:
            Best model run information
        """
        comparison = self.compare_models(metric)
        
        if comparison.empty:
            return None
        
        if ascending:
            best_run = comparison.iloc[0]
        else:
            best_run = comparison.iloc[-1]
        
        return best_run


def log_dataset_info(df: pd.DataFrame, dataset_name: str = "training_data"):
    """
    Log dataset statistics to MLflow.
    
    Args:
        df: Dataset DataFrame
        dataset_name: Name of the dataset
    """
    stats = {
        f"{dataset_name}_rows": len(df),
        f"{dataset_name}_cols": len(df.columns),
        f"{dataset_name}_missing": df.isnull().sum().sum(),
        f"{dataset_name}_duplicates": df.duplicated().sum()
    }
    
    mlflow.log_params(stats)


def create_model_card(
    model_name: str,
    description: str,
    metrics: Dict[str, float],
    output_path: str = None
) -> str:
    """
    Create a model card with metadata.
    
    Args:
        model_name: Name of the model
        description: Model description
        metrics: Performance metrics
        output_path: Where to save the model card
        
    Returns:
        Path to saved model card
    """
    card_content = f"""# {model_name} Model Card

## Model Description
{description}

## Performance Metrics
"""
    
    for metric, value in metrics.items():
        card_content += f"- **{metric.upper()}**: {value:.4f}\n"
    
    card_content += f"""
## Training Information
- **Training Date**: {datetime.now().strftime('%Y-%m-%d')}
- **Framework**: scikit-learn
- **Model Type**: {model_name}

## Usage
```python
import mlflow
model = mlflow.sklearn.load_model("models:/{model_name}/latest")
predictions = model.predict(X_test)
```
"""
    
    if output_path is None:
        output_path = f"/tmp/{model_name}_model_card.md"
    
    with open(output_path, 'w') as f:
        f.write(card_content)
    
    return output_path
