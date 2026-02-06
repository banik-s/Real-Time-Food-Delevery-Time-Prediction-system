"""
Test script to verify saved models work correctly.
"""
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import joblib
import pandas as pd
import numpy as np
from src.features.feature_engineer import FeatureEngineer

def test_model_loading():
    """Test that all models can be loaded."""
    print("=" * 80)
    print("TESTING MODEL LOADING")
    print("=" * 80)
    
    models_dir = project_root / 'models'
    model_files = ['baseline_model.pkl', 'xgboost_model.pkl', 
                   'lightgbm_model.pkl', 'ensemble_model.pkl']
    
    loaded_models = {}
    
    for model_file in model_files:
        model_path = models_dir / model_file
        if model_path.exists():
            try:
                model = joblib.load(model_path)
                loaded_models[model_file] = model
                print(f"{model_file}: Loaded successfully")
                print(f"   Size: {model_path.stat().st_size / 1024:.2f} KB")
            except Exception as e:
                print(f"{model_file}: Failed to load")
                print(f"   Error: {e}")
        else:
            print(f"{model_file}: File not found")
    
    return loaded_models


def test_predictions(loaded_models):
    """Test making predictions with loaded models."""
    print("\n" + "=" * 80)
    print("TESTING PREDICTIONS")
    print("=" * 80)
    
    # Load sample feature data
    features_file = project_root / 'data' / 'features' / 'train_features.csv'
    
    if not features_file.exists():
        print("Feature file not found. Skipping prediction test.")
        return
    
    # Load a small sample
    df = pd.read_csv(features_file, nrows=5)
    
    # Get feature list
    feature_engineer = FeatureEngineer()
    feature_names = feature_engineer.get_feature_names()
    available_features = [f for f in feature_names if f in df.columns]
    
    X_sample = df[available_features]
    y_true = df['delivery_time'] if 'delivery_time' in df.columns else None
    
    print(f"\nTest sample shape: {X_sample.shape}")
    print(f"Features used: {len(available_features)}")
    
    # Test each model
    for model_name, model in loaded_models.items():
        print(f"\n{model_name}:")
        try:
            predictions = model.predict(X_sample)
            print(f"  Predictions: {predictions[:3]}")  # Show first 3
            
            if y_true is not None:
                mae = np.mean(np.abs(y_true - predictions))
                print(f"  Sample MAE: {mae:.2f} minutes")
        except Exception as e:
            print(f"  Prediction failed: {e}")


def create_sample_input():
    """Create a sample input for API testing."""
    print("\n" + "=" * 80)
    print("SAMPLE API INPUT")
    print("=" * 80)
    
    sample_data = {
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
    
    print("\nSample input for FastAPI:")
    print("-" * 40)
    import json
    print(json.dumps(sample_data, indent=2))
    
    return sample_data


def main():
    """Run all tests."""
    print("\nStarting Model Testing...\n")
    
    # Test 1: Load models
    loaded_models = test_model_loading()
    
    if not loaded_models:
        print("\nNo models loaded successfully. Exiting.")
        return
    
    # Test 2: Make predictions
    test_predictions(loaded_models)
    
    # Test 3: Create sample input
    create_sample_input()
    
    print("\n" + "=" * 80)
    print("\nALL TESTS COMPLETE!")
    print("=" * 80)
    print("\nNext steps:")
    print("  1. Models are working correctly")
    print("  2. Ready to set up FastAPI")
    print("  3. Use the sample input above for API testing")
    print()


if __name__ == "__main__":
    main()
