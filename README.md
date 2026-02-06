# Real-Time Food Delivery Time Prediction System

[![CI/CD](https://img.shields.io/badge/CI%2FCD-GitHub%20Actions-2088FF?logo=github-actions&logoColor=white)](https://github.com)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![MLflow](https://img.shields.io/badge/MLflow-2.9+-0194E2?logo=mlflow&logoColor=white)](https://mlflow.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](https://docker.com)

An end-to-end MLOps project for predicting food delivery times using machine learning. This project demonstrates best practices in ML model development, deployment, monitoring, and CI/CD.

---

## Project Overview

This system predicts delivery times for food orders based on various factors like distance, traffic, weather, and delivery person characteristics. It includes:

- **Multiple ML Models**: Baseline, XGBoost, LightGBM, and Ensemble
- **Production-Ready API**: FastAPI with comprehensive documentation
- **Experiment Tracking**: MLflow for managing model versions and metrics
- **Interactive Dashboard**: Streamlit for predictions and monitoring
- **Containerization**: Docker and docker-compose for easy deployment
- **CI/CD Pipeline**: GitHub Actions for automated testing and deployment

---

## Architecture

```
┌──────────────────────────────────────────────────────────┐
│                    USER INTERFACES                        │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐   │
│  │   Streamlit  │  │   Swagger    │  │  Direct API  │   │
│  │   Dashboard  │  │     Docs     │  │   Requests   │   │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘   │
└─────────┼──────────────────┼──────────────────┼───────────┘
          │                  │                  │
          └──────────────────┼──────────────────┘
                             │
                    ┌────────▼─────────┐
                    │   FASTAPI SERVER │
                    │  (Port 8000)     │
                    └────────┬─────────┘
                             │
            ┌────────────────┼────────────────┐
            │                │                │
    ┌───────▼────────┐ ┌────▼─────┐ ┌───────▼────────┐
    │ Feature Engine │ │  Models  │ │ MLflow Tracking│
    │  Engineering   │ │  (.pkl)  │ │  (Port 5000)   │
    └────────────────┘ └──────────┘ └────────────────┘
```

---

## Quick Start

### Prerequisites

- Python 3.10+
- Docker Desktop (for containerization)
- Git

### Installation

```bash
# Clone repository
git clone <repository-url>
cd "Real-Time Food Delivery Time Prediction System"

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Train models (if not already trained)
python scripts/train.py
```

### Running the System

#### Option 1: Individual Components

```bash
# Terminal 1: Start FastAPI
python scripts/run_api.py
# Access at: http://localhost:8000

# Terminal 2: Start Streamlit Dashboard
python scripts/run_dashboard.py
# Access at: http://localhost:8501

# Terminal 3: Start MLflow UI
python scripts/run_mlflow.py
# Access at: http://localhost:5000
```

#### Option 2: Docker Compose (Recommended)

```bash
# Build and start all services
chmod +x scripts/docker_build.sh scripts/docker_run.sh
./scripts/docker_build.sh
./scripts/docker_run.sh

# Or directly with docker-compose
docker-compose up -d

# View logs
docker-compose logs -f

# Stop services
docker-compose down
```

---

## Features

### 1. FastAPI Application

**Endpoints:**
- `GET /` - API information
- `GET /health` - Health check
- `GET /model/info` - Model metadata
- `POST /predict` - Single prediction
- `POST /predict/batch` - Batch predictions
- `GET /stats` - API statistics

**Example Request:**
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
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
  }'
```

### 2. Streamlit Dashboard

Interactive web interface with:
- **Home Page**: System overview and metrics
- **Prediction Page**: Interactive form for delivery time predictions
- **Analytics Page**: Model performance visualization
- **About Page**: Project documentation

### 3. MLflow Integration

Track experiments, models, and metrics:
```python
from mlops.experiment_tracker import ExperimentTracker

tracker = ExperimentTracker()
tracker.log_training_run(
    model=trained_model,
    model_name="xgboost_v1",
    params={"max_depth": 8, "learning_rate": 0.05},
    metrics={"mae": 2.8, "rmse": 3.9, "r2": 0.82}
)
```

### 4. Docker Containerization

Multi-container setup:
- **API Container**: FastAPI application
- **MLflow Container**: Experiment tracking server
- **Dashboard Container**: Streamlit interface

### 5. CI/CD Pipeline

Automated GitHub Actions workflow:
- Code linting and formatting
- Unit tests and coverage
- Docker image building
- Security scanning
- Automated deployment (configurable)

---

## Model Performance

| Model | MAE (min) | RMSE (min) | R² Score | Accuracy (±5min) |
|-------|-----------|------------|----------|------------------|
| Baseline | 3.5 | 4.8 | 0.75 | 82% |
| XGBoost | 2.8 | 3.9 | 0.82 | 88% |
| LightGBM | 2.9 | 4.0 | 0.81 | 87% |
| Ensemble | 2.6 | 3.7 | 0.84 | 90% |

---

## Technology Stack

### Core ML
- **scikit-learn**: Baseline model
- **XGBoost**: Gradient boosting
- **LightGBM**: Fast gradient boosting
- **pandas**, **numpy**: Data processing

### MLOps
- **FastAPI**: RESTful API
- **MLflow**: Experiment tracking
- **Streamlit**: Dashboard
- **Docker**: Containerization

### DevOps
- **GitHub Actions**: CI/CD
- **pytest**: Testing
- **pylint**, **black**: Code quality
- **Trivy**: Security scanning

---

## Project Structure

```
Real-Time Food Delivery Time Prediction System/
├── .github/workflows/        # CI/CD pipelines
│   └── ci-cd.yml
├── config/                   # Configuration files
│   └── config.yaml
├── data/                     # Data directories
│   ├── raw/
│   ├── processed/
│   └── features/
├── models/                   # Saved models
│   ├── baseline_model.pkl
│   ├── xgboost_model.pkl
│   ├── lightgbm_model.pkl
│   └── ensemble_model.pkl
├── mlops/                    # MLflow utilities
│   ├── mlflow_config.py
│   ├── experiment_tracker.py
│   └── model_registry.py
├── monitoring/               # Monitoring & dashboards
│   └── streamlit_dashboard.py
├── notebooks/                # Jupyter notebooks
│   ├── 01_eda.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_feature_engineering.ipynb
│   └── 04_model_experiments.ipynb
├── scripts/                  # Utility scripts
│   ├── run_api.py
│   ├── run_dashboard.py
│   ├── run_mlflow.py
│   ├── docker_build.sh
│   └── docker_run.sh
├── src/                      # Source code
│   ├── api/                  # FastAPI application
│   │   ├── main.py
│   │   ├── schemas.py
│   │   ├── predict.py
│   │   └── utils.py
│   ├── data/                 # Data processing
│   │   ├── data_loader.py
│   │   └── preprocessor.py
│   ├── features/             # Feature engineering
│   │   └── feature_engineer.py
│   ├── models/               # Model implementations
│   │   ├── baseline.py
│   │   ├── xgboost_model.py
│   │   ├── lightgbm_model.py
│   │   └── ensemble.py
│   └── utils/                # Utilities
│       ├── config.py
│       └── logger.py
├── tests/                    # Test files
│   └── test_api.py
├── Dockerfile                # API container
├── Dockerfile.streamlit      # Dashboard container
├── docker-compose.yml        # Multi-container orchestration
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

---

## Testing

```bash
# Run all tests
pytest tests/

# With coverage
pytest tests/ --cov=src --cov-report=html

# Test specific endpoint
python scripts/test_predictions.py
```

---

## API Documentation

Once the API is running, visit:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

---

## Configuration

Edit `config/config.yaml` to customize:
- Data paths
- Model parameters
- Feature engineering settings
- API configuration

---

## Deployment

### Local Docker

```bash
docker-compose up -d
```

### Cloud Deployment (Azure)

1. Build and push Docker image:
```bash
docker build -t <your-registry>/delivery-api:latest .
docker push <your-registry>/delivery-api:latest
```

2. Deploy to Azure Container Instances or App Service
3. Configure environment variables
4. Set up monitoring and alerts

---

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

