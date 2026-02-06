# Quick Start Guide

Get the Food Delivery Time Prediction System running in 5 minutes!

---

## Prerequisites

Make sure you have:
- Python 3.10+ installed
- pip package manager
- Docker Desktop (optional, for containerization)

---

## Option 1: Local Setup (Fastest)

### Step 1: Install Dependencies

```bash
cd "/Users/swarnendubanik/Desktop/Real-Time Food Delivery Time Prediction System "
pip install -r requirements.txt
```

### Step 2: Start the API

```bash
python scripts/run_api.py
```

API will be running at: **http://localhost:8000**
Swagger Docs at: **http://localhost:8000/docs**

### Step 3: Start the Dashboard (New Terminal)

```bash
python scripts/run_dashboard.py
```

Dashboard will be running at: **http://localhost:8501**

### Step 4: (Optional) Start MLflow (New Terminal)

```bash
python scripts/run_mlflow.py
```

MLflow UI at: **http://localhost:5000**

---

## Option 2: Docker Setup (Production-Like)

### Step 1: Build Docker Images

```bash
chmod +x scripts/docker_build.sh scripts/docker_run.sh
./scripts/docker_build.sh
```

### Step 2: Run All Services

```bash
./scripts/docker_run.sh
```

Or use docker-compose directly:
```bash
docker-compose up -d
```

### Step 3: Check Status

```bash
docker-compose ps
```

All services will be available at the same ports!

---

## Test the System

### Test 1: Check API Health

```bash
curl http://localhost:8000/health
```

Expected: `{"status":"healthy","model_loaded":true}`

### Test 2: Make a Prediction (API)

```bash
curl -X POST http://localhost:8000/predict \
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

### Test 3: Use Dashboard

1. Open **http://localhost:8501** in your browser
2. Click on **Prediction** in the sidebar
3. Fill in the form with delivery details
4. Click **Predict Delivery Time**
5. View the predicted time and confidence interval!

---

## Access Points

| Service | URL | What It Does |
|---------|-----|--------------|
| **API** | http://localhost:8000 | REST API for predictions |
| **Swagger** | http://localhost:8000/docs | Interactive API documentation |
| **Dashboard** | http://localhost:8501 | Beautiful web interface |
| **MLflow** | http://localhost:5000 | Experiment tracking |

---

## Stop Services

### Local Setup:
Press `Ctrl+C` in each terminal

### Docker Setup:
```bash
docker-compose down
```

---

## Common Commands

```bash
# View API logs (local)
# The logs are in the terminal where you ran run_api.py

# View Docker logs
docker-compose logs -f

# Restart a specific service
docker-compose restart api

# Rebuild Docker images
docker-compose build

# Check Docker container status
docker-compose ps
```

---

## Next Steps

1. **Explore the Dashboard**: Try different inputs and see predictions
2. **Read the Swagger Docs**: Understand all API endpoints
3. **Check MLflow**: View experiment tracking (once you log experiments)
4. **Train Models**: Run `python scripts/train.py` with MLflow logging
5. **Customize**: Edit settings in `config/config.yaml`

---

## Documentation

- **Complete Walkthrough**: Check the `walkthrough.md` artifact
- **README**: Full project documentation in `README.md`
- **API Docs**: http://localhost:8000/docs (when running)

---

## Troubleshooting

**Issue: "ModuleNotFoundError"**
```bash
pip install -r requirements.txt
```

**Issue: "Port already in use"**
```bash
# Find and kill process using the port
lsof -ti:8000 | xargs kill -9  # For API
lsof -ti:8501 | xargs kill -9  # For Dashboard
```

**Issue: "Model not found"**
```bash
# Check if models exist
ls -lh models/
# If empty, train models
python scripts/train.py
```

---

## You're All Set!

Your MLOps pipeline is now running!

**Happy Predicting!**
