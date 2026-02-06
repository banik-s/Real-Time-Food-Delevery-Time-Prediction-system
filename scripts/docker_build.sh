#!/bin/bash
# Script to build Docker images

echo "========================================"
echo "Building Docker Images"
echo "========================================"

# Build API image
echo "\nBuilding API image..."
docker build -t delivery-prediction-api:latest -f Dockerfile .

# Build Dashboard image
echo "\nBuilding Dashboard image..."
docker build -t delivery-dashboard:latest -f Dockerfile.streamlit .

echo "\nDocker images built successfully!"
echo "\nAvailable images:"
docker images | grep delivery

echo "\nNext steps:"
echo "  - Run: ./scripts/docker_run.sh"
echo "  - Or: docker-compose up"
