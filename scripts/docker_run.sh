#!/bin/bash
# Script to run Docker containers using docker-compose

echo "========================================"
echo "Starting Docker Containers"
echo "========================================"

# Check if Docker is running
if ! docker info > /dev/null 2>&1; then
    echo "Docker is not running. Please start Docker Desktop."
    exit 1
fi

echo "\nStarting containers with docker-compose..."
docker-compose up -d

echo "\nWaiting for services to be ready..."
sleep 5

echo "\nServices started!"
echo "\nContainer status:"
docker-compose ps

echo "\nAccess the services:"
echo "  - API: http://localhost:8000"
echo "  - API Docs: http://localhost:8000/docs"
echo "  - MLflow: http://localhost:5000"
echo "  - Dashboard: http://localhost:8501"

echo "\nUseful commands:"
echo "  - View logs: docker-compose logs -f"
echo "  - Stop services: docker-compose down"
echo "  - Restart: docker-compose restart"
