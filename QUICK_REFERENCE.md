# Quick Reference Guide

## Docker Compose Commands

### Basic Operations
```bash
# Build all images
docker-compose build

# Start all services in detached mode
docker-compose up -d

# Start and view logs
docker-compose up

# Stop all services
docker-compose down

# Stop and remove volumes
docker-compose down -v

# Restart services
docker-compose restart

# Restart specific service
docker-compose restart streamlit
```

### Logging & Monitoring
```bash
# View all logs
docker-compose logs

# View specific service logs
docker-compose logs streamlit
docker-compose logs api

# Follow logs in real-time (tail)
docker-compose logs -f streamlit

# View last 100 lines
docker-compose logs --tail=100 streamlit

# Container status
docker-compose ps

# Container resource usage
docker stats

# Inspect container
docker-compose exec streamlit ps aux
```

### Execution & Debugging
```bash
# Execute command in running container
docker-compose exec streamlit ls -la

# Get shell access to container
docker-compose exec streamlit bash
docker-compose exec api bash

# Copy file from container to host
docker cp sepsis-streamlit:/app/app.py ./app.py

# View container environment variables
docker-compose exec streamlit env
```

### Building & Pushing
```bash
# Build specific service
docker-compose build streamlit

# Build with no cache
docker-compose build --no-cache streamlit

# Tag image
docker tag sepsis-streamlit:latest myregistry/sepsis-streamlit:latest

# Push to registry
docker push myregistry/sepsis-streamlit:latest

# Build and tag in one step
docker build -t myregistry/sepsis-streamlit:latest streamlit/
```

## Streamlit Commands (Local Development)

### Running Locally
```bash
# Run streamlit app
streamlit run app.py

# Run on specific port
streamlit run app.py --server.port 8502

# Run on all interfaces
streamlit run app.py --server.address 0.0.0.0

# Custom session state directory
streamlit run app.py --logger.level=debug
```

### Configuration
```bash
# Show config
streamlit config show

# Clear cache
streamlit cache clear

# Set environment variable
export STREAMLIT_SERVER_PORT=8502
```

## Docker Troubleshooting

### Common Issues & Solutions

#### Port Already in Use
```bash
# Find process using port
lsof -i :8501

# Kill process
kill -9 <PID>

# Or change port in docker-compose.yml
ports:
  - "8502:8501"
```

#### Container Won't Start
```bash
# Check logs
docker-compose logs streamlit

# Rebuild without cache
docker-compose build --no-cache streamlit

# Start with verbose output
docker-compose up streamlit
```

#### Memory Issues
```bash
# Check container memory usage
docker stats sepsis-streamlit

# Limit memory in docker-compose.yml
deploy:
  resources:
    limits:
      memory: 1G
```

#### Network Issues
```bash
# Check if services can communicate
docker-compose exec streamlit curl http://api:8000/health

# Inspect network
docker network ls
docker network inspect <network-name>

# Check DNS resolution
docker-compose exec streamlit nslookup api
```

## API Testing

### Using curl
```bash
# Health check
curl http://localhost:8000/health

# Make prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 45,
    "heart_rate": 85,
    "respiratory_rate": 16,
    "temperature": 37.0,
    "systolic_bp": 120,
    "diastolic_bp": 80,
    "wbc": 7.5,
    "lactate": 1.5,
    "creatinine": 0.8
  }'

# Get history
curl http://localhost:8000/history?limit=10
```

### Using Python Requests
```python
import requests
import json

# Health check
response = requests.get("http://localhost:8000/health")
print(response.json())

# Make prediction
data = {
    "age": 45,
    "heart_rate": 85,
    # ... other fields
}
response = requests.post(
    "http://localhost:8000/predict",
    json=data
)
print(response.json())
```

## File Management

### Copying Files
```bash
# Copy from host to container
docker cp ./models/xgboost_model.pkl sepsis-api:/app/models/

# Copy from container to host
docker cp sepsis-api:/app/logs/predictions.csv ./logs/

# Copy entire directory
docker cp ./config/. sepsis-streamlit:/app/config/
```

### Viewing Container Filesystem
```bash
# List files in container
docker-compose exec streamlit ls -la /app

# View file content
docker-compose exec streamlit cat /app/requirements.txt

# Search files
docker-compose exec streamlit find /app -name "*.py"
```

## Cleanup

```bash
# Remove stopped containers
docker-compose rm

# Remove unused volumes
docker volume prune

# Remove unused networks
docker network prune

# Remove all unused images
docker image prune -a

# Clean slate (remove all)
docker-compose down -v
docker system prune -a
```

## Environment & Secrets

### Setting Secrets
```bash
# Create .env file
echo "API_URL=http://api:8000" > .env

# Load in docker-compose.yml
env_file:
  - .env
```

### Using Docker Secrets (Swarm Mode)
```bash
# Create secret
echo "mypassword" | docker secret create db_password -

# Use in docker-compose
secrets:
  db_password:
    external: true
```

### Using BuildKit Secrets
```bash
# Build with secrets
DOCKER_BUILDKIT=1 docker build \
  --secret api_key \
  -t sepsis-streamlit:latest .
```

## Performance Optimization

### Reduce Image Size
```bash
# Use multi-stage build (in Dockerfile)
FROM python:3.11-slim as builder
# ... build dependencies ...

FROM python:3.11-slim
COPY --from=builder /app /app

# Check image size
docker images | grep sepsis

# Optimize layers
docker history sepsis-streamlit:latest
```

### Speed Up Builds
```bash
# Build in parallel
docker-compose build --parallel

# Use BuildKit (faster)
DOCKER_BUILDKIT=1 docker build .

# Cache mount (BuildKit feature)
# FROM python:3.11-slim
# RUN --mount=type=cache,target=/root/.cache/pip pip install -r requirements.txt
```

## Production Checks

Before deploying:
```bash
# Verify all services start
docker-compose up -d
docker-compose ps

# Check health endpoints
curl http://localhost:8000/health
curl http://localhost:8501

# Monitor resources
docker stats

# Check logs for errors
docker-compose logs | grep -i error

# Verify network connectivity
docker-compose exec streamlit curl http://api:8000/health
```

## Useful Aliases

Add to your `.bashrc` or `.zshrc`:
```bash
alias dc='docker-compose'
alias dcup='docker-compose up -d'
alias dcdown='docker-compose down'
alias dclogs='docker-compose logs -f'
alias dcexec='docker-compose exec'
alias dcps='docker-compose ps'
```

Then use:
```bash
dcup                    # Start services
dclogs streamlit        # View logs
dcexec streamlit bash   # Get shell
```
