# Sepsis Detection System - Streamlit + Docker Deployment Guide

## 📁 Project Structure

```
sepsis-detection/
├── api/                          # Your existing API project
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── main.py                  # FastAPI/Flask app
│   └── models/
│       ├── xgboost_model.pkl
│       └── lstm_model.h5
│
├── streamlit/                    # Streamlit frontend
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── app.py
│   └── .streamlit/
│       ├── config.toml
│       └── secrets.toml          # (create in production)
│
├── nginx/                        # Optional: Reverse proxy
│   ├── nginx.conf
│   └── ssl/
│       ├── cert.pem
│       └── key.pem
│
├── docker-compose.yml
├── .env
└── .env.example
```

## 🚀 Quick Start (Local Development)

### Prerequisites
- Docker Desktop (or Docker + Docker Compose)
- Python 3.8+ (for local testing)

### Step 1: Prepare Your Project

```bash
# Create main directory
mkdir sepsis-detection
cd sepsis-detection

# Create subdirectories
mkdir -p streamlit/.streamlit nginx/ssl

# Copy your API code into api/ folder
# Your directory should now match the structure above
```

### Step 2: Set Up Environment Variables

```bash
# Copy example env file
cp .env.example .env

# Edit .env with your settings
# At minimum, set API_URL
```

### Step 3: Build and Run with Docker Compose

```bash
# Build images
docker-compose build

# Start services
docker-compose up -d

# Check logs
docker-compose logs -f streamlit
docker-compose logs -f api

# Stop services
docker-compose down
```

### Step 4: Access the Application

- **Streamlit UI**: http://localhost:8501
- **API**: http://localhost:8000
- **API Docs**: http://localhost:8000/docs (if using FastAPI)

## 🐳 Building Individual Docker Images

### Build Streamlit Image Only

```bash
cd streamlit
docker build -t sepsis-streamlit:latest .
docker run -p 8501:8501 \
  -e API_URL=http://host.docker.internal:8000 \
  sepsis-streamlit:latest
```

### Push to Docker Registry (For Production)

```bash
# Login to Docker Hub
docker login

# Tag image
docker tag sepsis-streamlit:latest yourusername/sepsis-streamlit:latest

# Push to registry
docker push yourusername/sepsis-streamlit:latest
```

## ⚙️ Configuration

### Streamlit Secrets (Production)

Create `.streamlit/secrets.toml`:

```toml
[API]
url = "http://api:8000"

[auth]
enabled = false
password = "your_secure_password"

[email]
enabled = false
smtp_server = "smtp.gmail.com"
alert_email = "admin@hospital.com"
```

### Docker Compose Environment Variables

Customize in `.env`:

```
API_URL=http://api:8000
STREAMLIT_SERVER_PORT=8501
STREAMLIT_SERVER_ADDRESS=0.0.0.0
STREAMLIT_LOGGER_LEVEL=info
```

## 📊 Expected API Endpoints

Your API should provide these endpoints:

```python
# Prediction endpoint
POST /predict
{
    "patient_id": "P001",
    "age": 45,
    "gender": "Male",
    "heart_rate": 85,
    "respiratory_rate": 16,
    "temperature": 37.0,
    "systolic_bp": 120,
    "diastolic_bp": 80,
    "wbc": 7.5,
    "lactate": 1.5,
    "creatinine": 0.8,
    "timestamp": "2024-01-15T10:30:00"
}

Response:
{
    "xgboost_prediction": 0.25,
    "lstm_prediction": 0.30,
    "ensemble_prediction": 0.27,
    "confidence": 0.88,
    "risk_level": "LOW"
}

# History endpoint (optional)
GET /history?limit=10

# Health check endpoint
GET /health
```

## 🔐 Security Best Practices

### 1. Environment Variables
- Never commit `.env` file
- Use `.env.example` as template
- Keep secrets in Docker secrets or external vault

### 2. API Communication
- Use HTTPS in production (set up nginx with SSL)
- Implement API authentication (JWT, API keys)
- Validate all inputs

### 3. Docker Security
```bash
# Run container as non-root user (add to Dockerfile)
RUN useradd -m -u 1000 streamlit
USER streamlit

# Set resource limits in docker-compose.yml
deploy:
  resources:
    limits:
      cpus: '0.5'
      memory: 512M
    reservations:
      cpus: '0.25'
      memory: 256M
```

### 4. CORS Configuration
Update `.streamlit/config.toml`:

```toml
[server]
enableCORS = false
enableXsrfProtection = true
```

## 📈 Production Deployment

### Option 1: AWS EC2

```bash
# SSH into instance
ssh -i key.pem ubuntu@your-instance-ip

# Clone repository
git clone your-repo-url
cd sepsis-detection

# Install Docker
sudo apt-get update
sudo apt-get install docker.io docker-compose

# Run application
sudo docker-compose up -d

# View logs
sudo docker-compose logs -f
```

### Option 2: Docker Hub + CI/CD

```yaml
# .github/workflows/deploy.yml (GitHub Actions example)
name: Deploy to Docker Hub

on:
  push:
    branches: [ main ]

jobs:
  deploy:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      
      - name: Build and Push
        run: |
          docker build -t yourusername/sepsis-streamlit:latest streamlit/
          docker login -u ${{ secrets.DOCKER_USERNAME }} -p ${{ secrets.DOCKER_PASSWORD }}
          docker push yourusername/sepsis-streamlit:latest
```

### Option 3: Kubernetes

Create `k8s-deployment.yaml`:

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: sepsis-streamlit
spec:
  replicas: 2
  selector:
    matchLabels:
      app: sepsis-streamlit
  template:
    metadata:
      labels:
        app: sepsis-streamlit
    spec:
      containers:
      - name: streamlit
        image: yourusername/sepsis-streamlit:latest
        ports:
        - containerPort: 8501
        env:
        - name: API_URL
          value: "http://sepsis-api:8000"
        resources:
          requests:
            memory: "256Mi"
            cpu: "250m"
          limits:
            memory: "512Mi"
            cpu: "500m"
```

Deploy:
```bash
kubectl apply -f k8s-deployment.yaml
```

## 🐛 Troubleshooting

### API Connection Error
```bash
# Check if API is running
docker-compose ps
docker-compose logs api

# Verify network connectivity
docker exec sepsis-streamlit curl http://api:8000/health
```

### Streamlit Port Already in Use
```bash
# Change port in docker-compose.yml
ports:
  - "8502:8501"  # External:Internal
```

### Models Not Loading
```bash
# Check volume mount
docker-compose exec api ls -la /app/models

# Verify model files exist
ls -la api/models/
```

### High Memory Usage
```bash
# Limit resources in docker-compose.yml
services:
  streamlit:
    deploy:
      resources:
        limits:
          memory: 1G
```

## 📝 API Integration Notes

If your API returns different field names, update the Streamlit app:

```python
# In app.py, find the result parsing section
xgboost_pred = result.get("your_xgboost_field", 0)
lstm_pred = result.get("your_lstm_field", 0)
ensemble_pred = result.get("your_ensemble_field", 0)
confidence = result.get("your_confidence_field", 0)
```

## 🚨 Monitoring

### View Logs
```bash
# All services
docker-compose logs

# Specific service
docker-compose logs streamlit

# Real-time
docker-compose logs -f
```

### Performance Metrics
```bash
# CPU and memory usage
docker stats

# Container details
docker inspect sepsis-streamlit
```

## 📦 Deployment Checklist

- [ ] API is working and tested
- [ ] Environment variables configured
- [ ] Docker images build successfully
- [ ] docker-compose.yml has correct paths
- [ ] SSL certificates installed (for production)
- [ ] Secrets stored securely (not in git)
- [ ] Resource limits configured
- [ ] Health checks implemented
- [ ] Logs monitored
- [ ] Backups in place for model files

## 🆘 Support

For issues:
1. Check logs: `docker-compose logs`
2. Verify connectivity: `docker exec sepsis-streamlit curl http://api:8000/health`
3. Test API directly: `curl http://localhost:8000/predict`
4. Review Docker documentation: https://docs.docker.com

Happy deploying! 🎉
