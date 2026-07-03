#  Sepsis Detection System - Streamlit + Docker Deployment

A complete production-ready deployment setup for an early sepsis detection system using XGBoost and LSTM models with Streamlit UI and Docker containerization.

##  Features

✅ **Streamlit Web Interface**
- Real-time patient risk assessment
- Interactive prediction interface
- Analytics dashboard with historical data
- Model comparison visualizations
- Responsive design

✅ **Dual Model Architecture**
- XGBoost: Fast, interpretable feature-based prediction
- LSTM: Temporal pattern recognition
- Ensemble approach: Combined predictions with confidence scores
- Risk stratification: HIGH/MEDIUM/LOW classification

✅ **Containerization**
- Docker & Docker Compose for easy deployment
- Multi-service orchestration (API + UI)
- Optional Nginx reverse proxy with SSL
- Health checks and auto-restart policies
- Resource limits and monitoring

✅ **Production Ready**
- Security best practices (HTTPS, CORS, headers)
- Comprehensive logging and monitoring
- CI/CD ready configuration
- Kubernetes deployment templates
- Error handling and graceful degradation

##  Quick Start

### Prerequisites
- Docker Desktop (or Docker + Docker Compose)
- Git
- Your existing sepsis detection API

### 1. Setup Project Structure

```bash
# Clone or create project directory
mkdir sepsis-detection
cd sepsis-detection

# Create subdirectories
mkdir -p streamlit/.streamlit api nginx/ssl

# Your final structure should look like:
# sepsis-detection/
# ├── api/                    # Your API code
# ├── streamlit/              # Streamlit app
# ├── nginx/                  # Reverse proxy (optional)
# ├── docker-compose.yml
# ├── .env
# └── DEPLOYMENT_GUIDE.md
```

### 2. Configure Environment

```bash
# Copy and edit environment file
cp .env.example .env

# Edit .env
# Set API_URL=http://api:8000 (or your API endpoint)
```

### 3. Build and Run

```bash
# Build Docker images
docker-compose build

# Start services
docker-compose up -d

# Check status
docker-compose ps

# View logs
docker-compose logs -f streamlit
```

### 4. Access the Application

- **Streamlit UI**: http://localhost:8501
- **API**: http://localhost:8000
- **API Docs**: http://localhost:8000/docs

##  Project Structure Explained

```
sepsis-detection/
│
├── streamlit/                          # Streamlit frontend
│   ├── app.py                          # Main Streamlit application
│   ├── Dockerfile                      # Container configuration
│   ├── requirements.txt                # Python dependencies
│   └── .streamlit/
│       ├── config.toml                 # Streamlit settings
│       └── secrets.toml                # Secrets (git-ignored)
│
├── api/                                # FastAPI backend (example)
│   ├── main.py                         # API endpoints
│   ├── Dockerfile                      # Container configuration
│   ├── requirements.txt                # Python dependencies
│   └── models/                         # Model files (volume)
│       ├── xgboost_model.pkl
│       └── lstm_model.h5
│
├── nginx/                              # Reverse proxy (optional)
│   ├── nginx.conf                      # Nginx configuration
│   └── ssl/                            # SSL certificates
│       ├── cert.pem
│       └── key.pem
│
├── docker-compose.yml                  # Service orchestration
├── .env                                # Environment variables
├── .env.example                        # Template
├── .gitignore                          # Git ignore file
│
├── DEPLOYMENT_GUIDE.md                 # Detailed deployment guide
├── QUICK_REFERENCE.md                  # Command reference
└── README.md                           # This file
```

##  Docker Compose Services

### streamlit
- **Port**: 8501
- **Purpose**: Web UI for predictions and dashboards
- **Depends on**: API service
- **Environment**: API_URL pointing to API service

### api
- **Port**: 8000
- **Purpose**: Machine learning model serving
- **Models**: XGBoost + LSTM
- **Endpoints**: /predict, /history, /health, /stats

### nginx (optional)
- **Port**: 80, 443
- **Purpose**: Reverse proxy, SSL termination
- **Routes**: Streamlit and API traffic
- **Features**: Security headers, WebSocket support

##  Usage Scenarios

### Development
```bash
# Use docker-compose for local development
docker-compose up

# Access at localhost:8501
```

### Production Deployment
```bash
# Build production images
docker build -t myregistry/sepsis-streamlit:latest streamlit/
docker build -t myregistry/sepsis-api:latest api/

# Push to registry
docker push myregistry/sepsis-streamlit:latest
docker push myregistry/sepsis-api:latest

# Deploy using docker-compose or Kubernetes
```

### Cloud Platforms

**AWS EC2**
- SSH into instance
- Install Docker
- Clone repository
- Run: `docker-compose up -d`

**Google Cloud Run**
- Push images to Google Container Registry
- Deploy Streamlit and API as separate services
- Set up Cloud Load Balancer

**Azure Container Instances**
- Create container registry
- Push images
- Deploy via Azure Container Instances

**Kubernetes**
- Use provided k8s-deployment.yaml
- Install ingress controller
- Deploy secrets and configmaps

## 🔧 Configuration

### API URL Configuration
Edit `.env`:
```env
API_URL=http://api:8000
# or for production
API_URL=https://api.yourdomain.com
```

### Streamlit Settings
Edit `.streamlit/config.toml`:
```toml
[theme]
primaryColor = "#FF4B4B"

[server]
maxUploadSize = 200
enableCORS = false

[client]
showErrorDetails = false
```

### Resource Limits
Edit `docker-compose.yml`:
```yaml
services:
  streamlit:
    deploy:
      resources:
        limits:
          memory: 1G
          cpus: '1'
```

##  API Endpoints

### POST /predict
Make a sepsis risk prediction
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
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
    "creatinine": 0.8
  }'
```

### GET /health
Health check
```bash
curl http://localhost:8000/health
```

### GET /history
Prediction history
```bash
curl http://localhost:8000/history?limit=10
```

### GET /stats
Prediction statistics
```bash
curl http://localhost:8000/stats
```

##  Monitoring

### View Logs
```bash
# All services
docker-compose logs

# Specific service
docker-compose logs streamlit

# Follow in real-time
docker-compose logs -f
```

### Container Stats
```bash
docker stats

# Specific container
docker stats sepsis-streamlit
```

### Health Checks
```bash
# Check service health
docker-compose ps

# API health
curl http://localhost:8000/health

# Streamlit health
curl http://localhost:8501
```

##  Security Checklist

- [ ] Environment variables secured in `.env` (not committed)
- [ ] HTTPS/SSL certificates configured for production
- [ ] API authentication implemented (JWT/API keys)
- [ ] Database passwords stored in secrets
- [ ] CORS properly configured
- [ ] Rate limiting implemented
- [ ] Input validation on all endpoints
- [ ] Logs monitored for errors
- [ ] Resource limits set
- [ ] Regular security updates applied

##  Troubleshooting

### API Connection Failed
```bash
# Check if API is running
docker-compose ps

# View API logs
docker-compose logs api

# Test API connectivity
docker-compose exec streamlit curl http://api:8000/health
```

### Port Already in Use
```bash
# Change port in docker-compose.yml
# ports:
#   - "8502:8501"  # Change 8501 to 8502
```

### Models Not Loading
```bash
# Check models exist
ls -la api/models/

# Verify volume mount
docker-compose exec api ls -la /app/models
```

### Out of Memory
```bash
# Add resource limits in docker-compose.yml
# deploy:
#   resources:
#     limits:
#       memory: 2G
```

See `DEPLOYMENT_GUIDE.md` for comprehensive troubleshooting guide.

##  Documentation

- **DEPLOYMENT_GUIDE.md** - Complete deployment documentation
- **QUICK_REFERENCE.md** - Command reference and troubleshooting
- **api/main.py** - Example API implementation
- **Inline comments** - Code documentation

##  Contributing

To customize the application:

1. **Update Streamlit UI**: Edit `streamlit/app.py`
2. **Modify API**: Update `api/main.py`
3. **Change styling**: Edit `.streamlit/config.toml` or `streamlit/app.py`
4. **Adjust models**: Update feature preparation in `api/main.py`

##  License

This project is provided as-is for sepsis detection research and clinical support.

##  Support

For issues or questions:

1. Check `QUICK_REFERENCE.md` for common commands
2. Review `DEPLOYMENT_GUIDE.md` for detailed guides
3. Check Docker logs: `docker-compose logs`
4. Verify API connectivity: `curl http://localhost:8000/health`
5. Inspect container filesystem: `docker-compose exec streamlit bash`

##  Next Steps

1. ✅ Copy files to your project
2. ✅ Configure `.env` file
3. ✅ Update API endpoints if needed
4. ✅ Build Docker images
5. ✅ Test locally with `docker-compose up`
6. ✅ Deploy to your chosen platform
7. ✅ Monitor and maintain

---

**Version**: 1.0.0
**Last Updated**: January 2024
**Status**: Production Ready ✓
