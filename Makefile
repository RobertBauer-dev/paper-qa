# Advanced RAG System Makefile

.PHONY: help install test run clean docker-build docker-run docker-stop k8s-deploy k8s-delete

# Default target
help:
	@echo "🚀 Advanced RAG System - Available Commands"
	@echo "=========================================="
	@echo "📦 Setup & Installation:"
	@echo "  install          Install dependencies"
	@echo "  install-minimal  Install minimal dependencies (no version constraints)"
	@echo "  install-step-by-step Install dependencies step by step"
	@echo "  setup-env        Setup environment variables"
	@echo ""
	@echo "🧪 Testing:"
	@echo "  test             Run all tests"
	@echo "  test-coverage    Run tests with coverage"
	@echo ""
	@echo "🚀 Running:"
	@echo "  run-example      Run example script"
	@echo "  run-streamlit    Start Streamlit web interface"
	@echo "  run-fastapi      Start FastAPI backend"
	@echo "  run-mlflow       Start MLflow tracking server"
	@echo ""
	@echo "🐳 Docker:"
	@echo "  docker-build     Build Docker image"
	@echo "  docker-run       Run with Docker Compose"
	@echo "  docker-stop      Stop Docker containers"
	@echo "  docker-clean     Clean Docker resources"
	@echo ""
	@echo "☸️  Kubernetes:"
	@echo "  k8s-deploy       Deploy to Kubernetes"
	@echo "  k8s-delete       Delete Kubernetes deployment"
	@echo "  k8s-logs         Show Kubernetes logs"
	@echo ""
	@echo "🧹 Maintenance:"
	@echo "  clean            Clean temporary files"
	@echo "  format           Format code with black"
	@echo "  lint             Lint code with flake8"

# Setup & Installation
install:
	@echo "📦 Installing dependencies..."
	pip install -r requirements.txt
	@echo "✅ Dependencies installed"

install-minimal:
	@echo "📦 Installing minimal dependencies..."
	pip install -r requirements-minimal.txt
	@echo "✅ Minimal dependencies installed"

install-step-by-step:
	@echo "📦 Installing dependencies step by step..."
	@echo "Installing core packages..."
	pip install langchain langchain-community langchain-openai
	pip install llama-index llama-index-llms-openai llama-index-embeddings-openai
	pip install llama-index-vector-stores-chroma llama-index-readers-file
	@echo "Installing vector database..."
	pip install chromadb
	@echo "Installing web frameworks..."
	pip install fastapi uvicorn streamlit
	@echo "Installing data processing..."
	pip install pandas numpy pypdf python-docx python-multipart
	@echo "Installing MLflow..."
	pip install mlflow
	@echo "Installing utilities..."
	pip install python-dotenv pydantic pydantic-settings tqdm requests beautifulsoup4 plotly
	@echo "Installing development tools..."
	pip install pytest black flake8
	@echo "✅ All dependencies installed step by step"

setup-env:
	@echo "🔧 Setting up environment..."
	@if [ ! -f .env ]; then \
		cp env.example .env; \
		echo "✅ Environment file created from template"; \
		echo "⚠️  Please edit .env and add your OpenAI API key"; \
	else \
		echo "✅ Environment file already exists"; \
	fi

# Testing
test:
	@echo "🧪 Running tests..."
	pytest tests/ -v

test-coverage:
	@echo "🧪 Running tests with coverage..."
	pytest tests/ --cov=src --cov-report=html --cov-report=term

# Running
run-example:
	@echo "🚀 Running example script..."
	python example_usage.py

run-streamlit:
	@echo "🌐 Starting Streamlit web interface..."
	streamlit run src/web/streamlit_app.py --server.port 8501

run-fastapi:
	@echo "🔌 Starting FastAPI backend..."
	uvicorn src.web.fastapi_app:app --host 0.0.0.0 --port 8000 --reload

run-mlflow:
	@echo "🔬 Starting MLflow tracking server..."
	mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri sqlite:///mlflow.db

# Docker
docker-build:
	@echo "🐳 Building Docker image..."
	docker build -t advanced-rag-system .

docker-run:
	@echo "🐳 Starting services with Docker Compose..."
	docker-compose up -d

docker-stop:
	@echo "🐳 Stopping Docker containers..."
	docker-compose down

docker-clean:
	@echo "🧹 Cleaning Docker resources..."
	docker-compose down -v --rmi all
	docker system prune -f

# Kubernetes
k8s-deploy:
	@echo "☸️  Deploying to Kubernetes..."
	kubectl apply -f k8s/

k8s-delete:
	@echo "☸️  Deleting Kubernetes deployment..."
	kubectl delete -f k8s/

k8s-logs:
	@echo "📋 Showing Kubernetes logs..."
	kubectl logs -l app=advanced-rag-system --tail=100 -f

# Maintenance
clean:
	@echo "🧹 Cleaning temporary files..."
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	rm -rf .pytest_cache/
	rm -rf htmlcov/
	rm -rf .coverage
	rm -rf temp_uploads/
	@echo "✅ Cleanup completed"

format:
	@echo "🎨 Formatting code..."
	black src/ tests/ example_usage.py

lint:
	@echo "🔍 Linting code..."
	flake8 src/ tests/ example_usage.py

# Development
dev-setup: install setup-env
	@echo "🚀 Development environment ready!"
	@echo "Next steps:"
	@echo "1. Edit .env and add your OpenAI API key"
	@echo "2. Run 'make run-example' to test the system"
	@echo "3. Run 'make run-streamlit' to start the web interface"

# Production
prod-deploy: docker-build docker-run
	@echo "🚀 Production deployment completed!"
	@echo "Services available at:"
	@echo "- Streamlit: http://localhost:8501"
	@echo "- FastAPI: http://localhost:8000"
	@echo "- MLflow: http://localhost:5000"

# Monitoring
status:
	@echo "📊 System Status:"
	@echo "Docker containers:"
	docker-compose ps
	@echo ""
	@echo "Kubernetes pods:"
	kubectl get pods -l app=advanced-rag-system 2>/dev/null || echo "No Kubernetes deployment found"

# Quick start
quick-start: dev-setup run-example
	@echo "🎉 Quick start completed!"
	@echo "The system is ready to use." 