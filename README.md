# Advanced RAG System with LangChain and LlamaIndex

An advanced Retrieval-Augmented Generation (RAG) system that combines LangChain and LlamaIndex for intelligent document processing and question-answering systems.

## 🚀 Features

- **Multi-Modal Document Processing**: PDF, DOCX, TXT, HTML
- **Hybrid Retrieval**: Combination of Dense and Sparse Retrieval
- **Intelligent Chunking**: Adaptive text splitting based on semantics
- **Vector Database**: ChromaDB for efficient similarity search
- **Web Interface**: Streamlit and FastAPI for user interaction
- **Experiment Tracking**: MLflow integration for A/B testing
- **Docker Deployment**: Containerized deployment
- **Hybrid Cloud Ready**: Support for Private/Public Cloud deployments

## 🏗️ Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Document      │    │   Processing    │    │   Vector        │
│   Ingestion     │───▶│   Pipeline      │───▶│   Database      │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                │
                                ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   RAG Engine    │◀───│   Query         │    │   Web           │
│   (LangChain +  │    │   Processing    │◀───│   Interface     │
│   LlamaIndex)   │    └─────────────────┘    └─────────────────┘
└─────────────────┘
                                │
                                ▼
                       ┌─────────────────┐
                       │   MLflow        │
                       │   Tracking      │
                       └─────────────────┘
```

## 📦 Installation

1. **Activate virtual environment:**
```bash
source venv/bin/activate
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Set environment variables:**
```bash
cp env.example .env
# Add OpenAI API Key to .env
```

## 🎯 Usage

### 1. Document Processing
```python
from src.document_processor import DocumentProcessor

processor = DocumentProcessor()
documents = processor.load_documents("data/")
vector_store = processor.create_vector_store(documents)
```

### 2. RAG Query
```python
from src.rag_engine import RAGEngine

rag = RAGEngine(vector_store)
response = rag.query("What is Machine Learning?")
```

### 3. Start Web Interface
```bash
# Streamlit Interface
streamlit run src/web/streamlit_app.py

# FastAPI Backend
uvicorn src.web.fastapi_app:app --reload
```

## 🔧 Configuration

### Environment Variables (.env)
```env
OPENAI_API_KEY=your_openai_api_key
OPENAI_MODEL=gpt-4
EMBEDDING_MODEL=text-embedding-ada-002
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
```

### MLflow Tracking
```python
import mlflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.start_run()
# Experiment tracking code
mlflow.end_run()
```

## 🐳 Docker Deployment

```bash
# Build Image
docker build -t rag-system .

# Run Container
docker run -p 8501:8501 -p 8000:8000 rag-system
```

## 📊 Experiment Tracking

The system integrates MLflow for:
- A/B testing of different retrieval strategies
- Performance monitoring
- Model versioning
- Hyperparameter optimization

## 🧪 Testing

```bash
pytest tests/
```

## 📈 Performance Optimization

- **Hybrid Retrieval**: Combination of Dense and Sparse Retrieval
- **Query Expansion**: Automatic expansion of user queries
- **Reranking**: Two-stage relevance assessment
- **Caching**: Intelligent caching of embeddings and responses

## 🔒 Security Features

- API Key Management
- Rate Limiting
- Input Validation
- Secure Document Processing

## 📚 Documentation

- [LangChain Documentation](https://python.langchain.com/)
- [LlamaIndex Documentation](https://docs.llamaindex.ai/)
- [MLflow Documentation](https://mlflow.org/docs/latest/index.html)

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Create a Pull Request

## 📄 License

MIT License - see LICENSE file for details. 