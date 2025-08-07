# Advanced RAG System mit LangChain und LlamaIndex

Ein fortschrittliches Retrieval-Augmented Generation (RAG) System, das LangChain und LlamaIndex für intelligente Dokumentenverarbeitung und Frage-Antwort-Systeme kombiniert.

## 🚀 Features

- **Multi-Modal Dokumentenverarbeitung**: PDF, DOCX, TXT, HTML
- **Hybrid Retrieval**: Kombination aus Dense und Sparse Retrieval
- **Intelligente Chunking**: Adaptive Textaufteilung basierend auf Semantik
- **Vector Database**: ChromaDB für effiziente Ähnlichkeitssuche
- **Web Interface**: Streamlit und FastAPI für Benutzerinteraktion
- **Experiment Tracking**: MLflow Integration für A/B Testing
- **Docker Deployment**: Containerisierte Bereitstellung
- **Hybrid Cloud Ready**: Unterstützung für Private/Public Cloud Deployments

## 🏗️ Architektur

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

1. **Virtuelle Umgebung aktivieren:**
```bash
source venv/bin/activate
```

2. **Dependencies installieren:**
```bash
pip install -r requirements.txt
```

3. **Environment Variables setzen:**
```bash
cp env.example .env
# OpenAI API Key in .env eintragen
```

## 🎯 Verwendung

### 1. Dokumentenverarbeitung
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
response = rag.query("Was ist Machine Learning?")
```

### 3. Web Interface starten
```bash
# Streamlit Interface
streamlit run src/web/streamlit_app.py

# FastAPI Backend
uvicorn src.web.fastapi_app:app --reload
```

## 🔧 Konfiguration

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

Das System integriert MLflow für:
- A/B Testing verschiedener Retrieval-Strategien
- Performance-Monitoring
- Model-Versioning
- Hyperparameter-Optimierung

## 🧪 Testing

```bash
pytest tests/
```

## 📈 Performance Optimierung

- **Hybrid Retrieval**: Kombination aus Dense und Sparse Retrieval
- **Query Expansion**: Automatische Erweiterung von Benutzerfragen
- **Reranking**: Zweistufige Relevanzbewertung
- **Caching**: Intelligentes Caching von Embeddings und Responses

## 🔒 Security Features

- API Key Management
- Rate Limiting
- Input Validation
- Secure Document Processing

## 📚 Dokumentation

- [LangChain Documentation](https://python.langchain.com/)
- [LlamaIndex Documentation](https://docs.llamaindex.ai/)
- [MLflow Documentation](https://mlflow.org/docs/latest/index.html)

## 🤝 Contributing

1. Fork das Repository
2. Erstelle einen Feature Branch
3. Committe deine Änderungen
4. Push zum Branch
5. Erstelle einen Pull Request

## 📄 License

MIT License - siehe LICENSE Datei für Details. 