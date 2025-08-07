"""
FastAPI Backend für das RAG System
"""

from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import uvicorn
import os
import tempfile
import shutil
from datetime import datetime
import logging

# Add parent directory to path
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.document_processor import DocumentProcessor
from src.rag_engine import RAGEngine
from src.config import settings
import mlflow

# Configure logging
logging.basicConfig(level=getattr(logging, settings.log_level))
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Advanced RAG System API",
    description="REST API für das Advanced RAG System mit LangChain und LlamaIndex",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables
vector_store = None
rag_engine = None
documents_loaded = False

# Pydantic models
class QueryRequest(BaseModel):
    question: str = Field(..., description="Die zu beantwortende Frage")
    strategy: str = Field(default="hybrid", description="Retrieval-Strategie")
    use_cache: bool = Field(default=True, description="Ob Cache verwendet werden soll")

class QueryResponse(BaseModel):
    question: str
    answer: str
    strategy: str
    processing_time: float
    retrieved_docs_count: int
    sources: List[str]
    metadata: Dict[str, Any]

class DocumentStats(BaseModel):
    total_documents: int
    total_chars: int
    avg_chars_per_doc: float
    file_types: Dict[str, int]
    sources: List[str]

class PerformanceMetrics(BaseModel):
    cache_hit_rate: float
    cache_size: int
    method: str
    supported_strategies: List[str]

class HealthResponse(BaseModel):
    status: str
    timestamp: str
    version: str
    mlflow_connected: bool

# Dependency functions
def get_rag_engine():
    """Dependency für RAG Engine"""
    if not documents_loaded:
        raise HTTPException(status_code=400, detail="Keine Dokumente geladen. Bitte zuerst Dokumente verarbeiten.")
    return rag_engine

def get_document_processor():
    """Dependency für Document Processor"""
    return DocumentProcessor()

# Health check endpoint
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health Check Endpoint"""
    try:
        # Test MLflow connection
        mlflow_connected = False
        try:
            experiments = mlflow.search_experiments()
            mlflow_connected = True
        except:
            pass
        
        return HealthResponse(
            status="healthy",
            timestamp=datetime.now().isoformat(),
            version="1.0.0",
            mlflow_connected=mlflow_connected
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Health check failed: {str(e)}")

# Document processing endpoints
@app.post("/documents/upload")
async def upload_documents(
    files: List[UploadFile] = File(...),
    processor: DocumentProcessor = Depends(get_document_processor)
):
    """Lädt und verarbeitet hochgeladene Dokumente"""
    global vector_store, rag_engine, documents_loaded
    
    try:
        # Create temporary directory
        with tempfile.TemporaryDirectory() as temp_dir:
            # Save uploaded files
            for file in files:
                file_path = os.path.join(temp_dir, file.filename)
                with open(file_path, "wb") as buffer:
                    shutil.copyfileobj(file.file, buffer)
            
            # Process documents
            documents = processor.load_documents(temp_dir)
            
            if not documents:
                raise HTTPException(status_code=400, detail="Keine Dokumente gefunden")
            
            # Split documents
            split_docs = processor.split_documents(documents, method="langchain")
            
            # Create vector store
            vector_store = processor.create_vector_store(split_docs, method="langchain")
            
            # Initialize RAG engine
            rag_engine = RAGEngine(vector_store, method="langchain")
            
            # Update global state
            documents_loaded = True
            
            # Get statistics
            stats = processor.get_document_statistics(documents)
            
            return {
                "message": f"{len(documents)} Dokumente erfolgreich verarbeitet",
                "statistics": stats,
                "documents_loaded": True
            }
            
    except Exception as e:
        logger.error(f"Fehler beim Dokumenten-Upload: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Fehler beim Dokumenten-Upload: {str(e)}")

@app.post("/documents/process-directory")
async def process_directory(
    directory_path: str = Form(...),
    processor: DocumentProcessor = Depends(get_document_processor)
):
    """Verarbeitet Dokumente aus einem Verzeichnis"""
    global vector_store, rag_engine, documents_loaded
    
    try:
        if not os.path.exists(directory_path):
            raise HTTPException(status_code=400, detail=f"Verzeichnis {directory_path} existiert nicht")
        
        # Process documents
        documents = processor.load_documents(directory_path)
        
        if not documents:
            raise HTTPException(status_code=400, detail="Keine Dokumente im Verzeichnis gefunden")
        
        # Split documents
        split_docs = processor.split_documents(documents, method="langchain")
        
        # Create vector store
        vector_store = processor.create_vector_store(split_docs, method="langchain")
        
        # Initialize RAG engine
        rag_engine = RAGEngine(vector_store, method="langchain")
        
        # Update global state
        documents_loaded = True
        
        # Get statistics
        stats = processor.get_document_statistics(documents)
        
        return {
            "message": f"{len(documents)} Dokumente erfolgreich verarbeitet",
            "statistics": stats,
            "documents_loaded": True
        }
        
    except Exception as e:
        logger.error(f"Fehler bei der Verzeichnisverarbeitung: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Fehler bei der Verzeichnisverarbeitung: {str(e)}")

@app.get("/documents/statistics", response_model=DocumentStats)
async def get_document_statistics(
    processor: DocumentProcessor = Depends(get_document_processor)
):
    """Gibt Statistiken über geladene Dokumente zurück"""
    if not documents_loaded:
        raise HTTPException(status_code=400, detail="Keine Dokumente geladen")
    
    try:
        # This would need to be implemented to get stats from existing documents
        # For now, return placeholder
        return DocumentStats(
            total_documents=0,
            total_chars=0,
            avg_chars_per_doc=0.0,
            file_types={},
            sources=[]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Fehler beim Abrufen der Statistiken: {str(e)}")

# Query endpoints
@app.post("/query", response_model=QueryResponse)
async def query_documents(
    request: QueryRequest,
    engine: RAGEngine = Depends(get_rag_engine)
):
    """Führt eine RAG-Abfrage durch"""
    try:
        result = engine.query(
            question=request.question,
            strategy=request.strategy,
            use_cache=request.use_cache
        )
        
        return QueryResponse(
            question=result["question"],
            answer=result["answer"],
            strategy=result["metadata"]["strategy"],
            processing_time=result["metadata"]["processing_time"],
            retrieved_docs_count=result["metadata"]["retrieved_docs_count"],
            sources=result["metadata"]["sources"],
            metadata=result["metadata"]
        )
        
    except Exception as e:
        logger.error(f"Fehler bei der Query: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Fehler bei der Query: {str(e)}")

@app.post("/query/compare-strategies")
async def compare_strategies(
    question: str = Form(...),
    engine: RAGEngine = Depends(get_rag_engine)
):
    """Vergleicht verschiedene Retrieval-Strategien"""
    try:
        results = engine.compare_strategies(question)
        return {"results": results}
        
    except Exception as e:
        logger.error(f"Fehler beim Strategie-Vergleich: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Fehler beim Strategie-Vergleich: {str(e)}")

@app.post("/query/with-feedback")
async def query_with_feedback(
    question: str = Form(...),
    strategy: str = Form(default="hybrid"),
    feedback_score: Optional[int] = Form(None),
    feedback_comment: Optional[str] = Form(None),
    engine: RAGEngine = Depends(get_rag_engine)
):
    """Führt eine Query mit Feedback durch"""
    try:
        def feedback_callback(result):
            return {
                "score": feedback_score,
                "comment": feedback_comment,
                "timestamp": datetime.now().isoformat()
            }
        
        result = engine.query_with_feedback(
            question=question,
            strategy=strategy,
            feedback_callback=feedback_callback if feedback_score is not None else None
        )
        
        return result
        
    except Exception as e:
        logger.error(f"Fehler bei der Feedback-Query: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Fehler bei der Feedback-Query: {str(e)}")

# Performance endpoints
@app.get("/performance/metrics", response_model=PerformanceMetrics)
async def get_performance_metrics(
    engine: RAGEngine = Depends(get_rag_engine)
):
    """Gibt Performance-Metriken zurück"""
    try:
        metrics = engine.get_performance_metrics()
        return PerformanceMetrics(**metrics)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Fehler beim Abrufen der Metriken: {str(e)}")

@app.post("/performance/clear-cache")
async def clear_cache(
    engine: RAGEngine = Depends(get_rag_engine)
):
    """Löscht den Query-Cache"""
    try:
        engine.clear_cache()
        return {"message": "Cache erfolgreich gelöscht"}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Fehler beim Löschen des Caches: {str(e)}")

# MLflow endpoints
@app.get("/mlflow/experiments")
async def get_mlflow_experiments():
    """Gibt MLflow Experimente zurück"""
    try:
        experiments = mlflow.search_experiments()
        return {
            "experiments": [
                {
                    "experiment_id": exp.experiment_id,
                    "name": exp.name,
                    "artifact_location": exp.artifact_location
                }
                for exp in experiments
            ]
        }
        
    except Exception as e:
        logger.error(f"MLflow Fehler: {str(e)}")
        raise HTTPException(status_code=500, detail=f"MLflow Fehler: {str(e)}")

@app.get("/mlflow/runs/{experiment_id}")
async def get_mlflow_runs(experiment_id: str, max_results: int = 10):
    """Gibt MLflow Runs für ein Experiment zurück"""
    try:
        runs = mlflow.search_runs(experiment_id, max_results=max_results)
        
        if runs.empty:
            return {"runs": []}
        
        return {
            "runs": runs.to_dict('records')
        }
        
    except Exception as e:
        logger.error(f"MLflow Runs Fehler: {str(e)}")
        raise HTTPException(status_code=500, detail=f"MLflow Runs Fehler: {str(e)}")

# Configuration endpoints
@app.get("/config")
async def get_configuration():
    """Gibt aktuelle Konfiguration zurück"""
    return {
        "openai_model": settings.openai_model,
        "embedding_model": settings.embedding_model,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "max_tokens": settings.max_tokens,
        "vector_db_path": settings.vector_db_path,
        "mlflow_tracking_uri": settings.mlflow_tracking_uri
    }

@app.put("/config")
async def update_configuration(
    openai_model: Optional[str] = Form(None),
    embedding_model: Optional[str] = Form(None),
    chunk_size: Optional[int] = Form(None),
    chunk_overlap: Optional[int] = Form(None),
    max_tokens: Optional[int] = Form(None)
):
    """Aktualisiert die Konfiguration"""
    try:
        if openai_model:
            settings.openai_model = openai_model
        if embedding_model:
            settings.embedding_model = embedding_model
        if chunk_size:
            settings.chunk_size = chunk_size
        if chunk_overlap:
            settings.chunk_overlap = chunk_overlap
        if max_tokens:
            settings.max_tokens = max_tokens
        
        return {"message": "Konfiguration erfolgreich aktualisiert"}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Fehler beim Aktualisieren der Konfiguration: {str(e)}")

# Error handlers
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Globaler Exception Handler"""
    logger.error(f"Unerwarteter Fehler: {str(exc)}")
    return JSONResponse(
        status_code=500,
        content={"detail": f"Interner Server-Fehler: {str(exc)}"}
    )

# Startup event
@app.on_event("startup")
async def startup_event():
    """Startup Event Handler"""
    logger.info("Advanced RAG System API gestartet")
    
    # Initialize MLflow
    try:
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        mlflow.set_experiment(settings.mlflow_experiment_name)
        logger.info("MLflow erfolgreich initialisiert")
    except Exception as e:
        logger.warning(f"MLflow Initialisierung fehlgeschlagen: {str(e)}")

# Shutdown event
@app.on_event("shutdown")
async def shutdown_event():
    """Shutdown Event Handler"""
    logger.info("Advanced RAG System API beendet")

if __name__ == "__main__":
    uvicorn.run(
        "src.web.fastapi_app:app",
        host=settings.host,
        port=settings.port,
        reload=True,
        log_level=settings.log_level.lower()
    ) 