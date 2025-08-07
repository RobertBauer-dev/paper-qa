"""
Konfigurationsmodul für das RAG System
"""

import os
from typing import Optional
from pydantic_settings import BaseSettings
from pydantic import Field
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class Settings(BaseSettings):
    """Hauptkonfigurationsklasse für das RAG System"""
    
    # OpenAI Configuration
    openai_api_key: str = Field(..., env="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-4", env="OPENAI_MODEL")
    embedding_model: str = Field(default="text-embedding-ada-002", env="EMBEDDING_MODEL")
    
    # Document Processing
    chunk_size: int = Field(default=1000, env="CHUNK_SIZE")
    chunk_overlap: int = Field(default=200, env="CHUNK_OVERLAP")
    max_tokens: int = Field(default=4000, env="MAX_TOKENS")
    
    # Vector Database
    vector_db_path: str = Field(default="./vector_db", env="VECTOR_DB_PATH")
    collection_name: str = Field(default="documents", env="COLLECTION_NAME")
    
    # MLflow Configuration
    mlflow_tracking_uri: str = Field(default="sqlite:///mlflow.db", env="MLFLOW_TRACKING_URI")
    mlflow_experiment_name: str = Field(default="rag_experiments", env="MLFLOW_EXPERIMENT_NAME")
    
    # Web Server
    host: str = Field(default="0.0.0.0", env="HOST")
    port: int = Field(default=8000, env="PORT")
    streamlit_port: int = Field(default=8501, env="STREAMLIT_PORT")
    
    # Security
    rate_limit_per_minute: int = Field(default=60, env="RATE_LIMIT_PER_MINUTE")
    
    # Logging
    log_level: str = Field(default="INFO", env="LOG_LEVEL")
    
    class Config:
        env_file = ".env"
        case_sensitive = False


# Global settings instance
settings = Settings()


class RAGConfig:
    """RAG-spezifische Konfiguration"""
    
    def __init__(self):
        self.retrieval_strategies = {
            "dense": {
                "top_k": 5,
                "similarity_threshold": 0.7
            },
            "sparse": {
                "top_k": 10,
                "bm25_k1": 1.2,
                "bm25_b": 0.75
            },
            "hybrid": {
                "dense_weight": 0.7,
                "sparse_weight": 0.3,
                "top_k": 8
            }
        }
        
        self.prompt_templates = {
            "qa": """Du bist ein hilfreicher Assistent. Beantworte die folgende Frage basierend auf den bereitgestellten Dokumenten:

Dokumente:
{context}

Frage: {question}

Antwort:""",
            
            "summarization": """Fasse den folgenden Text zusammen:

Text:
{text}

Zusammenfassung:""",
            
            "classification": """Klassifiziere den folgenden Text in eine der vorgegebenen Kategorien:

Text: {text}
Kategorien: {categories}

Kategorie:"""
        }
        
        self.cache_config = {
            "enable_caching": True,
            "cache_ttl": 3600,  # 1 hour
            "max_cache_size": 1000
        }


# Global RAG config instance
rag_config = RAGConfig() 