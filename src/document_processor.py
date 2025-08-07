"""
Dokumentenverarbeitungsmodul mit LangChain und LlamaIndex Integration
"""

import os
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path
import hashlib

# LangChain imports
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import (
    PyPDFLoader, 
    Docx2txtLoader, 
    TextLoader,
    UnstructuredHTMLLoader
)
from langchain.schema import Document
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.vectorstores import Chroma

# LlamaIndex imports (updated for 0.13.x core structure)
from llama_index.core.indices.vector_store import VectorStoreIndex
from llama_index.core.storage.storage_context import StorageContext
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core import Document as LlamaDocument
from llama_index.core.service_context import ServiceContext

# Local imports
from src.config import settings, rag_config
import mlflow

# Configure logging
logging.basicConfig(level=getattr(logging, settings.log_level))
logger = logging.getLogger(__name__)


class DocumentProcessor:
    """
    Erweiterte Dokumentenverarbeitung mit LangChain und LlamaIndex
    """
    
    def __init__(self):
        self.embeddings = OpenAIEmbeddings(
            openai_api_key=settings.openai_api_key,
            model=settings.embedding_model
        )
        
        # LangChain text splitter
        self.langchain_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        
        # LlamaIndex text splitter
        self.llama_splitter = SentenceSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap
        )
        
        # Supported file extensions
        self.supported_extensions = {
            '.pdf': self._load_pdf,
            '.docx': self._load_docx,
            '.txt': self._load_text,
            '.html': self._load_html,
            '.htm': self._load_html
        }
    
    def load_documents(self, directory_path: str) -> List[Document]:
        """
        Lädt alle unterstützten Dokumente aus einem Verzeichnis
        
        Args:
            directory_path: Pfad zum Dokumentenverzeichnis
            
        Returns:
            Liste der geladenen Dokumente
        """
        documents = []
        directory = Path(directory_path)
        
        if not directory.exists():
            logger.warning(f"Verzeichnis {directory_path} existiert nicht")
            return documents
        
        # MLflow tracking starten
        with mlflow.start_run(run_name="document_loading"):
            mlflow.log_param("directory_path", directory_path)
            
            for file_path in directory.rglob("*"):
                if file_path.is_file() and file_path.suffix.lower() in self.supported_extensions:
                    try:
                        file_docs = self._load_single_file(file_path)
                        documents.extend(file_docs)
                        
                        mlflow.log_metric("documents_loaded", len(file_docs))
                        logger.info(f"Geladen: {file_path} ({len(file_docs)} Dokumente)")
                        
                    except Exception as e:
                        logger.error(f"Fehler beim Laden von {file_path}: {str(e)}")
                        mlflow.log_param(f"error_{file_path.name}", str(e))
        
        logger.info(f"Insgesamt {len(documents)} Dokumente geladen")
        return documents
    
    def _load_single_file(self, file_path: Path) -> List[Document]:
        """Lädt eine einzelne Datei basierend auf der Dateierweiterung"""
        extension = file_path.suffix.lower()
        
        if extension not in self.supported_extensions:
            raise ValueError(f"Nicht unterstützte Dateierweiterung: {extension}")
        
        loader_func = self.supported_extensions[extension]
        return loader_func(file_path)
    
    def _load_pdf(self, file_path: Path) -> List[Document]:
        """Lädt PDF-Dokumente"""
        loader = PyPDFLoader(str(file_path))
        documents = loader.load()
        
        # Metadaten hinzufügen
        for doc in documents:
            doc.metadata.update({
                "source": str(file_path),
                "file_type": "pdf",
                "file_size": file_path.stat().st_size,
                "hash": self._calculate_file_hash(file_path)
            })
        
        return documents
    
    def _load_docx(self, file_path: Path) -> List[Document]:
        """Lädt DOCX-Dokumente"""
        loader = Docx2txtLoader(str(file_path))
        documents = loader.load()
        
        # Metadaten hinzufügen
        for doc in documents:
            doc.metadata.update({
                "source": str(file_path),
                "file_type": "docx",
                "file_size": file_path.stat().st_size,
                "hash": self._calculate_file_hash(file_path)
            })
        
        return documents
    
    def _load_text(self, file_path: Path) -> List[Document]:
        """Lädt Text-Dokumente"""
        loader = TextLoader(str(file_path), encoding='utf-8')
        documents = loader.load()
        
        # Metadaten hinzufügen
        for doc in documents:
            doc.metadata.update({
                "source": str(file_path),
                "file_type": "txt",
                "file_size": file_path.stat().st_size,
                "hash": self._calculate_file_hash(file_path)
            })
        
        return documents
    
    def _load_html(self, file_path: Path) -> List[Document]:
        """Lädt HTML-Dokumente"""
        loader = UnstructuredHTMLLoader(str(file_path))
        documents = loader.load()
        
        # Metadaten hinzufügen
        for doc in documents:
            doc.metadata.update({
                "source": str(file_path),
                "file_type": "html",
                "file_size": file_path.stat().st_size,
                "hash": self._calculate_file_hash(file_path)
            })
        
        return documents
    
    def _calculate_file_hash(self, file_path: Path) -> str:
        """Berechnet SHA-256 Hash einer Datei"""
        hash_sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_sha256.update(chunk)
        return hash_sha256.hexdigest()
    
    def split_documents(self, documents: List[Document], method: str = "langchain") -> List[Document]:
        """
        Teilt Dokumente in Chunks auf
        
        Args:
            documents: Liste der Dokumente
            method: "langchain" oder "llama_index"
            
        Returns:
            Liste der aufgeteilten Dokumente
        """
        with mlflow.start_run(run_name="document_splitting"):
            mlflow.log_param("method", method)
            mlflow.log_param("chunk_size", settings.chunk_size)
            mlflow.log_param("chunk_overlap", settings.chunk_overlap)
            
            if method == "langchain":
                split_docs = self.langchain_splitter.split_documents(documents)
            elif method == "llama_index":
                # Konvertiere zu LlamaIndex Dokumenten
                llama_docs = [
                    LlamaDocument(text=doc.page_content, metadata=doc.metadata)
                    for doc in documents
                ]
                nodes = self.llama_splitter.get_nodes_from_documents(llama_docs)
                # Konvertiere zurück zu LangChain Dokumenten
                split_docs = [
                    Document(page_content=node.text, metadata=node.metadata)
                    for node in nodes
                ]
            else:
                raise ValueError(f"Unbekannte Methode: {method}")
            
            mlflow.log_metric("chunks_created", len(split_docs))
            logger.info(f"Erstellt {len(split_docs)} Chunks mit Methode: {method}")
            
            return split_docs
    
    def create_vector_store(self, documents: List[Document], method: str = "langchain") -> Any:
        """
        Erstellt einen Vector Store aus den Dokumenten
        
        Args:
            documents: Liste der Dokumente
            method: "langchain" oder "llama_index"
            
        Returns:
            Vector Store Objekt
        """
        with mlflow.start_run(run_name="vector_store_creation"):
            mlflow.log_param("method", method)
            mlflow.log_param("document_count", len(documents))
            
            # Erstelle Verzeichnis für Vector DB
            os.makedirs(settings.vector_db_path, exist_ok=True)
            
            if method == "langchain":
                vector_store = Chroma.from_documents(
                    documents=documents,
                    embedding=self.embeddings,
                    persist_directory=settings.vector_db_path,
                    collection_name=settings.collection_name
                )
                # vector_store.persist()  # No longer needed in Chroma 0.4.x
                
            elif method == "llama_index":
                # Konvertiere zu LlamaIndex Dokumenten
                llama_docs = [
                    LlamaDocument(text=doc.page_content, metadata=doc.metadata)
                    for doc in documents
                ]
                
                # Service Context erstellen
                llm = OpenAI(
                    model=settings.openai_model,
                    api_key=settings.openai_api_key
                )
                embed_model = OpenAIEmbedding(
                    model=settings.embedding_model,
                    api_key=settings.openai_api_key
                )
                
                service_context = ServiceContext.from_defaults(
                    llm=llm,
                    embed_model=embed_model,
                    node_parser=self.llama_splitter
                )
                
                # Storage Context erstellen
                storage_context = StorageContext.from_defaults(
                    vector_store=ChromaVectorStore(
                        chroma_collection=Chroma(
                            persist_directory=settings.vector_db_path,
                            collection_name=settings.collection_name
                        )._collection
                    )
                )
                
                # Index erstellen
                vector_store = VectorStoreIndex.from_documents(
                    llama_docs,
                    service_context=service_context,
                    storage_context=storage_context
                )
                
            else:
                raise ValueError(f"Unbekannte Methode: {method}")
            
            mlflow.log_metric("vector_store_created", 1)
            logger.info(f"Vector Store erstellt mit {len(documents)} Dokumenten")
            
            return vector_store
    
    def get_document_statistics(self, documents: List[Document]) -> Dict[str, Any]:
        """
        Berechnet Statistiken über die Dokumente
        
        Args:
            documents: Liste der Dokumente
            
        Returns:
            Dictionary mit Statistiken
        """
        stats = {
            "total_documents": len(documents),
            "total_chars": sum(len(doc.page_content) for doc in documents),
            "avg_chars_per_doc": sum(len(doc.page_content) for doc in documents) / len(documents) if documents else 0,
            "file_types": {},
            "sources": set()
        }
        
        for doc in documents:
            file_type = doc.metadata.get("file_type", "unknown")
            stats["file_types"][file_type] = stats["file_types"].get(file_type, 0) + 1
            stats["sources"].add(doc.metadata.get("source", "unknown"))
        
        stats["sources"] = list(stats["sources"])
        
        return stats 