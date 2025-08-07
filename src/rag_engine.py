"""
RAG Engine mit LangChain und LlamaIndex Integration
"""

import logging
import time
from typing import List, Dict, Any, Optional, Tuple
from functools import lru_cache
import json

# LangChain imports
from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage
from langchain.retrievers import (
    BM25Retriever,
    EnsembleRetriever,
    ContextualCompressionRetriever
)
from langchain.retrievers.document_compressors import LLMChainExtractor
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain.vectorstores import Chroma
from langchain.embeddings.openai import OpenAIEmbeddings

# LlamaIndex imports (updated for 0.13.x)
from llama_index.core.indices.vector_store import VectorStoreIndex
from llama_index.core.service_context import ServiceContext
from llama_index.core.storage.storage_context import StorageContext
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.core.response_synthesizers import get_response_synthesizer

# Local imports
from src.config import settings, rag_config
import mlflow

# Configure logging
logging.basicConfig(level=getattr(logging, settings.log_level))
logger = logging.getLogger(__name__)


class RAGEngine:
    """
    Erweiterte RAG Engine mit hybriden Retrieval-Strategien
    """
    
    def __init__(self, vector_store=None, method: str = "langchain"):
        self.method = method
        self.vector_store = vector_store
        
        # LLM Setup
        self.llm = ChatOpenAI(
            model_name=settings.openai_model,
            openai_api_key=settings.openai_api_key,
            temperature=0.1,
            max_tokens=settings.max_tokens
        )
        
        # Embeddings
        self.embeddings = OpenAIEmbeddings(
            openai_api_key=settings.openai_api_key,
            model=settings.embedding_model
        )
        
        # Cache für häufige Queries
        self.query_cache = {}
        
        # MLflow Setup
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        mlflow.set_experiment(settings.mlflow_experiment_name)
    
    def setup_retrievers(self, documents: List[Any]) -> Dict[str, Any]:
        """
        Erstellt verschiedene Retriever für verschiedene Strategien
        
        Args:
            documents: Liste der Dokumente
            
        Returns:
            Dictionary mit verschiedenen Retrievern
        """
        retrievers = {}
        
        if self.method == "langchain":
            # Vector Store Retriever (Dense)
            vector_retriever = self.vector_store.as_retriever(
                search_type="similarity",
                search_kwargs={
                    "k": rag_config.retrieval_strategies["dense"]["top_k"]
                }
            )
            
            # BM25 Retriever (Sparse) - nur erstellen wenn Dokumente vorhanden
            if documents:
                bm25_retriever = BM25Retriever.from_documents(documents)
                bm25_retriever.k = rag_config.retrieval_strategies["sparse"]["top_k"]
            else:
                # Fallback: verwende nur vector_retriever für sparse
                bm25_retriever = vector_retriever
            
            # Hybrid Retriever
            ensemble_retriever = EnsembleRetriever(
                retrievers=[vector_retriever, bm25_retriever],
                weights=[
                    rag_config.retrieval_strategies["hybrid"]["dense_weight"],
                    rag_config.retrieval_strategies["hybrid"]["sparse_weight"]
                ]
            )
            
            # Contextual Compression Retriever
            compressor_prompt = """Given the following question and context, extract only the relevant information from the context that helps answer the question. If the context doesn't contain relevant information, return an empty string.

Question: {question}
Context: {context}

Relevant Information:"""

            compressor_llm = ChatOpenAI(temperature=0, openai_api_key=settings.openai_api_key)
            compressor_prompt = PromptTemplate(
                template=compressor_prompt,
                input_variables=["question", "context"]
            )
            
            compressor = LLMChainExtractor.from_llm(compressor_llm, compressor_prompt)
            compression_retriever = ContextualCompressionRetriever(
                base_retriever=vector_retriever,
                base_compressor=compressor
            )
            
            retrievers = {
                "dense": vector_retriever,
                "sparse": bm25_retriever,
                "hybrid": ensemble_retriever,
                "compression": compression_retriever
            }
            
        elif self.method == "llama_index":
            # LlamaIndex Retriever
            vector_retriever = VectorIndexRetriever(
                index=self.vector_store,
                similarity_top_k=rag_config.retrieval_strategies["dense"]["top_k"]
            )
            
            # Postprocessor für Ähnlichkeitsschwelle
            postprocessor = SimilarityPostprocessor(
                similarity_cutoff=rag_config.retrieval_strategies["dense"]["similarity_threshold"]
            )
            
            retrievers = {
                "dense": vector_retriever,
                "postprocessor": postprocessor
            }
        
        return retrievers
    
    def query(self, question: str, strategy: str = "hybrid", 
              use_cache: bool = True, **kwargs) -> Dict[str, Any]:
        """
        Führt eine RAG-Abfrage durch
        
        Args:
            question: Die zu beantwortende Frage
            strategy: Retrieval-Strategie ("dense", "sparse", "hybrid", "compression")
            use_cache: Ob Cache verwendet werden soll
            **kwargs: Zusätzliche Parameter
            
        Returns:
            Dictionary mit Antwort und Metadaten
        """
        start_time = time.time()
        
        # Cache-Check
        cache_key = f"{question}_{strategy}"
        if use_cache and cache_key in self.query_cache:
            logger.info("Antwort aus Cache geladen")
            return self.query_cache[cache_key]
        
        # MLflow Tracking
        with mlflow.start_run(run_name="rag_query", nested=True):
            mlflow.log_param("question", question)
            mlflow.log_param("strategy", strategy)
            mlflow.log_param("method", self.method)
            
            try:
                # Dokumente abrufen
                retrieved_docs = self._retrieve_documents(question, strategy, **kwargs)
                
                # Antwort generieren
                response = self._generate_response(question, retrieved_docs, strategy)
                
                # Metadaten sammeln
                metadata = {
                    "strategy": strategy,
                    "method": self.method,
                    "retrieved_docs_count": len(retrieved_docs),
                    "processing_time": time.time() - start_time,
                    "sources": [doc.metadata.get("source", "unknown") for doc in retrieved_docs],
                    "file_types": list(set(doc.metadata.get("file_type", "unknown") for doc in retrieved_docs))
                }
                
                result = {
                    "question": question,
                    "answer": response,
                    "retrieved_documents": retrieved_docs,
                    "metadata": metadata
                }
                
                # Cache speichern
                if use_cache and rag_config.cache_config["enable_caching"]:
                    self.query_cache[cache_key] = result
                
                # MLflow Metriken loggen
                mlflow.log_metric("processing_time", metadata["processing_time"])
                mlflow.log_metric("retrieved_docs_count", metadata["retrieved_docs_count"])
                mlflow.log_metric("response_length", len(response))
                
                logger.info(f"Query abgeschlossen in {metadata['processing_time']:.2f}s")
                return result
                
            except Exception as e:
                logger.error(f"Fehler bei Query: {str(e)}")
                mlflow.log_param("error", str(e))
                raise
    
    def _retrieve_documents(self, question: str, strategy: str, **kwargs) -> List[Any]:
        """Dokumente basierend auf der gewählten Strategie abrufen"""
        
        if self.method == "langchain":
            retrievers = self.setup_retrievers([])  # Leere Liste, da Vector Store bereits existiert
            
            if strategy not in retrievers:
                raise ValueError(f"Unbekannte Strategie: {strategy}")
            
            retriever = retrievers[strategy]
            documents = retriever.invoke(question)
            
        elif self.method == "llama_index":
            # LlamaIndex Query Engine
            query_engine = RetrieverQueryEngine.from_args(
                retriever=self.vector_store.as_retriever(),
                response_synthesizer=get_response_synthesizer(
                    response_mode="compact",
                    llm=OpenAI(
                        model=settings.openai_model,
                        api_key=settings.openai_api_key
                    )
                )
            )
            
            response = query_engine.query(question)
            documents = response.source_nodes
            
        return documents
    
    def _generate_response(self, question: str, documents: List[Any], strategy: str) -> str:
        """Generiert eine Antwort basierend auf den abgerufenen Dokumenten"""
        
        # Kontext aus Dokumenten extrahieren
        if self.method == "langchain":
            context = "\n\n".join([doc.page_content for doc in documents])
        else:
            context = "\n\n".join([node.text for node in documents])
        
        # Prompt Template verwenden
        prompt_template = rag_config.prompt_templates["qa"]
        prompt = prompt_template.format(context=context, question=question)
        
        # Antwort generieren
        messages = [
            SystemMessage(content="Du bist ein hilfreicher Assistent, der präzise und informative Antworten gibt."),
            HumanMessage(content=prompt)
        ]
        
        response = self.llm.invoke(messages)
        return response.content
    
    def query_with_feedback(self, question: str, strategy: str = "hybrid", 
                           feedback_callback=None) -> Dict[str, Any]:
        """
        Führt eine Query mit Feedback-Loop durch
        
        Args:
            question: Die zu beantwortende Frage
            strategy: Retrieval-Strategie
            feedback_callback: Callback-Funktion für Feedback
            
        Returns:
            Dictionary mit Antwort und Feedback
        """
        result = self.query(question, strategy)
        
        if feedback_callback:
            feedback = feedback_callback(result)
            result["feedback"] = feedback
            
            # Feedback in MLflow loggen
            with mlflow.start_run(run_name="feedback_logging", nested=True):
                mlflow.log_param("question", question)
                mlflow.log_param("strategy", strategy)
                mlflow.log_param("feedback_score", feedback.get("score", 0))
                mlflow.log_param("feedback_comment", feedback.get("comment", ""))
        
        return result
    
    def compare_strategies(self, question: str) -> Dict[str, Any]:
        """
        Vergleicht verschiedene Retrieval-Strategien
        
        Args:
            question: Die zu beantwortende Frage
            
        Returns:
            Dictionary mit Vergleichsergebnissen
        """
        strategies = ["dense", "sparse", "hybrid"]
        results = {}
        
        with mlflow.start_run(run_name="strategy_comparison"):
            mlflow.log_param("question", question)
            
            for strategy in strategies:
                try:
                    result = self.query(question, strategy, use_cache=False)
                    results[strategy] = {
                        "answer": result["answer"],
                        "processing_time": result["metadata"]["processing_time"],
                        "retrieved_docs_count": result["metadata"]["retrieved_docs_count"],
                        "sources": result["metadata"]["sources"]
                    }
                    
                    mlflow.log_metric(f"{strategy}_processing_time", result["metadata"]["processing_time"])
                    mlflow.log_metric(f"{strategy}_retrieved_docs_count", result["metadata"]["retrieved_docs_count"])
                    
                except Exception as e:
                    logger.error(f"Fehler bei Strategie {strategy}: {str(e)}")
                    results[strategy] = {"error": str(e)}
            
            return results
    
    def get_performance_metrics(self) -> Dict[str, Any]:
        """
        Gibt Performance-Metriken zurück
        
        Returns:
            Dictionary mit Metriken
        """
        metrics = {
            "cache_hit_rate": len(self.query_cache) / max(len(self.query_cache) + 1, 1),
            "cache_size": len(self.query_cache),
            "method": self.method,
            "supported_strategies": ["dense", "sparse", "hybrid", "compression"] if self.method == "langchain" else ["dense"]
        }
        
        return metrics
    
    def clear_cache(self):
        """Löscht den Query-Cache"""
        self.query_cache.clear()
        logger.info("Query-Cache gelöscht")
    
    @lru_cache(maxsize=1000)
    def _cached_embedding(self, text: str) -> List[float]:
        """Cache für Embeddings"""
        return self.embeddings.embed_query(text)