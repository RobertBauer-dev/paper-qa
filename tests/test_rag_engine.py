"""
Tests für das RAG Engine Modul
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
import time

from src.rag_engine import RAGEngine
from src.config import settings, rag_config


class TestRAGEngine:
    """Test-Klasse für RAGEngine"""
    
    @pytest.fixture
    def mock_vector_store(self):
        """Fixture für Mock Vector Store"""
        mock_store = Mock()
        mock_store.as_retriever.return_value = Mock()
        return mock_store
    
    @pytest.fixture
    def rag_engine(self, mock_vector_store):
        """Fixture für RAGEngine"""
        with patch('src.rag_engine.ChatOpenAI'), \
             patch('src.rag_engine.OpenAIEmbeddings'):
            engine = RAGEngine(mock_vector_store, method="langchain")
            return engine
    
    def test_initialization(self, rag_engine):
        """Test der Initialisierung"""
        assert rag_engine is not None
        assert rag_engine.method == "langchain"
        assert rag_engine.vector_store is not None
        assert rag_engine.llm is not None
        assert rag_engine.embeddings is not None
        assert isinstance(rag_engine.query_cache, dict)
    
    def test_setup_retrievers_langchain(self, rag_engine):
        """Test der Retriever-Erstellung mit LangChain"""
        # Mock documents
        mock_docs = [Mock(), Mock()]
        
        retrievers = rag_engine.setup_retrievers(mock_docs)
        
        assert "dense" in retrievers
        assert "sparse" in retrievers
        assert "hybrid" in retrievers
        assert "compression" in retrievers
    
    def test_setup_retrievers_llama_index(self, mock_vector_store):
        """Test der Retriever-Erstellung mit LlamaIndex"""
        with patch('src.rag_engine.ChatOpenAI'), \
             patch('src.rag_engine.OpenAIEmbeddings'):
            engine = RAGEngine(mock_vector_store, method="llama_index")
            
            retrievers = engine.setup_retrievers([])
            
            assert "dense" in retrievers
            assert "postprocessor" in retrievers
    
    @patch('src.rag_engine.mlflow')
    def test_query_success(self, mock_mlflow, rag_engine):
        """Test einer erfolgreichen Query"""
        # Mock retrieved documents
        mock_doc = Mock()
        mock_doc.page_content = "Test document content"
        mock_doc.metadata = {"source": "test.txt"}
        
        # Mock retriever
        mock_retriever = Mock()
        mock_retriever.get_relevant_documents.return_value = [mock_doc]
        
        # Mock LLM response
        mock_response = Mock()
        mock_response.content = "Test answer"
        rag_engine.llm.return_value = mock_response
        
        # Mock setup_retrievers
        rag_engine.setup_retrievers = Mock(return_value={"hybrid": mock_retriever})
        
        result = rag_engine.query("Test question", strategy="hybrid")
        
        assert result["question"] == "Test question"
        assert result["answer"] == "Test answer"
        assert result["metadata"]["strategy"] == "hybrid"
        assert result["metadata"]["retrieved_docs_count"] == 1
        assert result["metadata"]["sources"] == ["test.txt"]
        assert "processing_time" in result["metadata"]
    
    @patch('src.rag_engine.mlflow')
    def test_query_with_cache(self, mock_mlflow, rag_engine):
        """Test einer Query mit Cache"""
        # Mock retrieved documents
        mock_doc = Mock()
        mock_doc.page_content = "Test document content"
        mock_doc.metadata = {"source": "test.txt"}
        
        # Mock retriever
        mock_retriever = Mock()
        mock_retriever.get_relevant_documents.return_value = [mock_doc]
        
        # Mock LLM response
        mock_response = Mock()
        mock_response.content = "Test answer"
        rag_engine.llm.return_value = mock_response
        
        # Mock setup_retrievers
        rag_engine.setup_retrievers = Mock(return_value={"hybrid": mock_retriever})
        
        # First query
        result1 = rag_engine.query("Test question", strategy="hybrid")
        
        # Second query (should use cache)
        result2 = rag_engine.query("Test question", strategy="hybrid")
        
        assert result1 == result2
        assert len(rag_engine.query_cache) == 1
    
    @patch('src.rag_engine.mlflow')
    def test_query_invalid_strategy(self, mock_mlflow, rag_engine):
        """Test einer Query mit ungültiger Strategie"""
        rag_engine.setup_retrievers = Mock(return_value={})
        
        with pytest.raises(ValueError, match="Unbekannte Strategie"):
            rag_engine.query("Test question", strategy="invalid")
    
    @patch('src.rag_engine.mlflow')
    def test_query_with_feedback(self, mock_mlflow, rag_engine):
        """Test einer Query mit Feedback"""
        # Mock retrieved documents
        mock_doc = Mock()
        mock_doc.page_content = "Test document content"
        mock_doc.metadata = {"source": "test.txt"}
        
        # Mock retriever
        mock_retriever = Mock()
        mock_retriever.get_relevant_documents.return_value = [mock_doc]
        
        # Mock LLM response
        mock_response = Mock()
        mock_response.content = "Test answer"
        rag_engine.llm.return_value = mock_response
        
        # Mock setup_retrievers
        rag_engine.setup_retrievers = Mock(return_value={"hybrid": mock_retriever})
        
        def feedback_callback(result):
            return {"score": 5, "comment": "Great answer!"}
        
        result = rag_engine.query_with_feedback(
            "Test question", 
            strategy="hybrid", 
            feedback_callback=feedback_callback
        )
        
        assert "feedback" in result
        assert result["feedback"]["score"] == 5
        assert result["feedback"]["comment"] == "Great answer!"
    
    @patch('src.rag_engine.mlflow')
    def test_compare_strategies(self, mock_mlflow, rag_engine):
        """Test des Strategie-Vergleichs"""
        # Mock retrieved documents
        mock_doc = Mock()
        mock_doc.page_content = "Test document content"
        mock_doc.metadata = {"source": "test.txt"}
        
        # Mock retriever
        mock_retriever = Mock()
        mock_retriever.get_relevant_documents.return_value = [mock_doc]
        
        # Mock LLM response
        mock_response = Mock()
        mock_response.content = "Test answer"
        rag_engine.llm.return_value = mock_response
        
        # Mock setup_retrievers
        rag_engine.setup_retrievers = Mock(return_value={
            "dense": mock_retriever,
            "sparse": mock_retriever,
            "hybrid": mock_retriever
        })
        
        results = rag_engine.compare_strategies("Test question")
        
        assert "dense" in results
        assert "sparse" in results
        assert "hybrid" in results
        
        for strategy, result in results.items():
            assert "answer" in result
            assert "processing_time" in result
            assert "retrieved_docs_count" in result
            assert "sources" in result
    
    def test_get_performance_metrics(self, rag_engine):
        """Test der Performance-Metriken"""
        # Add some cache entries
        rag_engine.query_cache["test1"] = {"answer": "test"}
        rag_engine.query_cache["test2"] = {"answer": "test"}
        
        metrics = rag_engine.get_performance_metrics()
        
        assert "cache_hit_rate" in metrics
        assert "cache_size" in metrics
        assert "method" in metrics
        assert "supported_strategies" in metrics
        
        assert metrics["cache_size"] == 2
        assert metrics["method"] == "langchain"
        assert len(metrics["supported_strategies"]) > 0
    
    def test_clear_cache(self, rag_engine):
        """Test des Cache-Löschens"""
        # Add some cache entries
        rag_engine.query_cache["test1"] = {"answer": "test"}
        rag_engine.query_cache["test2"] = {"answer": "test"}
        
        assert len(rag_engine.query_cache) == 2
        
        rag_engine.clear_cache()
        
        assert len(rag_engine.query_cache) == 0
    
    @patch('src.rag_engine.mlflow')
    def test_query_llama_index_method(self, mock_mlflow, mock_vector_store):
        """Test einer Query mit LlamaIndex Methode"""
        with patch('src.rag_engine.ChatOpenAI'), \
             patch('src.rag_engine.OpenAIEmbeddings'):
            engine = RAGEngine(mock_vector_store, method="llama_index")
            
            # Mock LlamaIndex query engine
            mock_query_engine = Mock()
            mock_response = Mock()
            mock_response.source_nodes = [Mock(text="Test content")]
            mock_query_engine.query.return_value = mock_response
            
            # Mock RetrieverQueryEngine
            with patch('src.rag_engine.RetrieverQueryEngine.from_args', return_value=mock_query_engine):
                # Mock LLM response
                mock_llm_response = Mock()
                mock_llm_response.content = "Test answer"
                engine.llm.return_value = mock_llm_response
                
                result = engine.query("Test question", strategy="dense")
                
                assert result["question"] == "Test question"
                assert result["answer"] == "Test answer"
                assert result["metadata"]["method"] == "llama_index"
    
    def test_cached_embedding(self, rag_engine):
        """Test des Embedding-Caches"""
        # Mock embedding
        rag_engine.embeddings.embed_query.return_value = [0.1, 0.2, 0.3]
        
        # First call
        embedding1 = rag_engine._cached_embedding("test text")
        
        # Second call (should use cache)
        embedding2 = rag_engine._cached_embedding("test text")
        
        assert embedding1 == embedding2
        assert rag_engine.embeddings.embed_query.call_count == 1  # Only called once
    
    def test_generate_response(self, rag_engine):
        """Test der Antwortgenerierung"""
        # Mock documents
        mock_doc = Mock()
        mock_doc.page_content = "Test document content"
        documents = [mock_doc]
        
        # Mock LLM response
        mock_response = Mock()
        mock_response.content = "Generated answer"
        rag_engine.llm.return_value = mock_response
        
        response = rag_engine._generate_response("Test question", documents, "hybrid")
        
        assert response == "Generated answer"
        
        # Check that LLM was called with correct messages
        rag_engine.llm.assert_called_once()
        call_args = rag_engine.llm.call_args[0][0]
        assert len(call_args) == 2
        assert isinstance(call_args[0], Mock)  # SystemMessage
        assert isinstance(call_args[1], Mock)  # HumanMessage 