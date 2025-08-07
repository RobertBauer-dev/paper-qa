"""
Tests für das Document Processor Modul
"""

import pytest
import tempfile
import os
from pathlib import Path
from unittest.mock import Mock, patch

from src.document_processor import DocumentProcessor
from src.config import settings


class TestDocumentProcessor:
    """Test-Klasse für DocumentProcessor"""
    
    @pytest.fixture
    def processor(self):
        """Fixture für DocumentProcessor"""
        return DocumentProcessor()
    
    @pytest.fixture
    def temp_dir(self):
        """Fixture für temporäres Verzeichnis"""
        with tempfile.TemporaryDirectory() as temp_dir:
            yield temp_dir
    
    def test_initialization(self, processor):
        """Test der Initialisierung"""
        assert processor is not None
        assert processor.embeddings is not None
        assert processor.langchain_splitter is not None
        assert processor.llama_splitter is not None
        assert len(processor.supported_extensions) > 0
    
    def test_supported_extensions(self, processor):
        """Test der unterstützten Dateierweiterungen"""
        expected_extensions = {'.pdf', '.docx', '.txt', '.html', '.htm'}
        assert set(processor.supported_extensions.keys()) == expected_extensions
    
    def test_load_documents_empty_directory(self, processor, temp_dir):
        """Test des Ladens aus leerem Verzeichnis"""
        documents = processor.load_documents(temp_dir)
        assert documents == []
    
    def test_load_documents_nonexistent_directory(self, processor):
        """Test des Ladens aus nicht existierendem Verzeichnis"""
        documents = processor.load_documents("/nonexistent/path")
        assert documents == []
    
    @patch('src.document_processor.PyPDFLoader')
    def test_load_pdf(self, mock_pdf_loader, processor, temp_dir):
        """Test des PDF-Ladens"""
        # Mock PDF loader
        mock_doc = Mock()
        mock_doc.page_content = "Test PDF content"
        mock_doc.metadata = {}
        mock_pdf_loader.return_value.load.return_value = [mock_doc]
        
        # Create test PDF file
        pdf_path = Path(temp_dir) / "test.pdf"
        pdf_path.touch()
        
        documents = processor._load_pdf(pdf_path)
        
        assert len(documents) == 1
        assert documents[0].page_content == "Test PDF content"
        assert documents[0].metadata["file_type"] == "pdf"
        assert documents[0].metadata["source"] == str(pdf_path)
    
    @patch('src.document_processor.Docx2txtLoader')
    def test_load_docx(self, mock_docx_loader, processor, temp_dir):
        """Test des DOCX-Ladens"""
        # Mock DOCX loader
        mock_doc = Mock()
        mock_doc.page_content = "Test DOCX content"
        mock_doc.metadata = {}
        mock_docx_loader.return_value.load.return_value = [mock_doc]
        
        # Create test DOCX file
        docx_path = Path(temp_dir) / "test.docx"
        docx_path.touch()
        
        documents = processor._load_docx(docx_path)
        
        assert len(documents) == 1
        assert documents[0].page_content == "Test DOCX content"
        assert documents[0].metadata["file_type"] == "docx"
        assert documents[0].metadata["source"] == str(docx_path)
    
    @patch('src.document_processor.TextLoader')
    def test_load_text(self, mock_text_loader, processor, temp_dir):
        """Test des Text-Ladens"""
        # Mock text loader
        mock_doc = Mock()
        mock_doc.page_content = "Test text content"
        mock_doc.metadata = {}
        mock_text_loader.return_value.load.return_value = [mock_doc]
        
        # Create test text file
        txt_path = Path(temp_dir) / "test.txt"
        txt_path.touch()
        
        documents = processor._load_text(txt_path)
        
        assert len(documents) == 1
        assert documents[0].page_content == "Test text content"
        assert documents[0].metadata["file_type"] == "txt"
        assert documents[0].metadata["source"] == str(txt_path)
    
    def test_calculate_file_hash(self, processor, temp_dir):
        """Test der Hash-Berechnung"""
        # Create test file with content
        test_file = Path(temp_dir) / "test.txt"
        test_file.write_text("Test content")
        
        hash_value = processor._calculate_file_hash(test_file)
        
        assert len(hash_value) == 64  # SHA-256 hash length
        assert isinstance(hash_value, str)
    
    def test_split_documents_langchain(self, processor):
        """Test der Dokumentenaufteilung mit LangChain"""
        # Create test documents
        test_docs = [
            Mock(page_content="This is a test document with some content. " * 50, metadata={}),
            Mock(page_content="Another test document. " * 30, metadata={})
        ]
        
        split_docs = processor.split_documents(test_docs, method="langchain")
        
        assert len(split_docs) > len(test_docs)  # Should create more chunks
        assert all(hasattr(doc, 'page_content') for doc in split_docs)
        assert all(hasattr(doc, 'metadata') for doc in split_docs)
    
    def test_split_documents_llama_index(self, processor):
        """Test der Dokumentenaufteilung mit LlamaIndex"""
        # Create test documents
        test_docs = [
            Mock(page_content="This is a test document with some content. " * 50, metadata={}),
            Mock(page_content="Another test document. " * 30, metadata={})
        ]
        
        split_docs = processor.split_documents(test_docs, method="llama_index")
        
        assert len(split_docs) > len(test_docs)  # Should create more chunks
        assert all(hasattr(doc, 'page_content') for doc in split_docs)
        assert all(hasattr(doc, 'metadata') for doc in split_docs)
    
    def test_split_documents_invalid_method(self, processor):
        """Test der Dokumentenaufteilung mit ungültiger Methode"""
        test_docs = [Mock(page_content="Test", metadata={})]
        
        with pytest.raises(ValueError, match="Unbekannte Methode"):
            processor.split_documents(test_docs, method="invalid")
    
    @patch('src.document_processor.Chroma')
    def test_create_vector_store_langchain(self, mock_chroma, processor):
        """Test der Vector Store Erstellung mit LangChain"""
        # Create test documents
        test_docs = [
            Mock(page_content="Test content 1", metadata={"source": "test1.txt"}),
            Mock(page_content="Test content 2", metadata={"source": "test2.txt"})
        ]
        
        # Mock Chroma
        mock_vector_store = Mock()
        mock_chroma.from_documents.return_value = mock_vector_store
        
        vector_store = processor.create_vector_store(test_docs, method="langchain")
        
        assert vector_store == mock_vector_store
        mock_chroma.from_documents.assert_called_once()
        mock_vector_store.persist.assert_called_once()
    
    def test_create_vector_store_invalid_method(self, processor):
        """Test der Vector Store Erstellung mit ungültiger Methode"""
        test_docs = [Mock(page_content="Test", metadata={})]
        
        with pytest.raises(ValueError, match="Unbekannte Methode"):
            processor.create_vector_store(test_docs, method="invalid")
    
    def test_get_document_statistics(self, processor):
        """Test der Dokumentenstatistiken"""
        # Create test documents
        test_docs = [
            Mock(page_content="Short", metadata={"file_type": "txt", "source": "test1.txt"}),
            Mock(page_content="Longer content here", metadata={"file_type": "pdf", "source": "test2.pdf"}),
            Mock(page_content="Even longer content with more words", metadata={"file_type": "txt", "source": "test3.txt"})
        ]
        
        stats = processor.get_document_statistics(test_docs)
        
        assert stats["total_documents"] == 3
        assert stats["total_chars"] == 52  # Sum of all content lengths
        assert stats["avg_chars_per_doc"] == pytest.approx(17.33, rel=0.01)
        assert stats["file_types"]["txt"] == 2
        assert stats["file_types"]["pdf"] == 1
        assert len(stats["sources"]) == 3
    
    def test_get_document_statistics_empty(self, processor):
        """Test der Dokumentenstatistiken mit leerer Liste"""
        stats = processor.get_document_statistics([])
        
        assert stats["total_documents"] == 0
        assert stats["total_chars"] == 0
        assert stats["avg_chars_per_doc"] == 0
        assert stats["file_types"] == {}
        assert stats["sources"] == [] 