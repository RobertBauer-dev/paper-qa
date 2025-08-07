#!/usr/bin/env python3
"""
Beispiel-Skript für das Advanced RAG System

Dieses Skript demonstriert die Verwendung des RAG Systems mit LangChain und LlamaIndex.
"""

import os
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.document_processor import DocumentProcessor
from src.rag_engine import RAGEngine
from src.config import settings
import mlflow


def create_sample_documents():
    """Erstellt Beispiel-Dokumente für Tests"""
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    
    # Sample documents
    documents = {
        "machine_learning.txt": """
        Machine Learning ist ein Teilgebiet der künstlichen Intelligenz.
        Es beschäftigt sich mit der Entwicklung von Algorithmen und statistischen Modellen,
        die es Computern ermöglichen, aus Daten zu lernen und Vorhersagen zu treffen.
        
        Die wichtigsten Arten von Machine Learning sind:
        1. Supervised Learning (überwachtes Lernen)
        2. Unsupervised Learning (unüberwachtes Lernen)
        3. Reinforcement Learning (bestärkendes Lernen)
        
        Beliebte Machine Learning Frameworks sind:
        - TensorFlow
        - PyTorch
        - Scikit-learn
        - Keras
        """,
        
        "deep_learning.txt": """
        Deep Learning ist eine spezielle Form des Machine Learning,
        die auf künstlichen neuronalen Netzen basiert.
        
        Deep Learning hat in den letzten Jahren große Fortschritte gemacht,
        besonders in Bereichen wie:
        - Computer Vision
        - Natural Language Processing
        - Speech Recognition
        - Autonomous Driving
        
        Die wichtigsten Deep Learning Architekturen sind:
        - Convolutional Neural Networks (CNNs)
        - Recurrent Neural Networks (RNNs)
        - Transformer Networks
        - Generative Adversarial Networks (GANs)
        """,
        
        "rag_system.txt": """
        RAG (Retrieval-Augmented Generation) ist eine Technik,
        die Large Language Models mit externen Wissensquellen kombiniert.
        
        Die Hauptkomponenten eines RAG Systems sind:
        1. Document Processor - Verarbeitet und indexiert Dokumente
        2. Vector Database - Speichert Embeddings für schnelle Suche
        3. Retriever - Findet relevante Dokumente für eine Frage
        4. Generator - Erstellt Antworten basierend auf gefundenen Dokumenten
        
        Vorteile von RAG:
        - Aktuelle Informationen
        - Quellenangaben
        - Reduzierte Halluzinationen
        - Bessere Kontrolle über Antworten
        """
    }
    
    # Write documents
    for filename, content in documents.items():
        file_path = data_dir / filename
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content.strip())
    
    print(f"✅ {len(documents)} Beispiel-Dokumente erstellt in {data_dir}")
    return data_dir


def demonstrate_document_processing():
    """Demonstriert die Dokumentenverarbeitung"""
    print("\n📚 Dokumentenverarbeitung")
    print("=" * 50)
    
    # Create sample documents
    data_dir = create_sample_documents()
    
    # Initialize processor
    processor = DocumentProcessor()
    
    # Load documents
    print("Lade Dokumente...")
    documents = processor.load_documents(str(data_dir))
    print(f"✅ {len(documents)} Dokumente geladen")
    
    # Get statistics
    stats = processor.get_document_statistics(documents)
    print(f"📊 Statistiken:")
    print(f"   - Gesamte Dokumente: {stats['total_documents']}")
    print(f"   - Gesamte Zeichen: {stats['total_chars']:,}")
    print(f"   - Durchschnittliche Länge: {stats['avg_chars_per_doc']:.0f} Zeichen")
    print(f"   - Dateitypen: {stats['file_types']}")
    
    # Split documents
    print("\nTeile Dokumente auf...")
    split_docs = processor.split_documents(documents, method="langchain")
    print(f"✅ {len(split_docs)} Chunks erstellt")
    
    # Create vector store
    print("\nErstelle Vector Store...")
    vector_store = processor.create_vector_store(split_docs, method="langchain")
    print("✅ Vector Store erstellt")
    
    return vector_store


def demonstrate_rag_queries(vector_store):
    """Demonstriert RAG-Queries"""
    print("\n🔍 RAG-Queries")
    print("=" * 50)
    
    # Initialize RAG engine
    rag_engine = RAGEngine(vector_store, method="langchain")
    
    # Sample questions
    questions = [
        "Was ist Machine Learning?",
        "Welche Deep Learning Architekturen gibt es?",
        "Wie funktioniert ein RAG System?",
        "Welche Vorteile hat RAG?",
        "Was sind die Hauptkomponenten von RAG?"
    ]
    
    # Test different strategies
    strategies = ["dense", "sparse", "hybrid"]
    
    for question in questions:
        print(f"\n❓ Frage: {question}")
        print("-" * 40)
        
        for strategy in strategies:
            try:
                result = rag_engine.query(question, strategy=strategy)
                print(f"🎯 {strategy.upper()}:")
                print(f"   Antwort: {result['answer'][:100]}...")
                print(f"   Zeit: {result['metadata']['processing_time']:.2f}s")
                print(f"   Dokumente: {result['metadata']['retrieved_docs_count']}")
            except Exception as e:
                print(f"❌ Fehler bei {strategy}: {str(e)}")


def demonstrate_strategy_comparison(vector_store):
    """Demonstriert Strategie-Vergleich"""
    print("\n📊 Strategie-Vergleich")
    print("=" * 50)
    
    rag_engine = RAGEngine(vector_store, method="langchain")
    
    question = "Was ist der Unterschied zwischen Machine Learning und Deep Learning?"
    
    print(f"❓ Frage: {question}")
    print("-" * 40)
    
    try:
        results = rag_engine.compare_strategies(question)
        
        for strategy, result in results.items():
            if "error" not in result:
                print(f"\n🎯 {strategy.upper()}:")
                print(f"   Antwort: {result['answer'][:150]}...")
                print(f"   Verarbeitungszeit: {result['processing_time']:.2f}s")
                print(f"   Gefundene Dokumente: {result['retrieved_docs_count']}")
                print(f"   Antwort-Länge: {len(result['answer'])} Zeichen")
            else:
                print(f"\n❌ {strategy.upper()}: {result['error']}")
                
    except Exception as e:
        print(f"❌ Fehler beim Strategie-Vergleich: {str(e)}")


def demonstrate_performance_metrics(vector_store):
    """Demonstriert Performance-Metriken"""
    print("\n⚡ Performance-Metriken")
    print("=" * 50)
    
    rag_engine = RAGEngine(vector_store, method="langchain")
    
    # Run some queries to populate cache
    test_questions = [
        "Was ist Machine Learning?",
        "Was ist Deep Learning?",
        "Was ist Machine Learning?",  # Duplicate for cache testing
    ]
    
    for question in test_questions:
        try:
            result = rag_engine.query(question, strategy="hybrid")
            print(f"✅ Query abgeschlossen: {question[:30]}...")
        except Exception as e:
            print(f"❌ Query fehlgeschlagen: {str(e)}")
    
    # Get performance metrics
    metrics = rag_engine.get_performance_metrics()
    
    print(f"\n📊 Performance-Metriken:")
    print(f"   - Cache Hit Rate: {metrics['cache_hit_rate']:.2%}")
    print(f"   - Cache Size: {metrics['cache_size']}")
    print(f"   - Framework: {metrics['method']}")
    print(f"   - Unterstützte Strategien: {', '.join(metrics['supported_strategies'])}")


def demonstrate_mlflow_integration():
    """Demonstriert MLflow Integration"""
    print("\n🔬 MLflow Integration")
    print("=" * 50)
    
    try:
        # Get MLflow experiments
        experiments = mlflow.search_experiments()
        print(f"✅ MLflow verbunden! {len(experiments)} Experimente gefunden.")
        
        if experiments:
            print("\n📋 Verfügbare Experimente:")
            for exp in experiments:
                print(f"   - {exp.name} (ID: {exp.experiment_id})")
                
                # Get recent runs
                runs = mlflow.search_runs(exp.experiment_id, max_results=3)
                if not runs.empty:
                    print(f"     Letzte Runs: {len(runs)}")
                else:
                    print("     Keine Runs gefunden")
        else:
            print("⚠️ Keine Experimente gefunden.")
            
    except Exception as e:
        print(f"❌ MLflow Fehler: {str(e)}")


def main():
    """Hauptfunktion"""
    print("🚀 Advanced RAG System - Beispiel")
    print("=" * 60)
    
    # Check if OpenAI API key is set
    if not os.getenv("OPENAI_API_KEY"):
        print("⚠️ OPENAI_API_KEY nicht gesetzt!")
        print("Bitte setze deinen OpenAI API Key:")
        print("export OPENAI_API_KEY='your-api-key-here'")
        return
    
    try:
        # Demonstrate document processing
        vector_store = demonstrate_document_processing()
        
        # Demonstrate RAG queries
        demonstrate_rag_queries(vector_store)
        
        # Demonstrate strategy comparison
        demonstrate_strategy_comparison(vector_store)
        
        # Demonstrate performance metrics
        demonstrate_performance_metrics(vector_store)
        
        # Demonstrate MLflow integration
        demonstrate_mlflow_integration()
        
        print("\n✅ Beispiel erfolgreich abgeschlossen!")
        print("\n🎯 Nächste Schritte:")
        print("1. Starte die Streamlit App: streamlit run src/web/streamlit_app.py")
        print("2. Starte die FastAPI App: uvicorn src.web.fastapi_app:app --reload")
        print("3. Öffne http://localhost:8501 für die Web-Oberfläche")
        print("4. Öffne http://localhost:8000/docs für die API-Dokumentation")
        
    except Exception as e:
        print(f"❌ Fehler: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main() 