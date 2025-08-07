"""
Streamlit Web Interface für das RAG System
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import json
import os
import sys

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.document_processor import DocumentProcessor
from src.rag_engine import RAGEngine
from src.config import settings, rag_config
import mlflow

# Page configuration
st.set_page_config(
    page_title="Advanced RAG System",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .sidebar-header {
        font-size: 1.5rem;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)


def initialize_session_state():
    """Initialisiert Session State Variablen"""
    if 'vector_store' not in st.session_state:
        st.session_state.vector_store = None
    if 'rag_engine' not in st.session_state:
        st.session_state.rag_engine = None
    if 'documents_loaded' not in st.session_state:
        st.session_state.documents_loaded = False
    if 'query_history' not in st.session_state:
        st.session_state.query_history = []
    if 'performance_metrics' not in st.session_state:
        st.session_state.performance_metrics = {}


def main():
    """Hauptfunktion der Streamlit App"""
    
    # Initialize session state
    initialize_session_state()
    
    # Header
    st.markdown('<h1 class="main-header">🤖 Advanced RAG System</h1>', unsafe_allow_html=True)
    st.markdown("**LangChain + LlamaIndex Integration für intelligente Dokumentenverarbeitung**")
    
    # Sidebar
    with st.sidebar:
        st.markdown('<h2 class="sidebar-header">⚙️ Konfiguration</h2>', unsafe_allow_html=True)
        
        # API Key Input
        api_key = st.text_input(
            "OpenAI API Key",
            type="password",
            help="Dein OpenAI API Key für LLM und Embedding Zugriff"
        )
        
        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key
        
        # Method Selection
        method = st.selectbox(
            "Framework",
            ["langchain", "llama_index"],
            help="Wähle zwischen LangChain und LlamaIndex"
        )
        
        # Strategy Selection
        if method == "langchain":
            strategy = st.selectbox(
                "Retrieval Strategie",
                ["hybrid", "dense", "sparse", "compression"],
                help="Verschiedene Retrieval-Strategien für optimale Ergebnisse"
            )
        else:
            strategy = st.selectbox(
                "Retrieval Strategie",
                ["dense"],
                help="LlamaIndex unterstützt derzeit nur Dense Retrieval"
            )
        
        # Advanced Settings
        with st.expander("🔧 Erweiterte Einstellungen"):
            chunk_size = st.slider("Chunk Size", 500, 2000, settings.chunk_size, 100)
            chunk_overlap = st.slider("Chunk Overlap", 0, 500, settings.chunk_overlap, 50)
            max_tokens = st.slider("Max Tokens", 1000, 8000, settings.max_tokens, 500)
            
            # Update settings
            settings.chunk_size = chunk_size
            settings.chunk_overlap = chunk_overlap
            settings.max_tokens = max_tokens
        
        # Performance Metrics
        if st.session_state.performance_metrics:
            st.markdown("### 📊 Performance")
            metrics = st.session_state.performance_metrics
            st.metric("Cache Hit Rate", f"{metrics.get('cache_hit_rate', 0):.2%}")
            st.metric("Cache Size", metrics.get('cache_size', 0))
            
            if st.button("🗑️ Cache löschen"):
                if st.session_state.rag_engine:
                    st.session_state.rag_engine.clear_cache()
                    st.success("Cache gelöscht!")
                    st.rerun()
    
    # Main content
    tab1, tab2, tab3, tab4 = st.tabs(["📚 Dokumente", "🔍 RAG Query", "📈 Analytics", "⚡ Performance"])
    
    with tab1:
        document_management_tab()
    
    with tab2:
        rag_query_tab(strategy)
    
    with tab3:
        analytics_tab()
    
    with tab4:
        performance_tab()


def document_management_tab():
    """Dokumentenverwaltungs-Tab"""
    st.header("📚 Dokumentenverwaltung")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # File Upload
        uploaded_files = st.file_uploader(
            "Dokumente hochladen",
            type=['pdf', 'docx', 'txt', 'html'],
            accept_multiple_files=True,
            help="Unterstützte Formate: PDF, DOCX, TXT, HTML"
        )
        
        if uploaded_files:
            st.success(f"{len(uploaded_files)} Dateien hochgeladen")
            
            # File preview
            with st.expander("📄 Datei-Vorschau"):
                for file in uploaded_files:
                    st.write(f"**{file.name}** ({file.size} bytes)")
        
        # Directory Input
        directory_path = st.text_input(
            "Oder Verzeichnispfad eingeben",
            placeholder="z.B. ./data/documents",
            help="Pfad zu einem Verzeichnis mit Dokumenten"
        )
    
    with col2:
        # Document Statistics
        if st.session_state.documents_loaded:
            st.markdown("### 📊 Dokumenten-Statistiken")
            # Placeholder für Statistiken
            st.info("Dokumenten-Statistiken werden hier angezeigt")
    
    # Process Documents Button
    if st.button("🚀 Dokumente verarbeiten", type="primary"):
        if uploaded_files or directory_path:
            process_documents(uploaded_files, directory_path)
        else:
            st.error("Bitte Dateien hochladen oder einen Verzeichnispfad angeben")


def process_documents(uploaded_files, directory_path):
    """Verarbeitet hochgeladene Dokumente"""
    
    with st.spinner("Dokumente werden verarbeitet..."):
        try:
            # Initialize processor
            processor = DocumentProcessor()
            
            documents = []
            
            # Process uploaded files
            if uploaded_files:
                # Save uploaded files temporarily
                temp_dir = "temp_uploads"
                os.makedirs(temp_dir, exist_ok=True)
                
                for file in uploaded_files:
                    file_path = os.path.join(temp_dir, file.name)
                    with open(file_path, "wb") as f:
                        f.write(file.getbuffer())
                
                documents.extend(processor.load_documents(temp_dir))
            
            # Process directory
            if directory_path and os.path.exists(directory_path):
                documents.extend(processor.load_documents(directory_path))
            
            if documents:
                # Split documents
                split_docs = processor.split_documents(documents, method="langchain")
                
                # Create vector store
                vector_store = processor.create_vector_store(split_docs, method="langchain")
                
                # Initialize RAG engine
                rag_engine = RAGEngine(vector_store, method="langchain")
                
                # Update session state
                st.session_state.vector_store = vector_store
                st.session_state.rag_engine = rag_engine
                st.session_state.documents_loaded = True
                
                # Show statistics
                stats = processor.get_document_statistics(documents)
                
                st.success(f"✅ {len(documents)} Dokumente erfolgreich verarbeitet!")
                
                # Display statistics
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Dokumente", stats["total_documents"])
                with col2:
                    st.metric("Zeichen", f"{stats['total_chars']:,}")
                with col3:
                    st.metric("Durchschnitt", f"{stats['avg_chars_per_doc']:.0f}")
                
                # File type distribution
                if stats["file_types"]:
                    fig = px.pie(
                        values=list(stats["file_types"].values()),
                        names=list(stats["file_types"].keys()),
                        title="Dateityp-Verteilung"
                    )
                    st.plotly_chart(fig, use_container_width=True)
                
            else:
                st.error("Keine Dokumente gefunden!")
                
        except Exception as e:
            st.error(f"Fehler bei der Dokumentenverarbeitung: {str(e)}")


def rag_query_tab(strategy):
    """RAG Query Tab"""
    st.header("🔍 RAG Query Interface")
    
    if not st.session_state.documents_loaded:
        st.warning("⚠️ Bitte zuerst Dokumente verarbeiten!")
        return
    
    # Query Input
    query = st.text_area(
        "Deine Frage",
        placeholder="Stelle eine Frage zu deinen Dokumenten...",
        height=100
    )
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        # Strategy comparison
        compare_strategies = st.checkbox("Strategien vergleichen", help="Vergleicht verschiedene Retrieval-Strategien")
    
    with col2:
        # Query Button
        if st.button("🔍 Suchen", type="primary"):
            if query:
                if compare_strategies:
                    compare_retrieval_strategies(query)
                else:
                    execute_single_query(query, strategy)
            else:
                st.error("Bitte eine Frage eingeben!")
    
    # Query History
    if st.session_state.query_history:
        st.markdown("### 📝 Query-Historie")
        
        for i, history_item in enumerate(reversed(st.session_state.query_history[-5:])):
            with st.expander(f"Query {len(st.session_state.query_history) - i}: {history_item['question'][:50]}..."):
                st.write(f"**Frage:** {history_item['question']}")
                st.write(f"**Antwort:** {history_item['answer']}")
                st.write(f"**Strategie:** {history_item['strategy']}")
                st.write(f"**Zeit:** {history_item['timestamp']}")
                st.write(f"**Verarbeitungszeit:** {history_item['processing_time']:.2f}s")


def execute_single_query(query, strategy):
    """Führt eine einzelne Query aus"""
    
    with st.spinner("Suche läuft..."):
        try:
            result = st.session_state.rag_engine.query(query, strategy)
            
            # Display results
            st.markdown("### 💡 Antwort")
            st.write(result["answer"])
            
            # Display metadata
            with st.expander("📊 Metadaten"):
                metadata = result["metadata"]
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Verarbeitungszeit", f"{metadata['processing_time']:.2f}s")
                with col2:
                    st.metric("Gefundene Dokumente", metadata["retrieved_docs_count"])
                with col3:
                    st.metric("Strategie", metadata["strategy"])
                
                st.write("**Quellen:**")
                for source in metadata["sources"]:
                    st.write(f"- {source}")
            
            # Display retrieved documents
            with st.expander("📄 Gefundene Dokumente"):
                for i, doc in enumerate(result["retrieved_documents"]):
                    st.markdown(f"**Dokument {i+1}:**")
                    st.write(doc.page_content[:500] + "..." if len(doc.page_content) > 500 else doc.page_content)
                    st.write(f"*Quelle: {doc.metadata.get('source', 'Unbekannt')}*")
                    st.divider()
            
            # Add to history
            st.session_state.query_history.append({
                "question": query,
                "answer": result["answer"],
                "strategy": strategy,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "processing_time": metadata["processing_time"]
            })
            
            # Update performance metrics
            st.session_state.performance_metrics = st.session_state.rag_engine.get_performance_metrics()
            
        except Exception as e:
            st.error(f"Fehler bei der Query: {str(e)}")


def compare_retrieval_strategies(query):
    """Vergleicht verschiedene Retrieval-Strategien"""
    
    with st.spinner("Strategien werden verglichen..."):
        try:
            results = st.session_state.rag_engine.compare_strategies(query)
            
            st.markdown("### 📊 Strategie-Vergleich")
            
            # Create comparison table
            comparison_data = []
            for strategy, result in results.items():
                if "error" not in result:
                    comparison_data.append({
                        "Strategie": strategy,
                        "Verarbeitungszeit (s)": result["processing_time"],
                        "Gefundene Dokumente": result["retrieved_docs_count"],
                        "Antwort-Länge": len(result["answer"])
                    })
            
            if comparison_data:
                df = pd.DataFrame(comparison_data)
                st.dataframe(df, use_container_width=True)
                
                # Performance chart
                fig = px.bar(
                    df,
                    x="Strategie",
                    y="Verarbeitungszeit (s)",
                    title="Verarbeitungszeit nach Strategie",
                    color="Strategie"
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Display individual results
                for strategy, result in results.items():
                    with st.expander(f"Strategie: {strategy}"):
                        if "error" not in result:
                            st.write(f"**Antwort:** {result['answer']}")
                            st.write(f"**Verarbeitungszeit:** {result['processing_time']:.2f}s")
                            st.write(f"**Gefundene Dokumente:** {result['retrieved_docs_count']}")
                        else:
                            st.error(f"Fehler: {result['error']}")
            
        except Exception as e:
            st.error(f"Fehler beim Strategie-Vergleich: {str(e)}")


def analytics_tab():
    """Analytics Tab"""
    st.header("📈 Analytics & Insights")
    
    if not st.session_state.query_history:
        st.info("Keine Query-Historie verfügbar. Führe einige Queries aus, um Analytics zu sehen.")
        return
    
    # Query Analytics
    st.markdown("### 📊 Query-Analytics")
    
    # Convert history to DataFrame
    df = pd.DataFrame(st.session_state.query_history)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # Time series of queries
    fig = px.line(
        df,
        x='timestamp',
        y='processing_time',
        title="Verarbeitungszeit über Zeit",
        labels={'processing_time': 'Zeit (s)', 'timestamp': 'Datum'}
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Strategy distribution
    strategy_counts = df['strategy'].value_counts()
    fig = px.pie(
        values=strategy_counts.values,
        names=strategy_counts.index,
        title="Verwendung der Retrieval-Strategien"
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Performance metrics
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Gesamt-Queries", len(df))
    with col2:
        st.metric("Durchschnittliche Zeit", f"{df['processing_time'].mean():.2f}s")
    with col3:
        st.metric("Längste Antwort", f"{df['answer'].str.len().max()} Zeichen")


def performance_tab():
    """Performance Tab"""
    st.header("⚡ Performance Monitoring")
    
    if not st.session_state.rag_engine:
        st.info("Kein RAG Engine verfügbar. Lade zuerst Dokumente.")
        return
    
    # MLflow Integration
    st.markdown("### 🔬 MLflow Experiment Tracking")
    
    try:
        # Get MLflow experiments
        experiments = mlflow.search_experiments()
        
        if experiments:
            st.success(f"✅ MLflow verbunden! {len(experiments)} Experimente gefunden.")
            
            # Display recent runs
            with st.expander("📋 Letzte MLflow Runs"):
                for exp in experiments[:5]:
                    runs = mlflow.search_runs(exp.experiment_id, max_results=5)
                    if not runs.empty:
                        st.write(f"**Experiment:** {exp.name}")
                        st.dataframe(runs[['run_id', 'status', 'start_time']], use_container_width=True)
        else:
            st.warning("⚠️ Keine MLflow Experimente gefunden.")
            
    except Exception as e:
        st.error(f"MLflow Fehler: {str(e)}")
    
    # System Performance
    st.markdown("### 💻 System Performance")
    
    if st.session_state.performance_metrics:
        metrics = st.session_state.performance_metrics
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Cache Hit Rate", f"{metrics.get('cache_hit_rate', 0):.2%}")
            st.metric("Cache Size", metrics.get('cache_size', 0))
        
        with col2:
            st.metric("Framework", metrics.get('method', 'Unknown'))
            st.metric("Strategien", len(metrics.get('supported_strategies', [])))
    
    # Performance Recommendations
    st.markdown("### 💡 Performance-Empfehlungen")
    
    recommendations = [
        "🎯 Verwende Hybrid-Retrieval für beste Ergebnisse",
        "⚡ Aktiviere Caching für wiederholte Queries",
        "📊 Überwache MLflow Metriken für Optimierung",
        "🔧 Passe Chunk-Größe basierend auf Dokumententyp an"
    ]
    
    for rec in recommendations:
        st.write(rec)


if __name__ == "__main__":
    main() 