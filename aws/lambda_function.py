"""
AWS Lambda Function für das RAG System
"""

import json
import os
import boto3
from typing import Dict, Any
import tempfile
import logging

# Lambda Layer Dependencies (werden als Layer bereitgestellt)
from src.document_processor import DocumentProcessor
from src.rag_engine import RAGEngine
from src.config import settings

# AWS Services
s3 = boto3.client('s3')
dynamodb = boto3.resource('dynamodb')

# Configure logging
logger = logging.getLogger()
logger.setLevel(logging.INFO)

# Global variables (wird zwischen Lambda-Invokes beibehalten)
vector_store = None
rag_engine = None

def lambda_handler(event: Dict[str, Any], context: Any) -> Dict[str, Any]:
    """
    Haupt-Lambda-Handler für RAG-Anfragen
    """
    try:
        # Parse request
        http_method = event.get('httpMethod', 'GET')
        path = event.get('path', '/')
        
        # Route requests
        if http_method == 'GET' and path == '/health':
            return health_check()
        elif http_method == 'POST' and path == '/query':
            return handle_query(event)
        elif http_method == 'POST' and path == '/documents/upload':
            return handle_document_upload(event)
        elif http_method == 'GET' and path == '/documents/statistics':
            return get_document_statistics()
        else:
            return {
                'statusCode': 404,
                'body': json.dumps({'error': 'Endpoint not found'})
            }
            
    except Exception as e:
        logger.error(f"Lambda error: {str(e)}")
        return {
            'statusCode': 500,
            'body': json.dumps({'error': 'Internal server error'})
        }

def health_check() -> Dict[str, Any]:
    """Health check endpoint"""
    return {
        'statusCode': 200,
        'headers': {
            'Content-Type': 'application/json',
            'Access-Control-Allow-Origin': '*'
        },
        'body': json.dumps({
            'status': 'healthy',
            'service': 'RAG System Lambda'
        })
    }

def handle_query(event: Dict[str, Any]) -> Dict[str, Any]:
    """Handle RAG query requests"""
    global rag_engine
    
    try:
        # Parse request body
        body = json.loads(event.get('body', '{}'))
        question = body.get('question', '')
        strategy = body.get('strategy', 'hybrid')
        
        if not question:
            return {
                'statusCode': 400,
                'body': json.dumps({'error': 'Question is required'})
            }
        
        # Initialize RAG engine if not exists
        if rag_engine is None:
            rag_engine = initialize_rag_engine()
        
        # Process query
        result = rag_engine.query(question, strategy)
        
        return {
            'statusCode': 200,
            'headers': {
                'Content-Type': 'application/json',
                'Access-Control-Allow-Origin': '*'
            },
            'body': json.dumps({
                'question': result['question'],
                'answer': result['answer'],
                'strategy': result['metadata']['strategy'],
                'processing_time': result['metadata']['processing_time'],
                'sources': result['metadata']['sources']
            })
        }
        
    except Exception as e:
        logger.error(f"Query error: {str(e)}")
        return {
            'statusCode': 500,
            'body': json.dumps({'error': f'Query failed: {str(e)}'})
        }

def handle_document_upload(event: Dict[str, Any]) -> Dict[str, Any]:
    """Handle document upload requests"""
    global vector_store, rag_engine
    
    try:
        # Parse multipart form data
        body = event.get('body', '')
        content_type = event.get('headers', {}).get('content-type', '')
        
        if 'multipart/form-data' not in content_type:
            return {
                'statusCode': 400,
                'body': json.dumps({'error': 'Multipart form data required'})
            }
        
        # Process uploaded files
        processor = DocumentProcessor()
        
        # Save to S3 and process
        with tempfile.TemporaryDirectory() as temp_dir:
            # TODO: Parse multipart data and save files
            # For now, placeholder
            documents = processor.load_documents(temp_dir)
            
            if documents:
                # Create vector store
                split_docs = processor.split_documents(documents)
                vector_store = processor.create_vector_store(split_docs)
                
                # Initialize RAG engine
                rag_engine = RAGEngine(vector_store)
                
                return {
                    'statusCode': 200,
                    'headers': {
                        'Content-Type': 'application/json',
                        'Access-Control-Allow-Origin': '*'
                    },
                    'body': json.dumps({
                        'message': f'{len(documents)} documents processed successfully'
                    })
                }
            else:
                return {
                    'statusCode': 400,
                    'body': json.dumps({'error': 'No documents found'})
                }
                
    except Exception as e:
        logger.error(f"Upload error: {str(e)}")
        return {
            'statusCode': 500,
            'body': json.dumps({'error': f'Upload failed: {str(e)}'})
        }

def get_document_statistics() -> Dict[str, Any]:
    """Get document statistics"""
    try:
        # TODO: Implement statistics from DynamoDB
        return {
            'statusCode': 200,
            'headers': {
                'Content-Type': 'application/json',
                'Access-Control-Allow-Origin': '*'
            },
            'body': json.dumps({
                'total_documents': 0,
                'total_chars': 0,
                'file_types': {}
            })
        }
        
    except Exception as e:
        logger.error(f"Statistics error: {str(e)}")
        return {
            'statusCode': 500,
            'body': json.dumps({'error': f'Statistics failed: {str(e)}'})
        }

def initialize_rag_engine() -> RAGEngine:
    """Initialize RAG engine with existing vector store"""
    global vector_store
    
    # TODO: Load existing vector store from S3
    # For now, return None
    return None 