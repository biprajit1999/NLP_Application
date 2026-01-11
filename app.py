"""
BERT Question Answering System - Backend Flask Application
Production-Grade Implementation

Author: NLP Application Engineer
Date: 2025-12-13
Version: 1.0

This module provides a Flask-based REST API for serving a fine-tuned BERT 
model for extractive question answering tasks.
"""

import os
import json
import torch
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple
from dataclasses import dataclass, asdict

import numpy as np
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from transformers import BertForQuestionAnswering, BertTokenizer

# ==================== LOGGING CONFIGURATION ====================

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('qa_system.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ==================== CONFIGURATION CLASS ====================

# @dataclass
# class Config:
#     """Application Configuration"""
#     # USE A PUBLIC MODEL TEMPORARILY
#     MODEL_PATH: str = "deepset/bert-base-cased-squad2" 
#     TOKENIZER_PATH: str = "deepset/bert-base-cased-squad2"
    
#     MAX_SEQ_LENGTH: int = 384
#     MAX_ANSWER_LENGTH: int = 30
#     N_BEST_SIZE: int = 20
#     DEBUG: bool = True
#     HOST: str = "0.0.0.0"
#     PORT: int = 2010  # Keeping your port 6000 setting
#     DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class Config:
    """Application Configuration"""
    # USE YOUR LOCALLY FINETUNED MODEL (from the notebook)
    MODEL_PATH: str = "biprajit1999/bert-qa-finetuned"
    TOKENIZER_PATH: str = "biprajit1999/bert-qa-finetuned"
    
    MAX_SEQ_LENGTH: int = 384
    MAX_ANSWER_LENGTH: int = 30
    N_BEST_SIZE: int = 20
    DEBUG: bool = True
    HOST: str = "0.0.0.0"
    PORT: int = 2010
    DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"



config = Config()

# ==================== BERT QA MODEL WRAPPER ====================

class BERTQAModel:
    """
    Wrapper class for BERT Question Answering model.
    Handles model loading, preprocessing, inference, and postprocessing.
    """
    
    def __init__(self, model_path: str, tokenizer_path: str, device: str = "cpu"):
        """
        Initialize the QA model.
        
        Args:
            model_path: Path to saved fine-tuned model
            tokenizer_path: Path to saved tokenizer
            device: Device to run inference on ('cuda' or 'cpu')
        """
        self.device = torch.device(device)
        self.model_path = model_path
        self.tokenizer_path = tokenizer_path
        
        try:
            logger.info(f"Loading model from {model_path}")
            self.model = BertForQuestionAnswering.from_pretrained(model_path)
            self.model.to(self.device)
            self.model.eval()
            logger.info("Model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
            raise
        
        try:
            logger.info(f"Loading tokenizer from {tokenizer_path}")
            self.tokenizer = BertTokenizer.from_pretrained(tokenizer_path)
            logger.info("Tokenizer loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load tokenizer: {str(e)}")
            raise
    
    def preprocess_inputs(self, question: str, context: str, 
                         max_seq_length: int = 384) -> Dict:
        """
        Preprocess question and context for BERT model.
        
        Format: [CLS] question [SEP] context [SEP]
        
        Args:
            question: Question text
            context: Context/passage text
            max_seq_length: Maximum sequence length
            
        Returns:
            Dictionary with preprocessed inputs
        """
        try:
            # Tokenize inputs
            encodings = self.tokenizer.encode_plus(
                question,
                context,
                add_special_tokens=True,
                max_length=max_seq_length,
                truncation='only_second',  # Truncate context only
                padding='max_length',
                return_tensors='pt',
                return_token_type_ids=True,
                return_attention_mask=True
            )
            
            return encodings
        except Exception as e:
            logger.error(f"Preprocessing error: {str(e)}")
            raise
    
    def predict(self, question: str, context: str, 
                max_seq_length: int = 384,
                max_answer_length: int = 30,
                n_best: int = 20) -> Dict:
        """
        Predict answer for given question and context.
        
        Args:
            question: Question text
            context: Context/passage text
            max_seq_length: Maximum sequence length
            max_answer_length: Maximum answer length
            n_best: Number of best predictions to consider
            
        Returns:
            Dictionary with predicted answer and confidence score
        """
        try:
            # Preprocess inputs
            encodings = self.preprocess_inputs(question, context, max_seq_length)
            
            # Move to device
            input_ids = encodings['input_ids'].to(self.device)
            attention_mask = encodings['attention_mask'].to(self.device)
            token_type_ids = encodings['token_type_ids'].to(self.device)
            
            # Model inference
            with torch.no_grad():
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids
                )
            
            start_logits = outputs.start_logits[0].cpu().numpy()
            end_logits = outputs.end_logits[0].cpu().numpy()
            
            # Get token sequence
            tokens = self.tokenizer.convert_ids_to_tokens(input_ids[0])
            
            # Find best answer span
            answer = self._extract_answer(
                start_logits, end_logits, tokens, context,
                max_answer_length, n_best
            )
            
            return answer
            
        except Exception as e:
            logger.error(f"Prediction error: {str(e)}")
            raise
    
    def _extract_answer(self, start_logits: np.ndarray, 
                       end_logits: np.ndarray,
                       tokens: list, context: str,
                       max_answer_length: int = 30,
                       n_best: int = 20) -> Dict:
        """
        Extract answer from logits.
        
        Args:
            start_logits: Start token logits
            end_logits: End token logits
            tokens: Tokenized sequence
            context: Original context text
            max_answer_length: Maximum answer length
            n_best: Number of best candidates
            
        Returns:
            Dictionary with answer text and confidence
        """
        # Get [SEP] token position (context starts after this)
        sep_idx = tokens.index('[SEP]') if '[SEP]' in tokens else 0
        context_start = sep_idx + 1
        
        # Find best candidate answers
        candidates = []
        
        for start_idx in np.argsort(start_logits)[-n_best:][::-1]:
            for end_idx in np.argsort(end_logits)[-n_best:][::-1]:
                # Validate answer span
                if end_idx < start_idx or (end_idx - start_idx) > max_answer_length:
                    continue
                if start_idx < context_start or end_idx < context_start:
                    continue
                
                score = start_logits[start_idx] + end_logits[end_idx]
                
                # Decode tokens to text
                answer_tokens = tokens[start_idx:end_idx + 1]
                answer_text = self.tokenizer.convert_tokens_to_string(answer_tokens)
                answer_text = answer_text.strip()
                
                if answer_text:
                    candidates.append({
                        'text': answer_text,
                        'confidence': float(score),
                        'start_idx': int(start_idx),
                        'end_idx': int(end_idx)
                    })
        
        # Return best candidate
        if candidates:
            best = max(candidates, key=lambda x: x['confidence'])
            return {
                'answer': best['text'],
                'confidence': best['confidence'],
                'candidates': candidates[:5]  # Top 5 candidates
            }
        else:
            return {
                'answer': 'No answer found',
                'confidence': 0.0,
                'candidates': []
            }


# ==================== FLASK APP INITIALIZATION ====================

# app = Flask(__name__, template_folder='templates', static_folder='static')
# Add these imports at the top if missing
import os

# Get the absolute path of the directory containing app.py
base_dir = os.path.abspath(os.path.dirname(__file__))
template_dir = os.path.join(base_dir, 'templates')
static_dir = os.path.join(base_dir, 'static')

# Initialize Flask with explicit paths
app = Flask(__name__, template_folder=template_dir, static_folder=static_dir)

# Add this debug print to see EXACTLY where it's looking
print(f"DEBUG: Looking for templates in: {template_dir}")
print(f"DEBUG: Does template folder exist? {os.path.exists(template_dir)}")
print(f"DEBUG: Does index.html exist? {os.path.exists(os.path.join(template_dir, 'index.html'))}")

CORS(app)

# Load model globally
try:
    qa_model = BERTQAModel(
        config.MODEL_PATH,
        config.TOKENIZER_PATH,
        config.DEVICE
    )
    logger.info("QA Model initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize model: {str(e)}")
    qa_model = None


# ==================== API ENDPOINTS ====================

# @app.route('/', methods=['GET'])
# def index():
#     """Serve the web UI"""
#     return render_template('index.html')


@app.route('/', methods=['GET'])
def index():
    try:
        # Manually read and return the file content
        with open(os.path.join(template_dir, 'index.html'), 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        return f"<h1>Error reading file: {str(e)}</h1><p>Path tried: {os.path.join(template_dir, 'index.html')}</p>"
    


@app.route('/api/predict', methods=['POST'])
def predict():
    """
    API endpoint for question answering.
    
    Expected JSON payload:
    {
        "question": "What is the capital of France?",
        "context": "Paris is the capital of France..."
    }
    
    Returns:
    {
        "status": "success",
        "answer": "Paris",
        "confidence": 0.95,
        "candidates": [...]
    }
    """
    try:
        # Validate model
        if qa_model is None:
            return jsonify({
                'status': 'error',
                'message': 'Model not initialized'
            }), 500
        
        # Parse request
        data = request.get_json()
        
        if not data:
            return jsonify({
                'status': 'error',
                'message': 'No JSON data provided'
            }), 400
        
        question = data.get('question', '').strip()
        context = data.get('context', '').strip()
        
        # Validate inputs
        if not question:
            return jsonify({
                'status': 'error',
                'message': 'Question is required'
            }), 400
        
        if not context:
            return jsonify({
                'status': 'error',
                'message': 'Context is required'
            }), 400
        
        # Run prediction
        logger.info(f"Processing - Question: {question[:50]}... Context: {context[:50]}...")
        result = qa_model.predict(question, context)
        
        return jsonify({
            'status': 'success',
            'answer': result['answer'],
            'confidence': result['confidence'],
            'candidates': result['candidates']
        }), 200
        
    except Exception as e:
        logger.error(f"Prediction endpoint error: {str(e)}", exc_info=True)
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': qa_model is not None,
        'device': config.DEVICE
    }), 200


# ==================== ERROR HANDLERS ====================

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify({
        'status': 'error',
        'message': 'Endpoint not found'
    }), 404


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    logger.error(f"Internal server error: {str(error)}", exc_info=True)
    return jsonify({
        'status': 'error',
        'message': 'Internal server error'
    }), 500


# ==================== MAIN ====================

if __name__ == '__main__':
    logger.info(f"Starting BERT QA Server on {config.HOST}:{config.PORT}")
    logger.info(f"Device: {config.DEVICE}")
    
    app.run(
        host=config.HOST,
        port=config.PORT,
        debug=config.DEBUG,
        threaded=True
    )
