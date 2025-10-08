# evaluation/utils/metrics.py
import numpy as np
from typing import List, Dict, Any

def calculate_precision_at_k(retrieved_chunks: List, expected_chunk_id: str, k: int) -> float:
    """Calculate Precision@K"""
    retrieved_ids = [chunk['metadata']['filename'] for chunk in retrieved_chunks[:k]]
    expected_file = expected_chunk_id.split('_')[0]
    
    hits = sum(1 for chunk_id in retrieved_ids if expected_file in chunk_id)
    return hits / k

def calculate_recall_at_k(retrieved_chunks: List, expected_chunk_id: str, k: int) -> float:
    """Calculate Recall@K"""
    retrieved_ids = [chunk['metadata']['filename'] for chunk in retrieved_chunks[:k]]
    expected_file = expected_chunk_id.split('_')[0]
    
    return 1.0 if any(expected_file in chunk_id for chunk_id in retrieved_ids) else 0.0

def calculate_mrr(retrieved_chunks: List, expected_chunk_id: str) -> float:
    """Calculate Mean Reciprocal Rank"""
    retrieved_ids = [chunk['metadata']['filename'] for chunk in retrieved_chunks]
    expected_file = expected_chunk_id.split('_')[0]
    
    for i, chunk_id in enumerate(retrieved_ids):
        if expected_file in chunk_id:
            return 1.0 / (i + 1)
    return 0.0

def calculate_all_metrics(retrieved_chunks: List, expected_chunk_id: str, k: int) -> Dict[str, float]:
    """Calculate all retrieval metrics"""
    return {
        'precision@k': calculate_precision_at_k(retrieved_chunks, expected_chunk_id, k),
        'recall@k': calculate_recall_at_k(retrieved_chunks, expected_chunk_id, k),
        'mrr': calculate_mrr(retrieved_chunks, expected_chunk_id),
        'hit': calculate_recall_at_k(retrieved_chunks, expected_chunk_id, k)
    }