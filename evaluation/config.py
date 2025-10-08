# evaluation/config.py
import os
from pathlib import Path

# Path configurations
BASE_DIR = Path(__file__).parent.parent
EVAL_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR

# File paths
CHUNKS_FILE = DATA_DIR / "legal_chunks_final_flat.json"
EVAL_QUERIES_FILE = EVAL_DIR / "evaluation_queries.json"
EVAL_RESULTS_FILE = EVAL_DIR / "evaluation_results_legal_optimized.json"

# Evaluation parameters
K_VALUES = [1, 3, 5, 10]
NUM_EVAL_QUERIES = 100
RANDOM_SEED = 42

# Model configuration (pointing to our new embeddings)
EMBEDDINGS_DIR = BASE_DIR / "embedding models" / "legal_optimized"

# Ensure directories exist
os.makedirs(EVAL_DIR, exist_ok=True)