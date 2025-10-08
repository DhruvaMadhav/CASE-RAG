# rag_retriever.py
import faiss
import pickle
import json
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any

class LegalRetriever:
    def __init__(self, embeddings_dir: str = "embedding models/legal_optimized"):
        self.embeddings_dir = embeddings_dir
        self.model = None
        self.index = None
        self.metadata = None
        self.config = None
        
    def load_index(self):
        """Load pre-built index and metadata"""
        # Load index
        index_path = f"{self.embeddings_dir}/legal_index.faiss"
        self.index = faiss.read_index(index_path)
        
        # Load metadata
        metadata_path = f"{self.embeddings_dir}/metadata.pkl"
        with open(metadata_path, 'rb') as f:
            self.metadata = pickle.load(f)
        
        # Load config
        config_path = f"{self.embeddings_dir}/config.json"
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        
        # Load model
        self.model = SentenceTransformer(self.config['model_name'])
        
        print(f"✅ Loaded index with {self.index.ntotal} vectors")
    
    def search(self, query: str, k: int = 5, filters: Dict = None) -> List[Dict[str, Any]]:
        """Search with optional filters"""
        if self.model is None or self.index is None:
            self.load_index()
        
        # Encode query
        query_embedding = self.model.encode([query], convert_to_numpy=True)
        
        # Search
        scores, indices = self.index.search(query_embedding, k)
        
        # Prepare results with filtering
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.metadata):
                metadata = self.metadata[idx]
                
                # Apply filters if provided
                if filters:
                    skip = False
                    for key, value in filters.items():
                        if key in metadata and metadata[key] != value:
                            skip = True
                            break
                    if skip:
                        continue
                
                results.append({
                    'content': self._get_chunk_content(idx),
                    'metadata': metadata,
                    'similarity_score': float(score)
                })
        
        return results
    
    def _get_chunk_content(self, idx: int) -> str:
        """Get chunk content by index (you might want to store this separately for large datasets)"""
        # For now, we'll reconstruct from metadata
        # In production, you might want to store content separately
        metadata = self.metadata[idx]
        if metadata.get('is_verdict_chunk'):
            return f"Verdict: {metadata.get('verdict', '')} - {metadata.get('case_summary', '')}"
        else:
            return metadata.get('case_summary', 'Content chunk')
    
    def search_by_judge(self, judge_name: str, query: str = "", k: int = 5):
        """Search for cases by specific judge"""
        filters = {'judge': judge_name}
        return self.search(query, k, filters)
    
    def search_by_verdict(self, verdict_type: str, query: str = "", k: int = 5):
        """Search for cases by verdict type"""
        filters = {'verdict_type': verdict_type}
        return self.search(query, k, filters)

# Quick usage example
def demo_retrieval():
    retriever = LegalRetriever()
    retriever.load_index()
    
    # Search examples
    results = retriever.search("criminal breach of trust", k=3)
    for res in results:
        print(res,"\n\n\n")
    
    # Filter by judge
    judge_results = retriever.search_by_judge("Arijit Pasayat, J.", "appeal allowed")
    print("Judge-specific results:", judge_results)

demo_retrieval()