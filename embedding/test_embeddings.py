# test_embeddings_directly.py
import json
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import pickle
import os
from pathlib import Path

def test_embeddings_directly():
    """Test the new embeddings directly without retriever dependency"""
    print("🧪 TESTING NEW EMBEDDINGS DIRECTLY")
    print("=" * 50)
    
    # Check if embeddings were created
    embeddings_dir = Path("embedding models/legal_optimized")
    
    if not embeddings_dir.exists():
        print("❌ Embeddings directory not found!")
        print("   Please run upgrade_model_fixed.py first")
        return
    
    print(f"📁 Found embeddings in: {embeddings_dir}")
    
    # List files
    files = list(embeddings_dir.glob("*"))
    print("📄 Files created:")
    for file in files:
        print(f"   - {file.name}")
    
    # Load the index and test
    try:
        # Load FAISS index
        index_path = embeddings_dir / "legal_index.faiss"
        index = faiss.read_index(str(index_path))
        print(f"✅ FAISS index loaded: {index.ntotal} vectors")
        
        # Load metadata
        metadata_path = embeddings_dir / "metadata.pkl"
        with open(metadata_path, 'rb') as f:
            metadata = pickle.load(f)
        print(f"✅ Metadata loaded: {len(metadata)} items")
        
        # Load config
        config_path = embeddings_dir / "config.json"
        with open(config_path, 'r') as f:
            config = json.load(f)
        print(f"✅ Config loaded - Model: {config['model_name']}")
        
        # Load the model
        model = SentenceTransformer(config['model_name'])
        print(f"✅ Model loaded: {config['model_name']}")
        
        # Test some queries
        test_queries = [
            "criminal breach of trust section 405",
            "murder conviction section 302",
            "appeal allowed supreme court",
            "cheating cases section 420"
        ]
        
        print(f"\n🔍 TESTING QUERIES:")
        for query in test_queries:
            print(f"\n📝 Query: '{query}'")
            
            # Encode query
            query_embedding = model.encode([query], convert_to_numpy=True)
            
            # Search
            k = 3
            scores, indices = index.search(query_embedding, k)
            
            print(f"   Top {k} results:")
            for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
                if idx < len(metadata):
                    case_meta = metadata[idx]
                    print(f"   {i+1}. {case_meta.get('case_name', 'Unknown')}")
                    print(f"      Score: {score:.3f}")
                    
                    # Show relevant sections
                    sections = case_meta.get('acts_sections', [])
                    if sections:
                        print(f"      Sections: {sections[0]}")
        
        print(f"\n✅ SUCCESS! New embeddings are working correctly!")
        
    except Exception as e:
        print(f"❌ Error testing embeddings: {e}")
        import traceback
        traceback.print_exc()

def verify_improvement():
    """Compare with old performance if possible"""
    print(f"\n📊 PERFORMANCE VERIFICATION")
    print("=" * 40)
    
    # Load evaluation queries if available
    eval_file = Path("evaluation_queries.json")
    if not eval_file.exists():
        print("ℹ️  No evaluation queries found for detailed testing")
        return
    
    with open(eval_file, 'r') as f:
        eval_queries = json.load(f)
    
    # Test legal topic queries
    legal_topics = [q for q in eval_queries if q['query_type'] == 'legal_topic'][:5]
    
    print(f"Testing {len(legal_topics)} legal topic queries...")
    
    # Load embeddings for testing
    embeddings_dir = Path("embedding models/legal_optimized")
    index = faiss.read_index(str(embeddings_dir / "legal_index.faiss"))
    
    with open(embeddings_dir / "metadata.pkl", 'rb') as f:
        metadata = pickle.load(f)
    
    with open(embeddings_dir / "config.json", 'r') as f:
        config = json.load(f)
    
    model = SentenceTransformer(config['model_name'])
    
    hits = 0
    for query_data in legal_topics:
        query = query_data['query']
        expected_file = query_data['expected_chunk_id'].split('_')[0]
        
        # Search
        query_embedding = model.encode([query], convert_to_numpy=True)
        scores, indices = index.search(query_embedding, 5)
        
        # Check if expected case is in results
        retrieved_files = [metadata[idx]['filename'] for idx in indices[0] if idx < len(metadata)]
        hit = any(expected_file in f for f in retrieved_files)
        
        if hit:
            hits += 1
            print(f"✅ '{query}'")
        else:
            print(f"❌ '{query}'")
    
    hit_rate = hits / len(legal_topics)
    print(f"\n🎯 Legal Topic Hit Rate: {hit_rate:.3f} ({hit_rate*100:.1f}%)")

if __name__ == "__main__":
    test_embeddings_directly()
    verify_improvement()