# RAG_project/test_legal_upgrade.py
import json
from pathlib import Path
import sys

# Import your existing retriever (adjust path as needed)
sys.path.append('.')  # Add current directory to path

# If you have a retriever in chunking folder, use:
from chunking.final_legal_chunker import FinalLegalChunker  # or whatever your retriever class is

def test_legal_upgrade():
    """Test the new legal-optimized embeddings"""
    print("🧪 TESTING LEGAL-OPTIMIZED EMBEDDINGS")
    print("=" * 50)
    
    # You might need to modify your retriever to point to new embeddings
    # For now, let's do a quick manual test
    
    from rag_retriever import LegalRetriever  # Your existing retriever
    
    # Use the new embeddings
    retriever = LegalRetriever(embeddings_dir="embedding models/legal_optimized")
    retriever.load_index()
    
    # Test problematic queries
    problem_queries = [
        "Cases about Section 34 of the Indian Penal Code",
        "What is criminal breach of trust under Section 405?",
        "Supreme Court judgments about murder conviction",
        "Appeal allowed in cheating cases",
        "Legal principles in contractual obligations"
    ]
    
    print("🔍 Testing problematic queries with new model:")
    for query in problem_queries:
        print(f"\n📝 Query: '{query}'")
        results = retriever.search(query, k=3)
        
        for i, result in enumerate(results):
            print(f"   {i+1}. {result['metadata']['case_name']}")
            print(f"      Score: {result['similarity_score']:.3f}")
            
            # Show why it might be relevant
            sections = result['metadata'].get('acts_sections', [])
            if sections:
                print(f"      Sections: {sections[0]}")
    
    # Quick performance check
    print(f"\n📊 QUICK PERFORMANCE CHECK")
    print("=" * 40)
    
    # Load evaluation queries if available
    eval_file = Path("evaluation/evaluation_queries.json")
    if eval_file.exists():
        with open(eval_file, 'r') as f:
            eval_queries = json.load(f)
        
        # Test legal topic queries
        legal_topics = [q for q in eval_queries if q['query_type'] == 'legal_topic'][:10]
        hits = 0
        
        for query_data in legal_topics:
            results = retriever.search(query_data['query'], k=5)
            retrieved_files = [r['metadata']['filename'] for r in results]
            expected_file = query_data['expected_chunk_id'].split('_')[0]
            
            if any(expected_file in f for f in retrieved_files):
                hits += 1
        
        hit_rate = hits / len(legal_topics)
        print(f"🎯 Legal Topic Hit Rate: {hit_rate:.3f} ({hit_rate*100:.1f}%)")
        print(f"   Tested: {len(legal_topics)} legal topic queries")

if __name__ == "__main__":
    test_legal_upgrade()