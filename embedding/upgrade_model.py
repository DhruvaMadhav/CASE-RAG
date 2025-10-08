# RAG_project/upgrade_model_fixed.py
import json
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import os
import pickle
from tqdm import tqdm
from pathlib import Path

def upgrade_to_legal_model():
    """Upgrade to legal-optimized model using your existing chunks"""
    print("🔄 UPGRADING TO LEGAL-OPTIMIZED MODEL...")
    print("=" * 60)
    
    # Use Q&A optimized model
    model_name = "multi-qa-MiniLM-L6-cos-v1"
    
    print(f"📦 Loading model: {model_name}")
    print("   Specifically trained for question-answer retrieval")
    model = SentenceTransformer(model_name)
    
    # Load your existing chunks
    chunks_file = Path("legal_chunks_final_flat.json")
    print(f"📁 Loading your existing chunks from: {chunks_file}")
    
    with open(chunks_file, 'r', encoding='utf-8') as f:
        chunks = json.load(f)
    
    print(f"✅ Loaded {len(chunks)} chunks")
    
    # Prepare texts - optimized for legal Q&A
    texts = []
    for chunk in tqdm(chunks, desc="Preparing legal texts"):
        metadata = chunk['metadata']
        
        if metadata.get('is_verdict_chunk', False):
            # Verdict chunks - legal context focused
            legal_text = f"CASE: {metadata.get('case_name', '')}. "
            legal_text += f"VERDICT: {metadata.get('verdict', '')}. "
            legal_text += f"OUTCOME: {metadata.get('final_outcome', '')}. "
            legal_text += f"SECTIONS: {', '.join(metadata.get('acts_sections', []))}. "
            legal_text += f"CONTENT: {chunk['content'][:400]}"
        else:
            # Content chunks
            legal_text = f"CASE: {metadata.get('case_name', '')}. "
            legal_text += f"CONTENT: {chunk['content'][:500]}"
        
        texts.append(legal_text)
    
    # Generate new embeddings
    print("🔨 Generating legal-optimized embeddings...")
    print("   This may take 15-25 minutes...")
    embeddings = model.encode(
        texts, 
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )
    
    print(f"✅ Generated embeddings shape: {embeddings.shape}")
    
    # Build FAISS index
    dimension = embeddings.shape[1]
    print(f"📊 Building FAISS index (dimension: {dimension})...")
    
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)
    
    # Create embeddings folder if it doesn't exist
    output_dir = Path("embedding models/legal_optimized")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save everything
    print("💾 Saving legal-optimized embeddings...")
    
    # FIX: Convert Path to string for FAISS
    index_path = str(output_dir / "legal_index.faiss")
    faiss.write_index(index, index_path)
    
    # Save metadata
    metadata = [chunk['metadata'] for chunk in chunks]
    metadata_path = str(output_dir / "metadata.pkl")
    with open(metadata_path, 'wb') as f:
        pickle.dump(metadata, f)
    
    # Save config
    config = {
        'model_name': model_name,
        'total_chunks': len(chunks),
        'embedding_dimension': dimension,
        'purpose': 'legal_qa_retrieval',
        'optimized_for': 'question_answer_matching'
    }
    config_path = str(output_dir / "config.json")
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"✅ All files saved to: {output_dir}/")
    print(f"📊 Final stats:")
    print(f"   - Model: {model_name}")
    print(f"   - Chunks: {len(chunks)}")
    print(f"   - Dimension: {dimension}")
    
    return model, index

def quick_test():
    """Quick test to verify the new embeddings work"""
    print(f"\n🧪 QUICK VERIFICATION TEST")
    print("=" * 50)
    
    try:
        from rag_retriever import LegalRetriever
        
        retriever = LegalRetriever(embeddings_dir="embedding models/legal_optimized")
        retriever.load_index()
        
        print("✅ New embeddings loaded successfully!")
        
        # Test a simple query
        results = retriever.search("criminal breach of trust", k=2)
        print(f"📝 Test query results:")
        for i, result in enumerate(results):
            print(f"   {i+1}. {result['metadata']['case_name']} (score: {result['similarity_score']:.3f})")
            
    except Exception as e:
        print(f"❌ Error testing new embeddings: {e}")

if __name__ == "__main__":
    upgrade_to_legal_model()
    quick_test()