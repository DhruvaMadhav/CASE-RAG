# evaluation/run_evaluation.py
import sys
import json
from pathlib import Path

# Add parent directory to path
EVAL_DIR = Path(__file__).parent
BASE_DIR = EVAL_DIR.parent
sys.path.append(str(BASE_DIR))

from embedding.rag_retriever import LegalRetriever

# Import the fixed modules
from create_ground_truth import GroundTruthCreator, EVAL_QUERIES_FILE

def main():
    print("🚀 LEGAL OPTIMIZED RAG EVALUATION")
    print("=" * 50)
    
    # Step 1: Load RAG system with LEGAL OPTIMIZED embeddings
    print("\n🔧 Step 1: Loading legal-optimized RAG system...")
    embeddings_dir = "embedding models/legal_optimized"
    retriever = LegalRetriever(embeddings_dir=embeddings_dir)
    retriever.load_index()
    
    # Step 2: Create or load ground truth
    print("\n📝 Step 2: Setting up evaluation dataset...")
    creator = GroundTruthCreator()
    
    if EVAL_QUERIES_FILE.exists():
        creator.load_chunks()  # Just to show we have chunks
        with open(EVAL_QUERIES_FILE, 'r', encoding='utf-8') as f:
            queries = json.load(f)
        print(f"✅ Loaded {len(queries)} existing evaluation queries")
    else:
        print("   Creating new ground truth dataset...")
        queries = creator.create_ground_truth_dataset()
    
    # Step 3: Run comprehensive evaluation (using simplified version)
    print("\n🧪 Step 3: Running comprehensive evaluation...")
    
    # Simplified evaluation metrics
    K_VALUES = [1, 3, 5, 10]
    results_by_k = {}
    
    for k in K_VALUES:
        print(f"🔍 Evaluating at k={k}...")
        all_metrics = []
        
        for query_data in queries:
            retrieved_chunks = retriever.search(query_data['query'], k=k)
            
            # Calculate metrics
            retrieved_ids = [chunk['metadata']['filename'] for chunk in retrieved_chunks]
            expected_file = query_data['expected_chunk_id'].split('_')[0]
            
            # Precision@K
            hits_at_k = sum(1 for chunk_id in retrieved_ids[:k] if expected_file in chunk_id)
            precision = hits_at_k / k
            
            # Recall@K
            recall = 1.0 if any(expected_file in chunk_id for chunk_id in retrieved_ids[:k]) else 0.0
            
            # MRR
            mrr = 0.0
            for i, chunk_id in enumerate(retrieved_ids):
                if expected_file in chunk_id:
                    mrr = 1.0 / (i + 1)
                    break
            
            metrics = {
                'precision@k': precision,
                'recall@k': recall,
                'mrr': mrr,
                'hit': recall,
                'query': query_data['query'],
                'query_type': query_data['query_type'],
                'expected_case': query_data['expected_case']
            }
            all_metrics.append(metrics)
        
        # Aggregate for this k value
        overall_metrics = {
            'precision@k': sum(m['precision@k'] for m in all_metrics) / len(all_metrics),
            'recall@k': sum(m['recall@k'] for m in all_metrics) / len(all_metrics),
            'mrr': sum(m['mrr'] for m in all_metrics) / len(all_metrics),
            'hit_rate': sum(m['hit'] for m in all_metrics) / len(all_metrics)
        }
        
        # By query type
        by_query_type = {}
        for query_type in set(m['query_type'] for m in all_metrics):
            type_metrics = [m for m in all_metrics if m['query_type'] == query_type]
            by_query_type[query_type] = {
                'count': len(type_metrics),
                'precision@k': sum(m['precision@k'] for m in type_metrics) / len(type_metrics),
                'recall@k': sum(m['recall@k'] for m in type_metrics) / len(type_metrics),
                'hit_rate': sum(m['hit'] for m in type_metrics) / len(type_metrics)
            }
        
        results_by_k[f'k_{k}'] = {
            'k': k,
            'overall': overall_metrics,
            'by_query_type': by_query_type,
            'total_queries': len(queries)
        }
    
    # Generate report
    print("\n" + "="*60)
    print("📊 COMPREHENSIVE RAG EVALUATION REPORT")
    print("="*60)
    print(f"📈 Evaluation Parameters:")
    print(f"   Total Queries: {len(queries)}")
    print(f"   K Values: {K_VALUES}")
    print(f"   Model: multi-qa-MiniLM-L6-cos-v1 (Legal Optimized)")
    
    print(f"\n🎯 OVERALL RESULTS:")
    for k in K_VALUES:
        results = results_by_k[f'k_{k}']['overall']
        print(f"   k={k:<2} | Precision: {results['precision@k']:.3f} | "
              f"Recall: {results['recall@k']:.3f} | MRR: {results['mrr']:.3f} | "
              f"Hit Rate: {results['hit_rate']:.3f}")
    
    # Detailed analysis for k=5
    k5_results = results_by_k['k_5']
    print(f"\n🔍 DETAILED ANALYSIS (k=5):")
    print(f"   BY QUERY TYPE:")
    for q_type, metrics in k5_results['by_query_type'].items():
        print(f"     {q_type:<15} | Precision: {metrics['precision@k']:.3f} | "
              f"Recall: {metrics['recall@k']:.3f} | Hit Rate: {metrics['hit_rate']:.3f}")
    
    # Save results
    results_data = {
        'evaluation_parameters': {
            'total_queries': len(queries),
            'k_values': K_VALUES,
            'model': 'multi-qa-MiniLM-L6-cos-v1 (Legal Optimized)'
        },
        'results_by_k': results_by_k
    }
    
    output_file = EVAL_DIR / "evaluation_results_legal_optimized.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results_data, f, indent=2, ensure_ascii=False)
    
    print(f"\n💾 Results saved to: {output_file}")
    
    return results_data

if __name__ == "__main__":
    results = main()