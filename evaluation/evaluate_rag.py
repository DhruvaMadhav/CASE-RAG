# evaluation/evaluate_rag.py
import json
import numpy as np
from tqdm import tqdm
from pathlib import Path
from typing import List, Dict, Any

from .config import EVAL_QUERIES_FILE, EVAL_RESULTS_FILE, K_VALUES
from .utils.metrics import calculate_all_metrics

class RAGEvaluator:
    def __init__(self, retriever):
        self.retriever = retriever
        self.results = {}
    
    def load_evaluation_queries(self) -> List[Dict[str, Any]]:
        """Load evaluation queries"""
        if not EVAL_QUERIES_FILE.exists():
            raise FileNotFoundError(f"Evaluation queries not found. Run create_ground_truth.py first.")
        
        with open(EVAL_QUERIES_FILE, 'r', encoding='utf-8') as f:
            queries = json.load(f)
        
        print(f"✅ Loaded {len(queries)} evaluation queries")
        return queries
    
    def evaluate_at_k(self, k: int, queries: List[Dict]) -> Dict[str, Any]:
        """Evaluate retrieval at specific k value"""
        print(f"🔍 Evaluating at k={k}...")
        
        all_metrics = []
        
        for query_data in tqdm(queries, desc=f"k={k}"):
            # Perform retrieval
            retrieved_chunks = self.retriever.search(query_data['query'], k=k)
            
            # Calculate metrics
            metrics = calculate_all_metrics(retrieved_chunks, query_data['expected_chunk_id'], k)
            metrics.update({
                'query': query_data['query'],
                'query_type': query_data['query_type'],
                'difficulty': query_data['difficulty'],
                'expected_case': query_data['expected_case'],
                'retrieved_cases': [chunk['metadata']['case_name'] for chunk in retrieved_chunks],
                'retrieved_scores': [chunk['similarity_score'] for chunk in retrieved_chunks]
            })
            
            all_metrics.append(metrics)
        
        return self._aggregate_metrics(all_metrics, k)
    
    def _aggregate_metrics(self, all_metrics: List[Dict], k: int) -> Dict[str, Any]:
        """Aggregate metrics across all queries"""
        # Overall metrics
        overall_metrics = {
            'precision@k': np.mean([m['precision@k'] for m in all_metrics]),
            'recall@k': np.mean([m['recall@k'] for m in all_metrics]),
            'mrr': np.mean([m['mrr'] for m in all_metrics]),
            'hit_rate': np.mean([m['hit'] for m in all_metrics])
        }
        
        # Metrics by query type
        query_type_metrics = {}
        for query_type in set(m['query_type'] for m in all_metrics):
            type_metrics = [m for m in all_metrics if m['query_type'] == query_type]
            query_type_metrics[query_type] = {
                'count': len(type_metrics),
                'precision@k': np.mean([m['precision@k'] for m in type_metrics]),
                'recall@k': np.mean([m['recall@k'] for m in type_metrics]),
                'mrr': np.mean([m['mrr'] for m in type_metrics]),
                'hit_rate': np.mean([m['hit'] for m in type_metrics])
            }
        
        # Metrics by difficulty
        difficulty_metrics = {}
        for difficulty in set(m['difficulty'] for m in all_metrics):
            diff_metrics = [m for m in all_metrics if m['difficulty'] == difficulty]
            difficulty_metrics[difficulty] = {
                'count': len(diff_metrics),
                'precision@k': np.mean([m['precision@k'] for m in diff_metrics]),
                'recall@k': np.mean([m['recall@k'] for m in diff_metrics]),
                'mrr': np.mean([m['mrr'] for m in diff_metrics]),
                'hit_rate': np.mean([m['hit'] for m in diff_metrics])
            }
        
        return {
            'k': k,
            'overall': overall_metrics,
            'by_query_type': query_type_metrics,
            'by_difficulty': difficulty_metrics,
            'detailed_results': all_metrics
        }
    
    def run_comprehensive_evaluation(self):
        """Run evaluation across multiple k values"""
        print("🧪 COMPREHENSIVE RAG EVALUATION (LEGAL OPTIMIZED)")
        print("=" * 60)
        
        queries = self.load_evaluation_queries()
        
        self.results = {
            'evaluation_parameters': {
                'total_queries': len(queries),
                'k_values': K_VALUES,
                'query_types': list(set(q['query_type'] for q in queries)),
                'difficulty_levels': list(set(q['difficulty'] for q in queries)),
                'model': 'multi-qa-MiniLM-L6-cos-v1 (Legal Optimized)'
            },
            'results_by_k': {}
        }
        
        # Evaluate at different k values
        for k in K_VALUES:
            k_results = self.evaluate_at_k(k, queries)
            self.results['results_by_k'][f'k_{k}'] = k_results
        
        # Save results
        self.save_results()
        
        # Generate report
        self.generate_evaluation_report()
        
        return self.results
    
    def save_results(self):
        """Save evaluation results"""
        with open(EVAL_RESULTS_FILE, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)
        print(f"💾 Evaluation results saved to {EVAL_RESULTS_FILE}")
    
    def generate_evaluation_report(self):
        """Generate comprehensive evaluation report"""
        print("\n" + "="*60)
        print("📊 COMPREHENSIVE RAG EVALUATION REPORT")
        print("="*60)
        
        params = self.results['evaluation_parameters']
        print(f"\n📈 EVALUATION PARAMETERS:")
        print(f"   Total Queries: {params['total_queries']}")
        print(f"   K Values: {params['k_values']}")
        print(f"   Model: {params['model']}")
        print(f"   Query Types: {', '.join(params['query_types'])}")
        
        print(f"\n🎯 OVERALL RESULTS ACROSS K VALUES:")
        for k in K_VALUES:
            k_results = self.results['results_by_k'][f'k_{k}']['overall']
            print(f"   k={k:<2} | Precision: {k_results['precision@k']:.3f} | "
                  f"Recall: {k_results['recall@k']:.3f} | MRR: {k_results['mrr']:.3f} | "
                  f"Hit Rate: {k_results['hit_rate']:.3f}")
        
        # Detailed analysis for k=5
        k5_results = self.results['results_by_k']['k_5']
        print(f"\n🔍 DETAILED ANALYSIS (k=5):")
        
        print(f"\n   BY QUERY TYPE:")
        for q_type, metrics in k5_results['by_query_type'].items():
            print(f"     {q_type:<15} | Precision: {metrics['precision@k']:.3f} | "
                  f"Recall: {metrics['recall@k']:.3f} | Hit Rate: {metrics['hit_rate']:.3f}")
        
        print(f"\n   BY DIFFICULTY:")
        for difficulty, metrics in k5_results['by_difficulty'].items():
            print(f"     {difficulty:<8} | Precision: {metrics['precision@k']:.3f} | "
                  f"Recall: {metrics['recall@k']:.3f} | Hit Rate: {metrics['hit_rate']:.3f}")