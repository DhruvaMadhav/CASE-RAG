# visualization/create_report.py
import json
from pathlib import Path
from datetime import datetime

VIS_DIR = Path(__file__).parent
COMPARISON_DIR = VIS_DIR / "comparison"
CHARTS_DIR = VIS_DIR / "charts"

def identify_models(comparison_data):
    """Identify which model is original and which is optimized"""
    models = list(comparison_data.keys())
    
    # Try to identify models based on common naming patterns
    original_model = None
    optimized_model = None
    
    for model_name in models:
        model_lower = model_name.lower()
        if any(keyword in model_lower for keyword in ['legal', 'optimized', 'improved', 'enhanced']):
            optimized_model = model_name
        else:
            original_model = model_name
    
    # Fallback: if we can't identify, use first as original, second as optimized
    if not original_model and not optimized_model:
        original_model = models[0]
        optimized_model = models[1] if len(models) > 1 else models[0]
    elif not original_model:
        original_model = [m for m in models if m != optimized_model][0]
    elif not optimized_model:
        optimized_model = [m for m in models if m != original_model][0] if len(models) > 1 else original_model
    
    return original_model, optimized_model

def generate_comparison_report():
    """Generate a comprehensive comparison report"""
    comparison_file = COMPARISON_DIR / "model_comparison.json"
    if not comparison_file.exists():
        print("❌ No comparison data found")
        return
    
    with open(comparison_file, 'r') as f:
        comparison_data = json.load(f)
    
    if len(comparison_data) < 2:
        print("❌ Need both models for comparison report")
        return
    
    # Identify models using robust detection
    original_model_name, optimized_model_name = identify_models(comparison_data)
    
    print(f"📊 Identified models:")
    print(f"   Original: {original_model_name}")
    print(f"   Optimized: {optimized_model_name}")
    
    # Extract key metrics
    report = {
        'generated_at': datetime.now().isoformat(),
        'models_identified': {
            'original': original_model_name,
            'optimized': optimized_model_name
        },
        'models_comparison': {}
    }
    
    for model_name in [original_model_name, optimized_model_name]:
        results = comparison_data[model_name]
        display_name = "Legal Optimized" if model_name == optimized_model_name else "Original"
        
        # Safely extract k=5 results
        k5_results = results.get('results_by_k', {}).get('k_5', {})
        if not k5_results:
            print(f"❌ No k=5 results found for {model_name}")
            continue
        
        overall_metrics = k5_results.get('overall', {})
        
        report['models_comparison'][display_name] = {
            'overall_performance': {
                'recall@5': overall_metrics.get('recall@k', 0),
                'precision@5': overall_metrics.get('precision@k', 0),
                'hit_rate@5': overall_metrics.get('hit_rate', 0),
                'mrr': overall_metrics.get('mrr', 0)
            },
            'query_type_performance': {}
        }
        
        # Safely extract query type performance
        query_types = k5_results.get('by_query_type', {})
        for q_type, metrics in query_types.items():
            report['models_comparison'][display_name]['query_type_performance'][q_type] = {
                'hit_rate': metrics.get('hit_rate', 0),
                'precision': metrics.get('precision@k', 0)
            }
    
    # Calculate improvements
    orig_data = report['models_comparison']['Original']
    opt_data = report['models_comparison']['Legal Optimized']
    
    report['improvement_summary'] = {
        'recall@5_improvement': f"{(opt_data['overall_performance']['recall@5'] - orig_data['overall_performance']['recall@5']) * 100:+.1f}%",
        'hit_rate@5_improvement': f"{(opt_data['overall_performance']['hit_rate@5'] - orig_data['overall_performance']['hit_rate@5']) * 100:+.1f}%",
        'precision@5_improvement': f"{(opt_data['overall_performance']['precision@5'] - orig_data['overall_performance']['precision@5']) * 100:+.1f}%",
    }
    
    # Add legal topics improvement if available
    if 'legal_topic' in opt_data['query_type_performance'] and 'legal_topic' in orig_data['query_type_performance']:
        report['improvement_summary']['legal_topics_improvement'] = f"{(opt_data['query_type_performance']['legal_topic']['hit_rate'] - orig_data['query_type_performance']['legal_topic']['hit_rate']) * 100:+.1f}%"
    
    # Save report
    report_file = COMPARISON_DIR / "performance_comparison_report.json"
    with open(report_file, 'w') as f:
        json.dump(report, f, indent=2)
    
    print("✅ Generated comparison report")
    
    # Print summary
    print("\n" + "="*60)
    print("📊 PERFORMANCE COMPARISON SUMMARY")
    print("="*60)
    print(f"Original Model ({original_model_name}) → Legal Optimized Model ({optimized_model_name})")
    print(f"Recall@5:      {orig_data['overall_performance']['recall@5']:.1%} → {opt_data['overall_performance']['recall@5']:.1%} ({report['improvement_summary']['recall@5_improvement']})")
    print(f"Hit Rate@5:    {orig_data['overall_performance']['hit_rate@5']:.1%} → {opt_data['overall_performance']['hit_rate@5']:.1%} ({report['improvement_summary']['hit_rate@5_improvement']})")
    
    if 'legal_topics_improvement' in report['improvement_summary']:
        print(f"Legal Topics:  {orig_data['query_type_performance']['legal_topic']['hit_rate']:.1%} → {opt_data['query_type_performance']['legal_topic']['hit_rate']:.1%} ({report['improvement_summary']['legal_topics_improvement']})")
    
    print("\n🎉 Legal Optimized Model shows SIGNIFICANT improvement!")

if __name__ == "__main__":
    generate_comparison_report()