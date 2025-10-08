# visualization/generate_charts.py
import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import seaborn as sns

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

VIS_DIR = Path(__file__).parent
RESULTS_DIR = VIS_DIR / "results"
CHARTS_DIR = VIS_DIR / "charts"
COMPARISON_DIR = VIS_DIR / "comparison"

def load_comparison_data():
    """Load comparison data"""
    comparison_file = COMPARISON_DIR / "model_comparison.json"
    if not comparison_file.exists():
        print("❌ No comparison data found. Run save_results.py first.")
        return None
    
    with open(comparison_file, 'r') as f:
        return json.load(f)

def create_overall_performance_chart(comparison_data):
    """Create overall performance comparison chart"""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Legal RAG System: Model Performance Comparison', fontsize=16, fontweight='bold')
    
    k_values = [1, 3, 5, 10]
    metrics = ['recall@k', 'precision@k', 'hit_rate', 'mrr']
    metric_names = ['Recall@K', 'Precision@K', 'Hit Rate@K', 'MRR']
    axes = [ax1, ax2, ax3, ax4]
    
    for model_name, results in comparison_data.items():
        # Extract model name for display
        display_name = "Legal Optimized" if "legal" in model_name.lower() else "Original"
        color = '#2E86AB' if "legal" in model_name.lower() else '#A23B72'
        
        for idx, (metric, metric_name, ax) in enumerate(zip(metrics, metric_names, axes)):
            values = []
            for k in k_values:
                k_key = f'k_{k}'
                if k_key in results.get('results_by_k', {}):
                    value = results['results_by_k'][k_key]['overall'].get(
                        metric if metric != 'hit_rate' else 'hit_rate',
                        results['results_by_k'][k_key]['overall'].get('recall@k', 0)
                    )
                    values.append(value)
                else:
                    values.append(0)
            
            ax.plot(k_values, values, marker='o', linewidth=2.5, 
                   label=display_name, color=color, markersize=8)
            ax.set_title(metric_name, fontsize=12, fontweight='bold')
            ax.set_xlabel('K Value')
            ax.set_ylabel('Score')
            ax.grid(True, alpha=0.3)
            ax.legend()
    
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / 'overall_performance_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ Created overall performance comparison chart")

def create_query_type_comparison(comparison_data):
    """Create query type performance comparison"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('Performance by Query Type (K=5)', fontsize=16, fontweight='bold')
    
    axes = axes.flatten()
    
    # Get query types from the first model
    first_model = list(comparison_data.keys())[0]
    query_types = list(comparison_data[first_model]['results_by_k']['k_5']['by_query_type'].keys())
    
    for idx, query_type in enumerate(query_types[:4]):  # Show first 4 types
        ax = axes[idx]
        
        model_names = []
        hit_rates = []
        colors = []
        
        for model_name, results in comparison_data.items():
            display_name = "Legal Optimized" if "legal" in model_name.lower() else "Original"
            color = '#2E86AB' if "legal" in model_name.lower() else '#A23B72'
            
            if query_type in results['results_by_k']['k_5']['by_query_type']:
                hit_rate = results['results_by_k']['k_5']['by_query_type'][query_type]['hit_rate']
                model_names.append(display_name)
                hit_rates.append(hit_rate)
                colors.append(color)
        
        bars = ax.bar(model_names, hit_rates, color=colors, alpha=0.8, edgecolor='black', linewidth=1.2)
        ax.set_title(f'{query_type.replace("_", " ").title()} Queries', fontweight='bold')
        ax.set_ylabel('Hit Rate')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{height:.1%}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / 'query_type_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ Created query type comparison chart")

def create_improvement_summary(comparison_data):
    """Create improvement summary chart"""
    if len(comparison_data) < 2:
        print("❌ Need both models for improvement summary")
        return
    
    # Identify models
    models = list(comparison_data.keys())
    original_model = None
    optimized_model = None
    
    for model in models:
        if "legal" in model.lower() or "optimized" in model.lower():
            optimized_model = model
        else:
            original_model = model
    
    if not original_model or not optimized_model:
        print("❌ Could not identify original and optimized models")
        return
    
    # Calculate improvements
    metrics = ['recall@k', 'precision@k', 'hit_rate']
    k_values = [1, 3, 5, 10]
    
    improvements = {}
    for metric in metrics:
        improvements[metric] = []
        for k in k_values:
            k_key = f'k_{k}'
            orig_value = comparison_data[original_model]['results_by_k'][k_key]['overall'].get(
                metric if metric != 'hit_rate' else 'hit_rate', 0
            )
            opt_value = comparison_data[optimized_model]['results_by_k'][k_key]['overall'].get(
                metric if metric != 'hit_rate' else 'hit_rate', 0
            )
            improvement = (opt_value - orig_value) * 100  # Percentage points
            improvements[metric].append(improvement)
    
    # Create improvement chart
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(k_values))
    width = 0.25
    
    for i, metric in enumerate(metrics):
        metric_name = metric.replace('_', ' ').title().replace('@k', '@K')
        ax.bar(x + i*width, improvements[metric], width, 
               label=metric_name, alpha=0.8, edgecolor='black')
    
    ax.set_xlabel('K Value')
    ax.set_ylabel('Improvement (Percentage Points)')
    ax.set_title('Performance Improvement: Legal Optimized vs Original Model', 
                fontsize=14, fontweight='bold')
    ax.set_xticks(x + width)
    ax.set_xticklabels([f'K={k}' for k in k_values])
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for i, metric in enumerate(metrics):
        for j, improvement in enumerate(improvements[metric]):
            ax.text(j + i*width, improvement + (1 if improvement >= 0 else -3), 
                   f'{improvement:+.1f}pp', ha='center', va='bottom' if improvement >= 0 else 'top',
                   fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / 'improvement_summary.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ Created improvement summary chart")

def create_performance_radar(comparison_data):
    """Create radar chart for overall performance"""
    if len(comparison_data) < 2:
        return
    
    # Metrics to include in radar chart
    metrics = ['Precision@1', 'Recall@5', 'Hit Rate@5', 'MRR', 'Legal Topics']
    num_vars = len(metrics)
    
    # Calculate angles for radar chart
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]  # Complete the circle
    
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
    
    for model_name, results in comparison_data.items():
        display_name = "Legal Optimized" if "legal" in model_name.lower() else "Original"
        color = '#2E86AB' if "legal" in model_name.lower() else '#A23B72'
        
        values = []
        # Precision@1
        values.append(results['results_by_k']['k_1']['overall'].get('precision@k', 0))
        # Recall@5
        values.append(results['results_by_k']['k_5']['overall'].get('recall@k', 0))
        # Hit Rate@5
        values.append(results['results_by_k']['k_5']['overall'].get('hit_rate', 0))
        # MRR
        values.append(results['results_by_k']['k_5']['overall'].get('mrr', 0))
        # Legal Topics (from query type analysis)
        legal_topics = results['results_by_k']['k_5']['by_query_type'].get('legal_topic', {}).get('hit_rate', 0)
        values.append(legal_topics)
        
        values += values[:1]  # Complete the circle
        
        ax.plot(angles, values, 'o-', linewidth=2, label=display_name, color=color)
        ax.fill(angles, values, alpha=0.1, color=color)
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1)
    ax.set_title('Overall Performance Radar Comparison', size=14, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
    
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / 'performance_radar.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ Created performance radar chart")

def generate_all_charts():
    """Generate all visualization charts"""
    comparison_data = load_comparison_data()
    if not comparison_data:
        return
    
    print("📊 GENERATING VISUALIZATION CHARTS...")
    
    create_overall_performance_chart(comparison_data)
    create_query_type_comparison(comparison_data)
    create_improvement_summary(comparison_data)
    create_performance_radar(comparison_data)
    
    print("🎉 All charts generated successfully!")
    print(f"📁 Charts saved to: {CHARTS_DIR}")

if __name__ == "__main__":
    generate_all_charts()