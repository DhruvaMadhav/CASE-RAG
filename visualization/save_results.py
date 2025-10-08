# visualization/save_results.py
import json
import shutil
from pathlib import Path
from datetime import datetime

VIS_DIR = Path(__file__).parent
RESULTS_DIR = VIS_DIR / "results"
CHARTS_DIR = VIS_DIR / "charts" 
COMPARISON_DIR = VIS_DIR / "comparison"

def setup_directories():
    """Create visualization directory structure"""
    for directory in [RESULTS_DIR, CHARTS_DIR, COMPARISON_DIR]:
        directory.mkdir(exist_ok=True)
    print("✅ Created visualization directory structure")

def save_current_results():
    """Save the current legal-optimized results from evaluation/evaluation_results_legal_optimized.json"""
    eval_results_path = Path("evaluation/evaluation_results_legal_optimized.json")
    if eval_results_path.exists():
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        new_filename = f"legal_optimized_results_{timestamp}.json"
        shutil.copy2(eval_results_path, RESULTS_DIR / new_filename)
        print(f"✅ Saved LEGAL OPTIMIZED results as: {new_filename}")
        return True
    else:
        print("❌ Legal optimized results not found at: evaluation/evaluation_results_legal_optimized.json")
        return False

def save_old_results_if_available():
    """Save the original model results from evaluation/evaluation_results.json"""
    old_results_path = Path("evaluation/evaluation_results.json")
    if old_results_path.exists():
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        new_filename = f"original_model_results_{timestamp}.json"
        shutil.copy2(old_results_path, RESULTS_DIR / new_filename)
        print(f"✅ Saved ORIGINAL MODEL results as: {new_filename}")
        return True
    else:
        print("❌ Original model results not found at: evaluation/evaluation_results.json")
        print("💡 Please make sure you have the original model results in evaluation/evaluation_results.json")
        return False

def cleanup_old_results():
    """Remove any old result files to avoid confusion"""
    results_files = list(RESULTS_DIR.glob("*.json"))
    for file in results_files:
        file.unlink()
    print("🧹 Cleaned up old result files")

def create_comparison_data():
    """Create comparison data from available results"""
    results_files = list(RESULTS_DIR.glob("*.json"))
    
    print(f"📁 Found {len(results_files)} result files:")
    for file in results_files:
        print(f"   - {file.name}")
    
    if len(results_files) < 2:
        print("❌ Need at least 2 result files for comparison")
        print("💡 Expected: original_model_results_*.json and legal_optimized_results_*.json")
        return None
    
    # Load all results and assign proper names
    all_results = {}
    for result_file in results_files:
        if "original_model" in result_file.name.lower():
            model_name = "Original Model"
        elif "legal_optimized" in result_file.name.lower():
            model_name = "Legal Optimized Model"
        else:
            # Fallback for any other files
            model_name = result_file.stem.replace("_", " ").title()
        
        with open(result_file, 'r') as f:
            all_results[model_name] = json.load(f)
        print(f"📁 Loaded: {model_name} from {result_file.name}")
    
    # Verify we have both models
    model_names = list(all_results.keys())
    has_original = any("original" in name.lower() for name in model_names)
    has_optimized = any("legal" in name.lower() or "optimized" in name.lower() for name in model_names)
    
    if not has_original or not has_optimized:
        print("❌ Could not find both Original and Legal Optimized models")
        print(f"📋 Found: {model_names}")
        return None
    
    # Save comparison data
    comparison_file = COMPARISON_DIR / "model_comparison.json"
    with open(comparison_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"✅ Created comparison data with models: {list(all_results.keys())}")
    
    # Verify the data is different
    print("\n🔍 Verifying model differences...")
    for model_name, data in all_results.items():
        k5_results = data['results_by_k']['k_5']['overall']
        print(f"   {model_name}:")
        print(f"     - Recall@5: {k5_results['recall@k']:.3f}")
        print(f"     - Hit Rate: {k5_results['hit_rate']:.3f}")
    
    return all_results

if __name__ == "__main__":
    setup_directories()
    cleanup_old_results()  # Clean first to avoid duplicates
    save_current_results()
    save_old_results_if_available()
    create_comparison_data()