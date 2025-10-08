# visualization/run_all.py
from save_results import setup_directories, save_current_results, save_old_results_if_available, create_comparison_data, cleanup_old_results
from generate_charts import generate_all_charts
from create_report import generate_comparison_report
import json
from pathlib import Path

def verify_model_differences():
    """Verify that the two models actually have different results"""
    comparison_file = Path(__file__).parent / "comparison" / "model_comparison.json"
    if not comparison_file.exists():
        return True  # Let it proceed to create the file
    
    with open(comparison_file, 'r') as f:
        comparison_data = json.load(f)
    
    if len(comparison_data) < 2:
        return True
    
    models = list(comparison_data.keys())
    model1_recall = comparison_data[models[0]]['results_by_k']['k_5']['overall']['recall@k']
    model2_recall = comparison_data[models[1]]['results_by_k']['k_5']['overall']['recall@k']
    
    # If results are identical, there's likely an issue
    if abs(model1_recall - model2_recall) < 0.001:
        print("⚠️  WARNING: Models have nearly identical results!")
        print("   This might indicate both files contain the same model data.")
        print("   Please verify your evaluation results are from different models.")
        return False
    
    return True

def main():
    print("🚀 GENERATING COMPREHENSIVE VISUALIZATION PACKAGE")
    print("=" * 60)
    
    # Step 1: Setup and save results
    print("\n📁 Step 1: Setting up and saving results...")
    setup_directories()
    cleanup_old_results()  # Clean first to avoid confusion
    
    # Save both models
    optimized_saved = save_current_results()
    original_saved = save_old_results_if_available()
    
    if not optimized_saved or not original_saved:
        print("❌ Could not find both model results")
        print("💡 Please make sure you have:")
        print("   - evaluation/evaluation_results.json (original model)")
        print("   - evaluation/evaluation_results_legal_optimized.json (legal optimized model)")
        return
    
    # Step 2: Create comparison data
    print("\n📊 Step 2: Creating comparison data...")
    comparison_data = create_comparison_data()
    
    if not comparison_data:
        print("❌ Failed to create comparison data")
        return
    
    # Step 3: Verify models are different
    print("\n🔍 Step 3: Verifying model differences...")
    if not verify_model_differences():
        print("❌ Models appear to be identical. Stopping visualization.")
        return
    
    # Step 4: Generate charts
    print("\n📈 Step 3: Generating charts...")
    generate_all_charts()
    
    # Step 5: Create report
    print("\n📋 Step 4: Creating comparison report...")
    generate_comparison_report()
    
    print("\n🎉 VISUALIZATION PACKAGE COMPLETE!")
    print("📁 Check the 'visualization' folder for:")
    print("   - results/     : Raw JSON results from both models")
    print("   - charts/      : Comparison charts and graphs")
    print("   - comparison/  : Summary reports and analysis")

if __name__ == "__main__":
    main()