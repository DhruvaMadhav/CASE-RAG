# evaluation/run_complete_evaluation.py
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).parent

def run_complete_evaluation():
    """Run complete evaluation pipeline for both models"""
    print("🚀 COMPLETE RAG EVALUATION PIPELINE")
    print("=" * 50)
    
    # Step 1: Create ground truth (if needed)
    print("\n📝 Step 1: Setting up ground truth dataset...")
    from create_ground_truth import GroundTruthCreator
    creator = GroundTruthCreator()
    if not (EVAL_DIR / "evaluation_queries.json").exists():
        creator.create_ground_truth_dataset()
    else:
        print("✅ Ground truth dataset already exists")
    
    # Step 2: Evaluate original model
    print("\n🔧 Step 2: Evaluating ORIGINAL model...")
    from create_original_results import evaluate_original_model
    original_results = evaluate_original_model()
    
    # Step 3: Evaluate legal optimized model
    print("\n⚡ Step 3: Evaluating LEGAL OPTIMIZED model...")
    from run_evaluation import main as run_optimized_eval
    optimized_results = run_optimized_eval()
    
    print("\n🎉 COMPLETE EVALUATION PIPELINE FINISHED!")
    print("\n📁 Generated files:")
    print("   - evaluation/evaluation_queries.json (ground truth)")
    print("   - evaluation/evaluation_results.json (original model)")
    print("   - evaluation/evaluation_results_legal_optimized.json (optimized model)")
    print("\n📊 To visualize results, run: python visualization/run_all.py")

if __name__ == "__main__":
    run_complete_evaluation()