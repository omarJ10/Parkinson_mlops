"""
Main script for Parkinson's Disease Classification Pipeline
Orchestrates the entire workflow from data loading to model evaluation
"""

import argparse
import os
from model_pipeline import (
    setup_r_environment,
    load_data,
    explore_data,
    plot_correlation_heatmap,
    preprocess_data,
    split_features_target,
    engineer_features,
    train_rlt_classifier,
    predict_rlt,
    evaluate_classifier,
    plot_confusion_matrix,
    save_metrics,
    save_pipeline
)


def main(data_path, output_dir="results", explore=True, visualize=True):
    """
    Run the complete Parkinson's classification pipeline
    
    Args:
        data_path: Path to parkinsons.data file
        output_dir: Directory to save results
        explore: Whether to perform exploratory data analysis
        visualize: Whether to generate visualizations
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 60)
    print("PARKINSON'S DISEASE CLASSIFICATION PIPELINE")
    print("=" * 60)
    
    # Step 1: Setup R environment
    print("\n[STEP 1] Setting up R environment...")
    RLT, base, stats = setup_r_environment()
    
    # Step 2: Load data
    print("\n[STEP 2] Loading data...")
    df = load_data(data_path)
    
    # Step 3: Exploratory Data Analysis (optional)
    if explore:
        print("\n[STEP 3] Exploratory Data Analysis...")
        explore_data(df)
        
        if visualize:
            plot_correlation_heatmap(
                df, 
                save_path=os.path.join(output_dir, "correlation_heatmap.png")
            )
    
    # Step 4: Preprocess data
    print("\n[STEP 4] Preprocessing data...")
    df_processed = preprocess_data(df)
    
    # Step 5: Split features and target
    print("\n[STEP 5] Splitting features and target...")
    X, y = split_features_target(df_processed, target_col="status")
    
    # Step 6: Feature engineering
    print("\n[STEP 6] Feature engineering...")
    X_engineered, scaler, poly, pca = engineer_features(X, degree=2, n_components=15)
    
    # Step 7: Train RLT classifier
    print("\n[STEP 7] Training RLT classifier...")
    rlt_model = train_rlt_classifier(
        X_engineered, 
        y,
        ntrees=150,
        nmin=30,
        alpha=0.2,
        muting_percent=0.2,
        protect=3,
        combsplit=3,
        embed_ntrees=10
    )
    
    # Step 8: Make predictions
    print("\n[STEP 8] Making predictions...")
    y_pred = predict_rlt(rlt_model, X_engineered)
    
    # Step 9: Evaluate model
    print("\n[STEP 9] Evaluating model...")
    metrics = evaluate_classifier(y, y_pred)
    
    # Step 10: Save results
    print("\n[STEP 10] Saving results...")
    save_metrics(metrics, os.path.join(output_dir, "metrics.txt"))
    
    # Save pipeline
    print("\n[STEP 11] Saving model pipeline...")
    save_pipeline(rlt_model, scaler, poly, pca, output_dir="models")
    
    if visualize:
        plot_confusion_matrix(
            y, 
            y_pred, 
            save_path=os.path.join(output_dir, "confusion_matrix.png")
        )
    
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE!")
    print(f"Results saved to: {output_dir}")
    print("=" * 60)
    
    return metrics, rlt_model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Parkinson's Disease Classification Pipeline using RLT"
    )
    
    parser.add_argument(
        "--data",
        type=str,
        default="parkinsons.data",
        help="Path to parkinsons.data file (default: parkinsons.data)"
    )
    
    parser.add_argument(
        "--output",
        type=str,
        default="results",
        help="Directory to save results (default: results)"
    )
    
    parser.add_argument(
        "--no-explore",
        action="store_true",
        help="Skip exploratory data analysis"
    )
    
    parser.add_argument(
        "--no-visualize",
        action="store_true",
        help="Skip generating visualizations"
    )
    
    args = parser.parse_args()
    
    # Run pipeline
    main(
        data_path=args.data,
        output_dir=args.output,
        explore=not args.no_explore,
        visualize=not args.no_visualize
    )
