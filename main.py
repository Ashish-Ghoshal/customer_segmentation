"""
main.py

This is the main entry point for the customer segmentation project. It orchestrates
the execution of data processing, RFM feature engineering, optimal K determination,
clustering model application, evaluation, and saving of all results and trained models.
"""

import os
import sys

# Add the src directory to the Python path to allow importing modules
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

from src.config import create_directories
from src.data_processing import load_and_clean_data, feature_engineer_and_scale
from src.clustering_analysis import determine_optimal_k, apply_kmeans_and_visualize, evaluate_multiple_algorithms

def run_segmentation_pipeline():
    """
    Executes the end-to-end customer segmentation pipeline.
    """
    print("Starting customer segmentation pipeline...")

    # 1. Ensure all necessary directories exist
    create_directories()

    # 2. Load and clean data
    try:
        df = load_and_clean_data()
    except Exception as e:
        print(f"Pipeline stopped due to error during data loading/cleaning: {e}")
        return

    # 3. Feature Engineer RFM and Scale Data
    rfm_df, scaled_rfm_df, scaler = feature_engineer_and_scale(df)

    # 4. Determine Optimal K for K-Means
    optimal_k = determine_optimal_k(scaled_rfm_df)

    # 5. Apply K-Means Clustering and Visualize
    kmeans_model = apply_kmeans_and_visualize(rfm_df.copy(), scaled_rfm_df, optimal_k) # Use .copy() to avoid modifying original rfm_df

    # 6. Evaluate Multiple Algorithms and Save Models/Results
    evaluate_multiple_algorithms(rfm_df.copy(), scaled_rfm_df, optimal_k, kmeans_model) # Use .copy()


    print("\nCustomer segmentation pipeline completed successfully!")

if __name__ == "__main__":
    run_segmentation_pipeline()

