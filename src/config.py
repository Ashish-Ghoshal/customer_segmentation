"""
src/config.py

This module centralizes configuration settings for the customer segmentation project,
including file paths for data, models, and results. Centralizing these paths
ensures consistency across different scripts and simplifies management.
"""

import os

# Define the base project directory. This assumes the script is run from the project root.
# For local execution, '.' refers to the current directory.
# For Google Colab, this would be adjusted to '/content/drive/MyDrive/elevate_proj/task_X'
# For GitHub version, it's relative to the cloned repo's root.
BASE_DIR = os.path.dirname(os.path.abspath(__file__)) # Gets the directory of the current file (src)
PROJECT_ROOT = os.path.dirname(BASE_DIR) # Navigates up to the project root

# Define paths for data, models, and results directories
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results')
CLUSTERS_CSV_DIR = os.path.join(RESULTS_DIR, 'clusters_csv')
PLOTS_DIR = os.path.join(RESULTS_DIR, 'plots')

# Define specific file paths
RAW_DATA_PATH = os.path.join(DATA_DIR, 'online_retail_II.xlsx')
KMEANS_PROFILES_PATH = os.path.join(RESULTS_DIR, 'kmeans_cluster_profiles_v1.json')
EVALUATION_RESULTS_PATH = os.path.join(RESULTS_DIR, 'clustering_evaluation_results_v1.json')
RFM_KMEANS_CLUSTERS_CSV = os.path.join(CLUSTERS_CSV_DIR, 'rfm_kmeans_clusters_v1.csv')
RFM_DBSCAN_CLUSTERS_CSV = os.path.join(CLUSTERS_CSV_DIR, 'rfm_dbscan_clusters_v1.csv')
RFM_GMM_CLUSTERS_CSV = os.path.join(CLUSTERS_CSV_DIR, 'rfm_gmm_clusters_v1.csv')

# Plot file paths
EDA_QUANTITY_PLOT = os.path.join(PLOTS_DIR, 'eda_quantity_distribution.png')
EDA_UNITPRICE_PLOT = os.path.join(PLOTS_DIR, 'eda_unitprice_distribution.png')
ELBOW_INERTIA_PLOT = os.path.join(PLOTS_DIR, 'elbow_method_inertia.png')
YELLOWBRICK_ELBOW_PLOT = os.path.join(PLOTS_DIR, 'yellowbrick_kelbow_visualizer.png')
SILHOUETTE_SCORE_PLOT = os.path.join(PLOTS_DIR, 'silhouette_score_optimal_k.png')
KMEANS_CLUSTERS_PLOT = os.path.join(PLOTS_DIR, 'kmeans_clusters_recency_frequency_monetary.png')
DBSCAN_CLUSTERS_PLOT = os.path.join(PLOTS_DIR, 'dbscan_clusters_recency_frequency.png')
GMM_CLUSTERS_PLOT = os.path.join(PLOTS_DIR, 'gmm_clusters_recency_frequency.png')

# Model file paths (placeholders, actual names will include K/params)
KMEANS_MODEL_PREFIX = os.path.join(MODELS_DIR, 'kmeans_model_k')
DBSCAN_MODEL_PREFIX = os.path.join(MODELS_DIR, 'dbscan_model_eps')
GMM_MODEL_PREFIX = os.path.join(MODELS_DIR, 'gmm_model_k')


def create_directories():
    """
    Creates necessary project directories if they do not already exist.
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(CLUSTERS_CSV_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)
    print("All necessary directories ensured to exist.")

