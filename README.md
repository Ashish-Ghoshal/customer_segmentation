# Customer Segmentation using Unsupervised Learning

## Table of Contents
* [Project Overview](#project-overview)
* [Features and Functionality](#features-and-functionality)
* [Technologies and Libraries Used](#technologies-and-libraries-used)
* [Project Structure](#project-structure)
* [Setup and Execution](#setup-and-execution)
  * [1. Clone the Repository](#1-clone-the-repository)
  * [2. Create a Conda Environment](#2-create-a-conda-environment)
  * [3. Install Dependencies](#3-install-dependencies)
  * [4. Download the Dataset](#4-download-the-dataset)
  * [5. Run the Project](#5-run-the-project)
* [Interpreting Results](#interpreting-results)
  * [Key Customer Segmentation Insights from K-Means (K=4)](#key-customer-segmentation-insights-from-k-means-k4)
* [Future Enhancements](#future-enhancements)
* [Contributing](#contributing)
* [License](#license)

## Project Overview

This project focuses on performing customer segmentation using unsupervised machine learning techniques. By analyzing transactional data, we aim to identify distinct customer groups based on their purchasing behavior. This segmentation can provide valuable insights for targeted marketing strategies, personalized customer experiences, and improved business decision-making.

The core methodology involves RFM (Recency, Frequency, Monetary) analysis, followed by the application and evaluation of various clustering algorithms such as K-Means, DBSCAN, and Gaussian Mixture Models (GMM).

## Features and Functionality

*   **Data Ingestion & Cleaning**: Robust loading and preprocessing of raw transactional data, including handling missing values and outlier detection.
    
*   **RFM Feature Engineering**: Transformation of raw transaction logs into meaningful Recency, Frequency, and Monetary features for each customer.
    
*   **Optimal Cluster Determination**: Utilization of techniques like the Elbow Method and Silhouette Score to identify the most appropriate number of clusters.
    
*   **Multiple Clustering Algorithms**: Implementation and evaluation of K-Means, DBSCAN, and GMM to explore different segmentation approaches.
    
*   **Comprehensive Evaluation Metrics**: Assessment of clustering quality using intrinsic metrics such as Silhouette Score, Davies-Bouldin Index, and Calinski-Harabasz Index.
    
*   **Cluster Profiling & Visualization**: Detailed analysis and visualization of identified customer segments to understand their unique behavioral characteristics.
    
*   **Modular Code Structure**: Organized Python scripts for data processing, clustering, and evaluation, enhancing readability and maintainability.
    
*   **Persistent Storage**: Automated saving of trained models, raw clustered data, cluster profiles, and plots to structured directories.
    

## Technologies and Libraries Used

*   **Python 3.x**: The primary programming language.
    
*   **Pandas**: For data manipulation and analysis.
    
*   **NumPy**: For numerical operations.
    
*   **Scikit-learn**: For implementing clustering algorithms and preprocessing techniques.
    
*   **Matplotlib & Seaborn**: For data visualization and plotting cluster results.
    
*   **Yellowbrick**: For visual evaluation of clustering algorithms (e.g., Elbow Method).
    
*   **`openpyxl`**: For reading Excel `.xlsx` files.
    
*   **`pickle`**: For serializing and deserializing Python objects (saving/loading models).
    
*   **`json`**: For handling JSON data for structured results.
    

## Project Structure

    customer_segmentation/
    ├── src/
    │   ├── __init__.py
    │   ├── config.py
    │   ├── data_processing.py
    │   └── clustering_analysis.py
    ├── data/
    │   └── online_retail_II.xlsx
    ├── models/
    │   └── (trained clustering models will be saved here)
    ├── results/
    │   ├── clusters_csv/
    │   │   └── (CSV files with cluster assignments will be saved here)
    │   ├── plots/
    │   │   └── (PNG image files of plots will be saved here)
    │   └── clustering_evaluation_results_v1.json
    │   └── kmeans_cluster_profiles_v1.json
    ├── .gitignore
    ├── main.py
    └── requirements.txt
    └── README.md
    

## Setup and Execution

Follow these steps to set up and run the project locally.

### 1\. Clone the Repository

    git clone https://github.com/Ashish-Ghoshal/customer_segmentation.git
    cd customer_segmentation
    

### 2\. Create a Conda Environment

It is highly recommended to use a Conda environment to manage project dependencies.

    conda create -n customer_segmentation_env python=3.9 # Or your preferred Python version
    conda activate customer_segmentation_env
    

### 3\. Install Dependencies

Install all required libraries using the `requirements.txt` file:

    pip install -r requirements.txt
    

### 4\. Download the Dataset

The project utilizes the **Online Retail II Dataset**. Download the `online_retail_II.xlsx` file from Kaggle: [https://www.kaggle.com/datasets/yasserh/customer-segmentation-dataset/data](https://www.kaggle.com/datasets/yasserh/customer-segmentation-dataset/data "null")

Place the downloaded `online_retail_II.xlsx` file into the `data/` directory of your cloned repository.

### 5\. Run the Project

Execute the main script from the project's root directory:

    python main.py
    

This script will perform data loading, preprocessing, RFM feature engineering, apply various clustering algorithms, evaluate them, save the best models, and store all results (CSV files, JSON, and plots) in their respective `models/` and `results/` directories.

## Interpreting Results

After running `main.py`, navigate to the `results/` directory to view the outputs:

*   **`results/clustering_evaluation_results_v1.json`**: Contains the performance metrics (Silhouette, Davies-Bouldin, Calinski-Harabasz scores) for all tested clustering algorithms (K-Means, DBSCAN, GMM). Analyze these scores to identify the statistically best-performing model for your specific dataset.
    
    *   **Silhouette Score**: Higher is better (range -1 to +1).
        
    *   **Davies-Bouldin Index**: Lower is better (minimum 0).
        
    *   **Calinski-Harabasz Index**: Higher is better.
        
*   **`results/kmeans_cluster_profiles_v1.json`**: Provides the average Recency, Frequency, and Monetary values for each K-Means cluster. This allows for qualitative interpretation and naming of customer segments.
    
*   **`results/clusters_csv/`**: Contains CSV files with customer IDs and their assigned cluster labels from each applied algorithm.
    
*   **`results/plots/`**: Houses various plots generated during EDA, optimal K determination, and cluster visualization, offering visual insights into the data and segmentation.
    

The console output from `main.py` will also explicitly indicate the overall best-performing model based on the Silhouette Score and its corresponding evaluation metrics.

### Key Customer Segmentation Insights from K-Means (K=4)

The K-Means model, identified as the best-performing, effectively segments customers into four distinct groups based on their RFM behavior. Understanding these segments is crucial for tailoring business strategies:

*   **Cluster 3: "Champions" 🏆**
    
    *   **Profile**: Very low Recency (most recent purchases), very high Frequency (most frequent buyers), and very high Monetary (highest spenders).
        
    *   **Actionable Insight**: These are your **most valuable customers**. Focus on fostering extreme loyalty through exclusive offers, early access to new products, and referral programs. Nurture them as brand advocates.
        
*   **Cluster 0: "Loyal Customers" 🌟**
    
    *   **Profile**: Relatively low Recency (recent purchases), moderate-to-high Frequency (regular buyers), and high Monetary (significant spenders).
        
    *   **Actionable Insight**: A strong, consistent customer base. Engage them with personalized communications, cross-selling of complementary products, and strategies to encourage them towards "Champion" status.
        
*   **Cluster 2: "New/Potentially At-Risk Customers" 📈**
    
    *   **Profile**: Moderate Recency (some time since last purchase), low Frequency (infrequent buyers), and low Monetary (low spenders).
        
    *   **Actionable Insight**: This segment may include recent one-time buyers or customers whose engagement is decreasing. Implement targeted re-engagement campaigns, provide relevant product recommendations, or conduct surveys to understand and address their evolving needs before they churn.
        
*   **Cluster 1: "Laggards/Churned" 📉**
    
    *   **Profile**: Very high Recency (long time since last purchase), very low Frequency (very infrequent buyers), and very low Monetary (minimal spending).
        
    *   **Actionable Insight**: Customers in this segment are likely inactive or have churned. Re-engagement efforts should be highly cost-effective, such as win-back promotions or limited-time offers, with an understanding that the return on investment may be lower.
        

These insights empower businesses to develop highly targeted and effective strategies for each customer segment, optimizing resource allocation and maximizing customer lifetime value.

## Future Enhancements

*   **Hyperparameter Optimization**: Implement more sophisticated hyperparameter tuning techniques (e.g., GridSearchCV, RandomizedSearchCV) for DBSCAN and GMM to systematically explore their parameter spaces for optimal performance.
    
*   **Advanced Outlier Detection**: Incorporate more robust outlier detection methods (e.g., Isolation Forest, Local Outlier Factor) during preprocessing to improve clustering quality.
    
*   **Alternative Segmentation Techniques**: Explore other unsupervised learning algorithms, such as Hierarchical Clustering or Self-Organizing Maps (SOMs), for different perspectives on customer grouping.
    
*   **Time-Series Segmentation**: If transactional data spans multiple periods, consider adapting the RFM model or exploring time-series clustering techniques to capture evolving customer behavior.
    
*   **Deployment**: Develop a simple API endpoint (e.g., using Flask or FastAPI) to allow new customer data to be segmented in real-time using the trained model.
    
*   **Interactive Visualization**: Integrate interactive dashboards (e.g., using Plotly Dash or Streamlit) to enable dynamic exploration of customer segments.
    
*   **A/B Testing Integration**: Design experiments to test the effectiveness of targeted marketing campaigns derived from these segments.
    

## Contributing

Contributions are welcome! Please feel free to open issues or submit pull requests.

## License

This project is licensed under the MIT License - see the `LICENSE` file for details.