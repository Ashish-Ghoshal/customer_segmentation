"""
src/data_processing.py

This module handles the entire data processing pipeline for the customer segmentation project.
It encompasses data loading, initial exploratory data analysis (EDA), cleaning,
and feature engineering to prepare the data for unsupervised learning algorithms.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from datetime import datetime
import os
import sys

# Add the parent directory to the Python path to allow importing from config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import RAW_DATA_PATH, PLOTS_DIR, create_directories

def load_and_clean_data():
    """
    Loads the Online Retail II dataset, performs initial cleaning, and filters
    out invalid transactions.

    Returns:
        pd.DataFrame: A cleaned DataFrame ready for RFM feature engineering.
    Raises:
        FileNotFoundError: If the specified data file does not exist.
        Exception: For other errors during data loading or processing.
    """
    create_directories() # Ensure directories exist before saving plots

    print(f"Attempting to load dataset from: {RAW_DATA_PATH}")

    try:
        # Load the dataset from the specified Excel file, using the correct sheet name "Online Retail".
        df = pd.read_excel(RAW_DATA_PATH, sheet_name='Online Retail')
        print("Dataset loaded successfully from 'Online Retail' sheet.")

    except FileNotFoundError:
        print(f"Error: The dataset file '{RAW_DATA_PATH}' was not found. Please verify the file exists in the 'data/' directory.")
        raise
    except Exception as e:
        print(f"An unexpected error occurred during dataset loading: {e}")
        raise

    print(f"Initial dataset shape: {df.shape}")

    # Display the initial five rows to verify correct loading.
    print("\nFirst 5 rows of the raw dataset:")
    print(df.head())

    # Print column names to explicitly confirm their exact spelling and case.
    print("\nDataFrame Columns:")
    print(df.columns)

    # Provide a concise summary of the DataFrame, including data types and non-null counts.
    print("\nDataset Information:")
    df.info()

    # Generate descriptive statistics for numerical columns, offering a quick statistical overview.
    print("\nDescriptive Statistics for Numerical Features:")
    print(df.describe())

    # Identify and count missing values across all columns.
    print("\nMissing Values Count (Before Cleaning):")
    print(df.isnull().sum())

    # Handle missing 'CustomerID' entries by dropping corresponding rows, as customer segmentation relies on complete IDs.
    # Missing 'Description' entries are also dropped for overall data cleanliness.
    df.dropna(subset=['CustomerID', 'Description'], inplace=True)
    print("\nMissing values after dropping rows with null CustomerID or Description:")
    print(df.isnull().sum())
    print(f"Dataset shape after handling missing values: {df.shape}")

    # Convert 'CustomerID' to integer type, addressing potential float representation due to initial NaNs.
    df['CustomerID'] = df['CustomerID'].astype(int)

    # Detect and remove duplicate rows to ensure each record is unique.
    initial_duplicates = df.duplicated().sum()
    df.drop_duplicates(inplace=True)
    print(f"\nRemoved {initial_duplicates} duplicate rows. New dataset shape: {df.shape}")

    # Filter out canceled orders, identified by 'C' at the beginning of 'InvoiceNo' numbers.
    df = df[~df['InvoiceNo'].astype(str).str.contains('C', na=False)]
    print(f"Dataset shape after removing canceled orders: {df.shape}")

    # Remove transactional entries with zero or negative quantities or prices, as these represent returns or invalid data.
    df = df[(df['Quantity'] > 0) & (df['UnitPrice'] > 0)]
    print(f"Dataset shape after filtering non-positive quantities/prices: {df.shape}")

    # Convert 'InvoiceDate' column to datetime objects for time-based analysis.
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
    print("\n'InvoiceDate' column successfully converted to datetime objects.")
    df.info()

    # Visualize the distribution of 'Quantity' to understand purchase volume patterns.
    plt.figure(figsize=(10, 6))
    sns.histplot(df['Quantity'], bins=50, kde=True)
    plt.title('Distribution of Quantity per Transaction Item')
    plt.xlabel('Quantity')
    plt.ylabel('Frequency')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'eda_quantity_distribution.png')) # Save plot
    plt.close() # Close the plot to free memory

    # Visualize the distribution of 'UnitPrice' to understand item pricing patterns.
    plt.figure(figsize=(10, 6))
    sns.histplot(df['UnitPrice'], bins=50, kde=True)
    plt.title('Distribution of UnitPrice per Item')
    plt.xlabel('UnitPrice')
    plt.ylabel('Frequency')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'eda_unitprice_distribution.png')) # Save plot
    plt.close() # Close the plot to free memory

    return df

def feature_engineer_and_scale(df):
    """
    Performs RFM (Recency, Frequency, Monetary) feature engineering
    and scales the resulting features using StandardScaler.

    Args:
        df (pd.DataFrame): The cleaned transactional DataFrame.

    Returns:
        tuple: A tuple containing:
            - pd.DataFrame: The RFM DataFrame with original values and CustomerID.
            - pd.DataFrame: The scaled RFM DataFrame (features only).
            - sklearn.preprocessing.StandardScaler: The fitted scaler object.
    """
    print("Initiating RFM feature engineering process...")

    # Calculate 'TotalPrice' for each line item by multiplying 'Quantity' and 'UnitPrice'.
    df['TotalPrice'] = df['Quantity'] * df['UnitPrice']

    # Determine the snapshot date for Recency calculation as one day after the latest invoice date.
    snapshot_date = df['InvoiceDate'].max() + pd.Timedelta(days=1)
    print(f"Calculated snapshot date for RFM analysis: {snapshot_date}")

    # Aggregate data by 'CustomerID' to compute Recency, Frequency, and Monetary values.
    rfm = df.groupby('CustomerID').agg(
        Recency=('InvoiceDate', lambda date: (snapshot_date - date.max()).days),
        Frequency=('InvoiceNo', 'nunique'),
        Monetary=('TotalPrice', 'sum')
    ).reset_index()

    print("\nRFM features successfully calculated:")
    print(rfm.head())
    print(f"Resulting RFM dataset shape: {rfm.shape}")

    # Display descriptive statistics for the newly created RFM features.
    print("\nDescriptive statistics of RFM features (before outlier capping):")
    print(rfm.describe())

    # Implement outlier capping using the Interquartile Range (IQR) method for each RFM feature.
    for col in ['Recency', 'Frequency', 'Monetary']:
        Q1 = rfm[col].quantile(0.25)
        Q3 = rfm[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        rfm[col] = np.where(rfm[col] > upper_bound, upper_bound, rfm[col])
        rfm[col] = np.where(rfm[col] < lower_bound, lower_bound, rfm[col])

    print("\nRFM features after outlier capping:")
    print(rfm.describe())

    # Select only the RFM features for clustering. 'CustomerID' is an identifier and not a feature.
    rfm_data_for_scaling = rfm[['Recency', 'Frequency', 'Monetary']]

    # Apply StandardScaler to normalize the RFM features.
    print("\nScaling RFM features using StandardScaler...")
    scaler = StandardScaler()
    scaled_rfm_data = scaler.fit_transform(rfm_data_for_scaling)
    scaled_rfm_df = pd.DataFrame(scaled_rfm_data, columns=rfm_data_for_scaling.columns)

    print("\nFirst 5 rows of the scaled RFM data:")
    print(scaled_rfm_df.head())
    print("Data preprocessing complete.")

    return rfm, scaled_rfm_df, scaler

