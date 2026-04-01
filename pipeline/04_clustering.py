import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import joblib
import os
import sys

# Add parent directory to sys.path to import path_utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from path_utils import SCALED_DATA_PATH, KMEANS_MODEL_PATH, OUTPUTS_DIR

def run_clustering():
    print("Starting clustering analysis...")
    
    # Load preprocessed data
    if not os.path.exists(SCALED_DATA_PATH):
        print(f"Error: Scaled data not found at {SCALED_DATA_PATH}. Run 03_preprocessing.py first.")
        return

    data_dict = joblib.load(SCALED_DATA_PATH)
    X = data_dict['rfm_scaled']
    print(f"Loaded scaled data with shape: {X.shape}")

    # 1. Elbow Method & Silhouette Analysis
    range_n_clusters = [2, 3, 4, 5, 6, 7, 8, 9, 10]
    inertias = []
    silhouette_avg = []

    for k in range_n_clusters:
        kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42)
        kmeans.fit(X)
        inertias.append(kmeans.inertia_)
        
        cluster_labels = kmeans.labels_
        silhouette_avg.append(silhouette_score(X, cluster_labels))
        print(f"k={k} completed. Silhouette Score: {silhouette_avg[-1]:.4f}")

    # Plot Elbow Curve
    plt.figure(figsize=(10, 6))
    plt.plot(range_n_clusters, inertias, 'bx-')
    plt.xlabel('Number of clusters (k)')
    plt.ylabel('Inertia (WCSS)')
    plt.title('Elbow Method for Optimal k')
    plt.savefig(os.path.join(OUTPUTS_DIR, "elbow_curve.png"))
    plt.close()

    # Plot Silhouette Scores
    plt.figure(figsize=(10, 6))
    plt.plot(range_n_clusters, silhouette_avg, 'ro-')
    plt.xlabel('Number of clusters (k)')
    plt.ylabel('Silhouette Score')
    plt.title('Silhouette Scores for Optimal k')
    plt.savefig(os.path.join(OUTPUTS_DIR, "silhouette_scores.png"))
    plt.close()

    # 2. Choose optimal k (Finding the max silhouette score as a default)
    optimal_k = range_n_clusters[silhouette_avg.index(max(silhouette_avg))]
    # Note: Sometimes elbow is better, but Silhouette is a good quantitative metric.
    # Instruction says k=4 to 6 is typical. Let's pick 4 if it's reasonable or the max.
    print(f"Recommended optimal k based on max Silhouette Score: {optimal_k}")
    
    # Let's use k=4 for a balanced profile as per typical RFM results
    final_k = 4
    print(f"Training final K-Means model with k={final_k}...")
    final_kmeans = KMeans(n_clusters=final_k, init='k-means++', random_state=42)
    final_kmeans.fit(X)

    # Save the model
    joblib.dump(final_kmeans, KMEANS_MODEL_PATH)
    print(f"Final model saved to {KMEANS_MODEL_PATH}")

if __name__ == "__main__":
    run_clustering()
