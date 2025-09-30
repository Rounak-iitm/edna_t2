import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.cluster import HDBSCAN # Import HDBSCAN

# Load data (assume uploaded or pre-loaded)
X_scaled = np.loadtxt("18S_fungal_features_clustered_final.csv", delimiter=",")
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
clusters = HDBSCAN(min_cluster_size=10, min_samples=5).fit_predict(X_scaled)  # Reuse clustering
cluster_taxa = {i: f"Taxa_{i}" for i in np.unique(clusters) if i != -1}  # Placeholder taxa

st.title("Deep Sea eDNA Biodiversity Dashboard")
st.write("Visualize and explore 18S fungal sequence clusters with taxonomy.")

# Visualization
fig, ax = plt.subplots(figsize=(12, 8))
scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=clusters, cmap='viridis', alpha=0.6)
ax.set_title('18S Fungal Sequence Clusters (PCA Reduced)')
ax.set_xlabel('Principal Component 1')
ax.set_ylabel('Principal Component 2')
for cluster_id, taxa in cluster_taxa.items():
    centroid = np.mean(X_pca[clusters == cluster_id], axis=0)
    ax.annotate(f'Cluster {cluster_id}\n{taxa}', centroid, xytext=(5, 5),
                textcoords='offset points', fontsize=8)
st.pyplot(fig)

# Interactive selection
cluster_id = st.selectbox("Select Cluster to Highlight", [i for i in np.unique(clusters) if i != -1])
fig2, ax2 = plt.subplots(figsize=(12, 8))
scatter2 = ax2.scatter(X_pca[:, 0], X_pca[:, 1], c=clusters, cmap='viridis', alpha=0.3)
ax2.scatter(X_pca[clusters == cluster_id, 0], X_pca[clusters == cluster_id, 1], c='red', label=f'Cluster {cluster_id}')
ax2.set_title(f'Highlighting Cluster {cluster_id}')
ax2.set_xlabel('Principal Component 1')
ax2.set_ylabel('Principal Component 2')
ax2.legend()
st.pyplot(fig2)
