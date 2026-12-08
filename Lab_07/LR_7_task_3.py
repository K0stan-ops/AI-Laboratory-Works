
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from sklearn.cluster import MeanShift, estimate_bandwidth
from sklearn.metrics import silhouette_score

# Load the input dataset
root = Path(__file__).resolve().parent
X = np.loadtxt(
    root / "data_clustering.txt",
    delimiter=","
)

# Estimate the bandwidth
bandwidth = estimate_bandwidth(
    X,
    quantile=0.1,
    n_samples=len(X)
)

# Create and train the Mean Shift model
model = MeanShift(
    bandwidth=bandwidth,
    bin_seeding=True
)

model.fit(X)

# Extract cluster labels and centers
labels = model.labels_
centers = model.cluster_centers_
num_clusters = len(np.unique(labels))

# Display clustering results
print("Lab 07 - Task 2.3 - Mean Shift")
print("Student: Gubarenko K.I., KN-23-1")
print("Total samples:", len(X))
print("Bandwidth:", round(bandwidth, 6))
print("Number of clusters:", num_clusters)

if 1 < num_clusters < len(X):
    print("Silhouette score:",
          round(silhouette_score(X, labels), 4))

print("\nCluster centers:")

for i, center in enumerate(centers):
    print(f"Cluster {i + 1}: {center}")
    print("Samples:", np.sum(labels == i))

# Visualize the clusters
plt.figure(figsize=(9, 7))

for i in range(num_clusters):
    points = X[labels == i]

    plt.scatter(
        points[:, 0],
        points[:, 1],
        edgecolors="black",
        s=45,
        label=f"Cluster {i + 1}"
    )

# Display the cluster centers
plt.scatter(
    centers[:, 0],
    centers[:, 1],
    marker="X",
    c="red",
    edgecolors="black",
    s=220,
    label="Cluster centers"
)

plt.title("Task 2.3 - Mean Shift clustering")
plt.xlabel("X1")
plt.ylabel("X2")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

# Save the graph
plt.savefig(root / "task3_mean_shift.png", dpi=180)

plt.show()
