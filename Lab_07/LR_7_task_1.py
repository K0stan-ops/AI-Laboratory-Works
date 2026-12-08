
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Load input data
root = Path(__file__).resolve().parent
X = np.loadtxt(
    root / "data_clustering.txt",
    delimiter=","
)

# Set the number of clusters
num_clusters = 5

# Visualize original data
plt.figure(figsize=(8, 6))
plt.scatter(
    X[:, 0], X[:, 1],
    facecolors="none",
    edgecolors="black",
    s=40
)

plt.title("Task 2.1 - Input data")
plt.xlabel("X1")
plt.ylabel("X2")
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig(root / "task1_input.png", dpi=180)

# Create and train K-Means
kmeans = KMeans(
    init="k-means++",
    n_clusters=num_clusters,
    n_init=10,
    random_state=42
)

kmeans.fit(X)

# Get cluster labels and centers
labels = kmeans.labels_
centers = kmeans.cluster_centers_

# Calculate clustering quality
print("Lab 07 - Task 2.1 - K-Means")
print("Student: Gubarenko K.I., KN-23-1")
print("Total samples:", len(X))
print("Number of clusters:", num_clusters)
print("Inertia:", round(kmeans.inertia_, 4))
print("Silhouette score:", round(
    silhouette_score(X, labels), 4
))

print("\nCluster centers:")

for i, center in enumerate(centers):
    count = np.sum(labels == i)
    print(f"Cluster {i + 1}: {center}")
    print(f"Samples: {count}")

# Create a grid for cluster boundaries
step_size = 0.01

x_min = X[:, 0].min() - 1
x_max = X[:, 0].max() + 1
y_min = X[:, 1].min() - 1
y_max = X[:, 1].max() + 1

xx, yy = np.meshgrid(
    np.arange(x_min, x_max, step_size),
    np.arange(y_min, y_max, step_size)
)

# Predict cluster labels on the grid
grid = np.c_[xx.ravel(), yy.ravel()]
output = kmeans.predict(grid)
output = output.reshape(xx.shape)

# Visualize cluster boundaries
plt.figure(figsize=(8, 6))

plt.contourf(
    xx, yy, output,
    cmap="Paired",
    alpha=0.5
)

plt.scatter(
    X[:, 0], X[:, 1],
    c=labels,
    cmap="viridis",
    edgecolors="black",
    s=40
)

# Display cluster centers
plt.scatter(
    centers[:, 0], centers[:, 1],
    marker="X",
    c="red",
    edgecolors="black",
    s=220,
    label="Cluster centers"
)

plt.title("Task 2.1 - K-Means cluster boundaries")
plt.xlabel("X1")
plt.ylabel("X2")
plt.legend()
plt.tight_layout()
plt.savefig(root / "task1_clusters.png", dpi=180)

plt.show()
