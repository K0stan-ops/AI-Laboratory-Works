
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
from sklearn.metrics import (
    pairwise_distances_argmin,
    silhouette_score,
    adjusted_rand_score
)

root = Path(__file__).resolve().parent

# Load the Iris dataset
iris = load_iris()
X = iris.data
y = iris.target

# Train the K-Means model
kmeans = KMeans(
    n_clusters=3,
    init="k-means++",
    n_init=10,
    random_state=0
)

labels = kmeans.fit_predict(X)
centers = kmeans.cluster_centers_

# Display clustering results
print("Lab 07 - Task 2.2 - Iris clustering")
print("Total samples:", len(X))
print("Number of features:", X.shape[1])
print("Number of clusters:", 3)
print("Inertia:", round(kmeans.inertia_, 4))
print("Silhouette score:",
      round(silhouette_score(X, labels), 4))
print("Adjusted Rand Index:",
      round(adjusted_rand_score(y, labels), 4))

print("\nCluster centers:")

for i, center in enumerate(centers):
    print(f"Cluster {i + 1}: {center}")
    print("Samples:", np.sum(labels == i))

# Custom implementation of K-Means
def find_clusters(X, n_clusters, rseed=2):
    rng = np.random.RandomState(rseed)

    # Select initial centers
    indices = rng.permutation(len(X))[:n_clusters]
    centers = X[indices].copy()

    for _ in range(300):

        # Assign points to nearest centers
        labels = pairwise_distances_argmin(X, centers)

        # Recalculate cluster centers
        new_centers = np.array([
            X[labels == i].mean(axis=0)
            if np.any(labels == i)
            else centers[i]
            for i in range(n_clusters)
        ])

        # Check convergence
        if np.allclose(centers, new_centers):
            centers = new_centers
            break

        centers = new_centers

    labels = pairwise_distances_argmin(X, centers)
    return centers, labels

# Compare different initializations
centers2, labels2 = find_clusters(X, 3, rseed=2)
centers0, labels0 = find_clusters(X, 3, rseed=0)

print("\nCustom K-Means, seed 2:")
print("Silhouette:",
      round(silhouette_score(X, labels2), 4))

print("\nCustom K-Means, seed 0:")
print("Silhouette:",
      round(silhouette_score(X, labels0), 4))

# Visualization function
def plot_clusters(labels, centers, title, filename):
    plt.figure(figsize=(8, 6))

    plt.scatter(
        X[:, 0], X[:, 1],
        c=labels,
        cmap="viridis",
        edgecolors="black",
        s=50
    )

    plt.scatter(
        centers[:, 0], centers[:, 1],
        c="red",
        marker="X",
        s=200,
        label="Cluster centers"
    )

    plt.xlabel("Sepal length (cm)")
    plt.ylabel("Sepal width (cm)")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(root / filename, dpi=180)

# Plot all three clustering results
plot_clusters(
    labels, centers,
    "Iris - Scikit-learn K-Means",
    "task2_sklearn.png"
)

plot_clusters(
    labels2, centers2,
    "Iris - Custom K-Means, seed 2",
    "task2_seed2.png"
)

plot_clusters(
    labels0, centers0,
    "Iris - Custom K-Means, seed 0",
    "task2_seed0.png"
)

# Visualize original Iris classes
plt.figure(figsize=(8, 6))

for i, name in enumerate(iris.target_names):
    plt.scatter(
        X[y == i, 0],
        X[y == i, 1],
        label=name,
        edgecolors="black",
        s=50
    )

plt.xlabel("Sepal length (cm)")
plt.ylabel("Sepal width (cm)")
plt.title("Iris - Original classes")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig(root / "task2_original.png", dpi=180)

plt.show()
