
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf

from sklearn.covariance import GraphicalLassoCV
from sklearn.cluster import AffinityPropagation

root = Path(__file__).resolve().parent

# Company symbols and names
companies = {
    "AAPL": "Apple",
    "MSFT": "Microsoft",
    "IBM": "IBM",
    "INTC": "Intel",
    "AMD": "AMD",
    "NVDA": "NVIDIA",
    "AMZN": "Amazon",
    "WMT": "Walmart",
    "COST": "Costco",
    "KO": "Coca-Cola",
    "PEP": "PepsiCo",
    "MCD": "McDonald's",
    "JPM": "JPMorgan Chase",
    "BAC": "Bank of America",
    "GS": "Goldman Sachs",
    "XOM": "Exxon Mobil",
    "CVX": "Chevron",
    "COP": "ConocoPhillips",
    "F": "Ford",
    "TM": "Toyota"
}

# Save company mapping
with open(root / "company_symbol_mapping.json",
          "w", encoding="utf-8") as file:
    json.dump(companies, file, indent=4)

# Download historical stock prices
print("Downloading historical stock prices...")

data = yf.download(
    list(companies.keys()),
    start="2003-07-03",
    end="2007-05-05",
    auto_adjust=False,
    progress=False,
    group_by="column"
)

if data.empty:
    raise RuntimeError("Stock data download failed")

# Calculate daily close-open differences
variation = data["Close"] - data["Open"]

# Remove incomplete data
variation = variation.dropna(axis=1, how="all")
variation = variation.dropna()
variation = variation.loc[:, variation.std() > 0]

if variation.shape[1] < 2 or len(variation) < 20:
    raise RuntimeError("Not enough historical data")

# Save historical data
variation.to_csv(root / "stock_variations.csv")

symbols = variation.columns.to_numpy()

# Normalize features
X = variation.to_numpy()
X = X / X.std(axis=0)

# Estimate covariance matrix
edge_model = GraphicalLassoCV()
edge_model.fit(X)

# Apply Affinity Propagation
model = AffinityPropagation(
    affinity="precomputed",
    damping=0.8,
    max_iter=1000,
    random_state=42
)

labels = model.fit_predict(edge_model.covariance_)

if np.any(labels < 0):
    raise RuntimeError("Clustering did not converge")

num_clusters = len(np.unique(labels))

# Display results
print("\nLab 07 - Task 2.4")
print("Affinity Propagation")
print("Student: Gubarenko K.I., KN-23-1")
print("Trading days:", len(X))
print("Number of companies:", len(symbols))
print("Number of clusters:", num_clusters)

print("\nStock market clusters:")

for i in range(num_clusters):
    members = symbols[labels == i]
    names = [companies[s] for s in members]

    print(f"Cluster {i + 1}:")
    print(", ".join(names))

# Sort companies by cluster
order = np.argsort(labels)
matrix = edge_model.covariance_[np.ix_(order, order)]
sorted_symbols = symbols[order]

# Visualize the covariance matrix
plt.figure(figsize=(10, 8))
plt.imshow(matrix, cmap="coolwarm")
plt.colorbar(label="Covariance")
plt.xticks(
    range(len(symbols)),
    sorted_symbols,
    rotation=90
)
plt.yticks(range(len(symbols)), sorted_symbols)
plt.title("Stock market - Affinity Propagation")
plt.tight_layout()
plt.savefig(root / "task4_covariance.png", dpi=180)

# Visualize cluster sizes
counts = np.bincount(labels)

plt.figure(figsize=(8, 5))
bars = plt.bar(
    range(1, num_clusters + 1),
    counts
)
plt.bar_label(bars)
plt.xlabel("Cluster")
plt.ylabel("Number of companies")
plt.title("Stock market cluster sizes")
plt.xticks(range(1, num_clusters + 1))
plt.tight_layout()
plt.savefig(root / "task4_clusters.png", dpi=180)

plt.show()
