
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.utils import shuffle
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import AdaBoostRegressor
from sklearn.metrics import mean_squared_error, explained_variance_score

# Load housing dataset
data = fetch_california_housing()
X, y = shuffle(data.data, data.target, random_state=7)

# Split dataset
num_training = int(0.8 * len(X))

X_train = X[:num_training]
y_train = y[:num_training]
X_test = X[num_training:]
y_test = y[num_training:]

# Train AdaBoost regressor
model = AdaBoostRegressor(
    DecisionTreeRegressor(max_depth=4),
    n_estimators=400,
    random_state=7
)

model.fit(X_train, y_train)
predictions = model.predict(X_test)

# Evaluate model
print("Task 2.4 - AdaBoost feature importance")
print("Training samples:", len(X_train))
print("Test samples:", len(X_test))
print("MSE:", round(mean_squared_error(y_test, predictions), 4))
print("Explained variance:", round(
    explained_variance_score(y_test, predictions), 4
))

# Calculate relative feature importance
importance = model.feature_importances_
importance = 100.0 * importance / importance.max()

indices = np.argsort(importance)[::-1]
names = np.array(data.feature_names)[indices]

print("\nRelative feature importance:")

for index in indices:
    print(f"{data.feature_names[index]}: {importance[index]:.2f}%")

# Plot feature importance
plt.figure(figsize=(10, 6))
plt.bar(range(len(indices)), importance[indices])
plt.xticks(range(len(indices)), names, rotation=35)
plt.ylabel("Relative importance (%)")
plt.title("AdaBoost - Relative feature importance")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("task4_feature_importance.png", dpi=180)
plt.show()
