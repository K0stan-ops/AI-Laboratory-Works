
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report

# Load the dataset
root = Path(__file__).resolve().parent
data = np.loadtxt(root / "data_random_forests.txt", delimiter=",")
X = data[:, :-1]
y = data[:, -1].astype(int)

# Split training and test datasets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=5
)

# Define the parameter grid
parameter_grid = [
    {"n_estimators": [100], "max_depth": [2, 4, 7, 12]},
    {"max_depth": [4], "n_estimators": [25, 50, 100, 250]}
]

# Optimize precision and recall separately
for metric in ["precision_weighted", "recall_weighted"]:
    print("\n" + "=" * 55)
    print("Task 2.3 - Grid Search")
    print("Optimizing:", metric)

    model = ExtraTreesClassifier(random_state=0)
    search = GridSearchCV(
        model,
        parameter_grid,
        cv=5,
        scoring=metric,
        n_jobs=-1
    )

    search.fit(X_train, y_train)

    # Display all parameter combinations
    for mean, std, params in zip(
        search.cv_results_["mean_test_score"],
        search.cv_results_["std_test_score"],
        search.cv_results_["params"]
    ):
        print(f"{mean:.4f} (+/- {std:.4f}): {params}")

    print("\nBest parameters:", search.best_params_)
    print("Best CV score:", round(search.best_score_, 4))

    # Evaluate the optimized model
    predictions = search.predict(X_test)
    print("\nClassification report:")
    print(classification_report(
        y_test, predictions, zero_division=0
    ))
