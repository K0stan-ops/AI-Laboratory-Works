
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.naive_bayes import BernoulliNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay
)

# Load the original dataset
root = Path(__file__).resolve().parent
df = pd.read_csv(root / "renfe_small.csv")

print("Lab 06 - Task 4")
print("Student: Gubarenko K.I., KN-23-1")
print("Bayesian analysis of railway ticket prices")

print("\nOriginal dataset shape:", df.shape)
print("\nFirst five records:")
print(df.head().to_string(index=False))

# Data preprocessing
features = [
    "origin",
    "destination",
    "train_type",
    "train_class",
    "fare"
]

df["price"] = pd.to_numeric(df["price"], errors="coerce")
df = df.dropna(subset=features + ["price"]).copy()

print("\nSamples after cleaning:", len(df))
print("\nPrice statistics:")
print(df["price"].describe())

# Create price categories
df["price_category"] = pd.cut(
    df["price"],
    bins=[-float("inf"), 40, 80, float("inf")],
    labels=["Low", "Medium", "High"]
)

print("\nPrice category distribution:")
print(df["price_category"].value_counts())

# Split the dataset
X = df[features]
y = df["price_category"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# Encode categorical features
encoder = OneHotEncoder(handle_unknown="ignore")

X_train_encoded = encoder.fit_transform(X_train)
X_test_encoded = encoder.transform(X_test)

# Train the Naive Bayes classifier
model = BernoulliNB(alpha=1.0)
model.fit(X_train_encoded, y_train)

predictions = model.predict(X_test_encoded)

print("\nTraining samples:", len(X_train))
print("Test samples:", len(X_test))
print("Accuracy:", round(
    accuracy_score(y_test, predictions), 4
))

print("\nClassification report:")
print(classification_report(
    y_test, predictions, zero_division=0
))

# Predict a ticket price category
sample = pd.DataFrame([{
    "origin": "MADRID",
    "destination": "BARCELONA",
    "train_type": "AVE",
    "train_class": "Turista",
    "fare": "Promo"
}])

sample_encoded = encoder.transform(sample)
probabilities = model.predict_proba(sample_encoded)[0]

print("\nSample ticket:")
print(sample.to_string(index=False))

print("\nPosterior probabilities:")

for label, probability in zip(
    model.classes_, probabilities
):
    print(f"{label}: {probability * 100:.2f}%")

print("Predicted price category:",
      model.predict(sample_encoded)[0])

# Figure 1 - Price distribution
plt.figure(figsize=(9, 5))
plt.hist(df["price"], bins=40, edgecolor="black")
plt.title("Railway ticket price distribution")
plt.xlabel("Price (EUR)")
plt.ylabel("Frequency")
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig("task4_price_distribution.png", dpi=180)

# Figure 2 - Confusion matrix
ConfusionMatrixDisplay.from_predictions(
    y_test, predictions, cmap="Blues"
)
plt.title("Naive Bayes - Confusion matrix")
plt.tight_layout()
plt.savefig("task4_confusion_matrix.png", dpi=180)

# Figure 3 - Posterior probabilities
plt.figure(figsize=(8, 5))
bars = plt.bar(model.classes_, probabilities * 100)
plt.bar_label(bars, fmt="%.2f%%")
plt.ylim(0, 110)
plt.title("Posterior probabilities - Ticket category")
plt.ylabel("Probability (%)")
plt.tight_layout()
plt.savefig("task4_probabilities.png", dpi=180)

plt.show()
