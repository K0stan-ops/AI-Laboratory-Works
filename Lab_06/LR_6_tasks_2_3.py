
import pandas as pd
import matplotlib.pyplot as plt

# Original weather dataset
data = [
    ["Sunny", "High", "Weak", "No"],
    ["Sunny", "High", "Strong", "No"],
    ["Overcast", "High", "Weak", "Yes"],
    ["Rain", "High", "Weak", "Yes"],
    ["Rain", "Normal", "Weak", "Yes"],
    ["Rain", "Normal", "Strong", "No"],
    ["Overcast", "Normal", "Strong", "Yes"],
    ["Sunny", "High", "Weak", "No"],
    ["Sunny", "Normal", "Weak", "Yes"],
    ["Rain", "Normal", "Weak", "Yes"],
    ["Sunny", "Normal", "Strong", "Yes"],
    ["Overcast", "High", "Strong", "Yes"],
    ["Overcast", "Normal", "Weak", "Yes"],
    ["Rain", "High", "Strong", "No"]
]

features = ["Outlook", "Humidity", "Wind"]
df = pd.DataFrame(data, columns=features + ["Play"])

print("Lab 06 - Naive Bayes")
print("Student: Gubarenko K.I., KN-23-1")
print("Variant: 4")

print("\nOriginal dataset:")
print(df.to_string(index=False))

print("\nPrior probabilities:")
print(df["Play"].value_counts(normalize=True))

# Frequency and likelihood tables
for feature in features:
    frequency = pd.crosstab(df[feature], df["Play"])
    likelihood = frequency.div(frequency.sum(axis=0), axis=1)

    print("\nFrequency table:", feature)
    print(frequency)

    print("\nLikelihood table:", feature)
    print(likelihood.round(4))

# Naive Bayes calculation
def predict(conditions):
    scores = {}

    for label in ["Yes", "No"]:
        subset = df[df["Play"] == label]
        score = len(subset) / len(df)

        for feature, value in conditions.items():
            probability = (subset[feature] == value).mean()
            score *= probability

        scores[label] = score

    total = sum(scores.values())

    return {
        label: value / total
        for label, value in scores.items()
    }

# Task 2
example = {
    "Outlook": "Rain",
    "Humidity": "High",
    "Wind": "Weak"
}

# Task 3 - Variant 4
variant = {
    "Outlook": "Sunny",
    "Humidity": "Normal",
    "Wind": "Strong"
}

result2 = predict(example)
result3 = predict(variant)

for title, conditions, result in [
    ("Task 2", example, result2),
    ("Task 3 - Variant 4", variant, result3)
]:
    print("\n" + "=" * 40)
    print(title)
    print("Weather:", conditions)

    for label, probability in result.items():
        print(f"P({label}) = {probability:.6f}")
        print(f"Probability: {probability * 100:.2f}%")

    print("Prediction:", max(result, key=result.get))

# Visualization
fig, axes = plt.subplots(1, 2, figsize=(10, 5))

for ax, result, title in [
    (axes[0], result2, "Task 2"),
    (axes[1], result3, "Task 3 - Variant 4")
]:
    bars = ax.bar(
        result.keys(),
        [v * 100 for v in result.values()],
        color=["steelblue", "orange"]
    )

    ax.bar_label(bars, fmt="%.2f%%")
    ax.set_ylim(0, 110)
    ax.set_ylabel("Probability (%)")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("weather_predictions.png", dpi=180)
plt.show()
