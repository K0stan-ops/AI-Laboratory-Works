
from pathlib import Path
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    explained_variance_score,
    r2_score
)

# Load data
root = Path(__file__).resolve().parent
data = np.loadtxt(
    root / "traffic_data.txt",
    delimiter=",",
    dtype=str
)

# Encode categorical features
encoders = []
X = np.zeros((len(data), 4))

for i in range(4):
    encoder = LabelEncoder()
    X[:, i] = encoder.fit_transform(data[:, i])
    encoders.append(encoder)

y = data[:, 4].astype(float)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=5
)

# Train Extra Trees regressor
model = ExtraTreesRegressor(
    n_estimators=100,
    max_depth=10,
    random_state=0,
    n_jobs=-1
)

model.fit(X_train, y_train)
predictions = model.predict(X_test)

# Evaluate model
print("Task 2.5 - Traffic prediction")
print("Total samples:", len(data))
print("Training samples:", len(X_train))
print("Test samples:", len(X_test))

print("MAE:", round(
    mean_absolute_error(y_test, predictions), 4
))
print("MSE:", round(
    mean_squared_error(y_test, predictions), 4
))
print("Explained variance:", round(
    explained_variance_score(y_test, predictions), 4
))
print("R2:", round(
    r2_score(y_test, predictions), 4
))

# Predict traffic for a sample observation
sample = data[100, :4]
encoded_sample = [
    encoders[i].transform([sample[i]])[0]
    for i in range(4)
]

prediction = model.predict([encoded_sample])[0]

print("\nInput data:", sample.tolist())
print("Predicted traffic:", round(prediction))
print("Actual traffic:", data[100, 4])

