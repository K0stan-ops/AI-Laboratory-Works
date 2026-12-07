from pathlib import Path
import pickle
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn import metrics as sm
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
data = np.loadtxt(root / 'data_regr_4.txt', delimiter=',')
X, y = data[:, :-1], data[:, -1]
n = int(0.8 * len(X))
X_train, X_test = X[:n], X[n:]
y_train, y_test = y[:n], y[n:]
regressor = LinearRegression().fit(X_train, y_train)
pred = regressor.predict(X_test)
print('Task 2.2 (variant 4) - Linear regression')
print(f'Training samples: {n}; test samples: {len(X_test)}')
print(f'y = {regressor.intercept_:.6f} + ({regressor.coef_[0]:.6f}) * x')
for label, metric in [('Mean absolute error', sm.mean_absolute_error), ('Mean squared error', sm.mean_squared_error), ('Median absolute error', sm.median_absolute_error), ('Explained variance score', sm.explained_variance_score), ('R2 score', sm.r2_score)]:
    print(f'{label} = {metric(y_test, pred):.4f}')
with open(root / 'model_variant4.pkl', 'wb') as f:
    pickle.dump(regressor, f)
with open(root / 'model_variant4.pkl', 'rb') as f:
    restored = pickle.load(f)
print(f'New mean absolute error = {sm.mean_absolute_error(y_test, restored.predict(X_test)):.4f}')
print('Model saved and restored: model_variant4.pkl')
order = np.argsort(X_test[:, 0])
plt.figure(figsize=(8, 5))
plt.scatter(X_test[:, 0], y_test, label='Test data')
plt.plot(X_test[order, 0], pred[order], label='Linear regression')
plt.xlabel('X')
plt.ylabel('Y')
plt.title('Task 2.2 (variant 4) - Linear regression')
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(root / 'task2_plot.png', dpi=160)
print('Graph saved: task2_plot.png')
plt.show()
