from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

root = Path(__file__).resolve().parent
X, y = load_diabetes(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=0)
model = LinearRegression().fit(X_train, y_train)
pred = model.predict(X_test)
print('Task 2.4 - Diabetes regression')
print(f'Training samples: {len(X_train)}; test samples: {len(X_test)}')
print('Coefficients:', model.coef_)
print(f'Intercept: {model.intercept_:.4f}')
print(f'R2: {r2_score(y_test, pred):.4f}')
print(f'MAE: {mean_absolute_error(y_test, pred):.4f}')
print(f'MSE: {mean_squared_error(y_test, pred):.4f}')
fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(y_test, pred, edgecolors='black', alpha=0.7, label='Test data')
ax.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', label='Ideal prediction')
ax.set(xlabel='Measured', ylabel='Predicted', title='Task 2.4 - Diabetes regression')
ax.legend()
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(root / 'task4_plot.png', dpi=160)
print('Graph saved: task4_plot.png')
plt.show()
