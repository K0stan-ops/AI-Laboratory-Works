import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.base import clone

# Exactly the same data and split as task 2.5
np.random.seed(42)
X = 6 * np.random.rand(100, 1) - 5
y = 0.7 * X ** 2 + X + 3 + np.random.randn(100, 1)
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
sizes = np.arange(2, len(X_train)+1)

def plot_learning_curves(model, title, filename):
    train_errors, val_errors = [], []
    for n in sizes:
        fitted = clone(model).fit(X_train[:n], y_train[:n])
        train_errors.append(np.sqrt(mean_squared_error(y_train[:n], fitted.predict(X_train[:n]))))
        val_errors.append(np.sqrt(mean_squared_error(y_val, fitted.predict(X_val))))
    print(f'{title}: train RMSE={train_errors[-1]:.4f}; validation RMSE={val_errors[-1]:.4f}')
    plt.figure(figsize=(8,5))
    plt.plot(sizes, train_errors, label='Training RMSE')
    plt.plot(sizes, val_errors, label='Validation RMSE')
    plt.yscale('symlog', linthresh=1)
    plt.xlabel('Training set size'); plt.ylabel('RMSE (symlog scale)'); plt.title(title); plt.grid(alpha=.25); plt.legend(); plt.tight_layout()
    plt.savefig(filename, dpi=150)

print('Task 2.6 - Learning curves, variant 4')
plot_learning_curves(LinearRegression(), 'Linear regression', 'task6_linear.png')
plot_learning_curves(make_pipeline(PolynomialFeatures(10, include_bias=False), LinearRegression()), 'Polynomial regression, degree 10', 'task6_poly10.png')
plot_learning_curves(make_pipeline(PolynomialFeatures(2, include_bias=False), LinearRegression()), 'Polynomial regression, degree 2', 'task6_poly2.png')
plt.show()
