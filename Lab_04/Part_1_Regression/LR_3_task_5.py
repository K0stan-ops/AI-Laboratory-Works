import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Variant 4, reproducible random data
np.random.seed(42)
m = 100
X = 6 * np.random.rand(m, 1) - 5
y = 0.7 * X ** 2 + X + 3 + np.random.randn(m, 1)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
linear = LinearRegression().fit(X_train, y_train)
poly = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly.fit_transform(X)
quadratic = LinearRegression().fit(poly.transform(X_train), y_train)
print('Task 2.5 - Variant 4')
print('X[0]:', X[0], 'X_poly[0]:', X_poly[0])
print('True model: y = 0.7*x^2 + x + 3 + noise')
print(f'Linear: y = {linear.intercept_[0]:.6f} + ({linear.coef_[0,0]:.6f})*x')
print(f'Quadratic: y = {quadratic.intercept_[0]:.6f} + ({quadratic.coef_[0,0]:.6f})*x + ({quadratic.coef_[0,1]:.6f})*x^2')
for name, pred in [('Linear', linear.predict(X_test)), ('Quadratic', quadratic.predict(poly.transform(X_test)))]:
    print(f'{name}: MAE={mean_absolute_error(y_test,pred):.4f}; MSE={mean_squared_error(y_test,pred):.4f}; R2={r2_score(y_test,pred):.4f}')
grid = np.linspace(-5, 1, 300).reshape(-1,1)
plt.figure(figsize=(8,5))
plt.scatter(X, y, label='Generated data', alpha=.65)
plt.plot(grid, linear.predict(grid), label='Linear regression')
plt.plot(grid, quadratic.predict(poly.transform(grid)), label='Quadratic regression')
plt.xlabel('X'); plt.ylabel('y'); plt.title('Task 2.5 - Variant 4'); plt.legend(); plt.grid(alpha=.25); plt.tight_layout()
plt.savefig('task5_plot.png', dpi=150)
plt.show()
