from pathlib import Path
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn import metrics as sm

root = Path(__file__).resolve().parent
data = np.loadtxt(root / 'data_multivar_regr.txt', delimiter=',')
X, y = data[:, :-1], data[:, -1]
n = int(0.8 * len(X))
X_train, X_test = X[:n], X[n:]
y_train, y_test = y[:n], y[n:]
linear = LinearRegression().fit(X_train, y_train)
poly = PolynomialFeatures(degree=10)
model = LinearRegression().fit(poly.fit_transform(X_train), y_train)
print('Task 2.3 - Multivariate regression')
print(f'Training samples: {n}; test samples: {len(X_test)}')
for name, pred in [('Linear', linear.predict(X_test)), ('Polynomial degree 10', model.predict(poly.transform(X_test)))]:
    print('\n' + name + ' performance:')
    for label, metric in [('MAE', sm.mean_absolute_error), ('MSE', sm.mean_squared_error), ('Median absolute error', sm.median_absolute_error), ('Explained variance', sm.explained_variance_score), ('R2', sm.r2_score)]:
        print(f'{label}: {metric(y_test, pred):.4f}')
point = [[7.75, 6.35, 5.56]]
print('\nDatapoint:', point)
print('Reference (nearby point): 41.35')
print(f'Linear prediction: {linear.predict(point)[0]:.4f}')
print(f'Polynomial prediction: {model.predict(poly.transform(point))[0]:.4f}')
