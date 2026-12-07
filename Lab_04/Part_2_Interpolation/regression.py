from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Variant 4: least squares linear approximation
x = np.array([2, 4, 6, 8, 10, 12], dtype=float)
y = np.array([6.5, 4.4, 3.8, 3.5, 3.1, 3.0])
A = np.column_stack((np.ones_like(x), x))
b0, b1 = np.linalg.lstsq(A, y, rcond=None)[0]
y_hat = b0 + b1*x
sse = np.sum((y-y_hat)**2)
r2 = 1-sse/np.sum((y-y.mean())**2)
print('Lab 04, Part 2, Task 2 - Variant 4')
print(f'b0 = {b0:.8f}; b1 = {b1:.8f}')
print(f'y = {b0:.8f} {b1:+.8f} * x')
print(f'SSE = {sse:.8f}; R2 = {r2:.8f}')
print('X       Y       Predicted')
for xi, yi, pi in zip(x,y,y_hat):
    print(f'{xi:5.1f} {yi:7.2f} {pi:10.5f}')
xx = np.linspace(x.min(), x.max(), 300)
plt.figure(figsize=(8,5))
plt.scatter(x,y,label='Experimental data')
plt.plot(xx,b0+b1*xx,label='Least squares approximation')
plt.xlabel('X'); plt.ylabel('Y'); plt.title('Linear regression - Variant 4')
plt.grid(alpha=.3); plt.legend(); plt.tight_layout()
plt.savefig(Path(__file__).resolve().parent/'regression_plot.png',dpi=180)
plt.show()
