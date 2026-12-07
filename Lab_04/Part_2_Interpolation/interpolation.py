from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Task 3: fourth-degree interpolation using the Vandermonde matrix
x = np.array([0.1, 0.3, 0.4, 0.6, 0.7])
y = np.array([3.2, 3.0, 1.0, 1.8, 1.9])
X = np.vander(x, N=5, increasing=True)
a = np.linalg.solve(X,y)
def P(t):
    return np.polynomial.polynomial.polyval(t,a)
print('Lab 04, Part 2, Task 3 - Interpolation')
print('Vandermonde matrix X:')
print(X)
print('Polynomial coefficients (ascending powers):')
for i,c in enumerate(a):
    print(f'a{i} = {c:.8f}')
print(f'P(0.2) = {P(0.2):.8f}')
print(f'P(0.5) = {P(0.5):.8f}')
print(f'Maximum node error: {np.max(np.abs(P(x)-y)):.3e}')
xx = np.linspace(x.min(),x.max(),400)
q = np.array([0.2,0.5])
plt.figure(figsize=(8,5))
plt.plot(xx,P(xx),label='Degree 4 interpolating polynomial')
plt.scatter(x,y,label='Interpolation nodes',zorder=3)
plt.scatter(q,P(q),marker='x',s=85,label='Intermediate points',zorder=4)
plt.xlabel('X'); plt.ylabel('Y'); plt.title('Polynomial interpolation')
plt.grid(alpha=.3); plt.legend(); plt.tight_layout()
plt.savefig(Path(__file__).resolve().parent/'interpolation_plot.png',dpi=180)
plt.show()
