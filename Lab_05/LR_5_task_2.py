import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, balanced_accuracy_score

# Optional positional argument enables inverse-frequency class weights.
parser = argparse.ArgumentParser()
parser.add_argument('mode', nargs='?', choices=['balance'], default=None)
args = parser.parse_args()
root = Path(__file__).resolve().parent
mode = 'balanced' if args.mode else 'unbalanced'
# Load the original two-feature dataset and keep the same split in both runs.
data = np.loadtxt(root / 'data_imbalance.txt', delimiter=',')
X, y = data[:, :-1], data[:, -1].astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=5)
model = ExtraTreesClassifier(n_estimators=100, max_depth=4, random_state=0,
                             class_weight='balanced' if args.mode else None)
model.fit(X_train, y_train)
print('Task 2.2 - Extra Trees:', mode)
print('Class counts:', dict(zip(*np.unique(y, return_counts=True))))
print('Training samples:', len(y_train), 'Test samples:', len(y_test))
for name, xs, ys in [('Training', X_train, y_train), ('Test', X_test, y_test)]:
    pred = model.predict(xs)
    print(f'\n{name}: accuracy={accuracy_score(ys,pred):.4f}; balanced accuracy={balanced_accuracy_score(ys,pred):.4f}')
    print(classification_report(ys, pred, labels=[0,1], zero_division=0))
# Plot the input and learned decision regions on a common grid.
xx, yy = np.meshgrid(np.linspace(X[:,0].min()-.5, X[:,0].max()+.5, 250),
                     np.linspace(X[:,1].min()-.5, X[:,1].max()+.5, 250))
zz = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
for name, xs, ys in [('input', X,y), ('train',X_train,y_train), ('test',X_test,y_test)]:
    fig, ax = plt.subplots(figsize=(7,5))
    if name != 'input':
        ax.contourf(xx,yy,zz,levels=[-.5,.5,1.5],alpha=.22,cmap='viridis')
    for c, marker in [(0,'x'),(1,'o')]:
        subset=xs[ys==c]
        ax.scatter(subset[:,0],subset[:,1],marker=marker,label=f'Class {c}',s=25)
    ax.set(title=f'Extra Trees ({mode}) - {name}',xlabel='Feature 1',ylabel='Feature 2')
    ax.legend(); fig.tight_layout(); fig.savefig(root / f'task2_{mode}_{name}.png',dpi=150)
plt.show()
