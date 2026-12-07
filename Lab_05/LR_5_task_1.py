import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import classification_report, accuracy_score

# Select the ensemble using a command-line argument.
parser = argparse.ArgumentParser()
parser.add_argument('--classifier-type', required=True, choices=['rf', 'erf'])
args = parser.parse_args()
root = Path(__file__).resolve().parent
kind = args.classifier_type
name = 'Random Forest' if kind == 'rf' else 'Extra Trees'
# Load the original dataset and split it into training and test sets.
data = np.loadtxt(root / 'data_random_forests.txt', delimiter=',')
X, y = data[:, :-1], data[:, -1].astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=5)
model = (RandomForestClassifier if kind == 'rf' else ExtraTreesClassifier)(n_estimators=100, max_depth=4, random_state=0)
model.fit(X_train, y_train)
print('Task 2.1 -', name)
print('Training samples:', len(X_train), 'Test samples:', len(X_test))
for label, xs, ys in [('Training', X_train, y_train), ('Test', X_test, y_test)]:
    pred = model.predict(xs)
    print('\n' + label + ' dataset: accuracy = %.4f' % accuracy_score(ys, pred))
    print(classification_report(ys, pred, labels=[0,1,2], target_names=['Class-0','Class-1','Class-2'], zero_division=0))
points = np.array([[5,5],[3,6],[6,4],[7,2],[4,4],[5,2]])
print('Confidence measure:')
for point, prob, pred in zip(points, model.predict_proba(points), model.predict(points)):
    print(f'{point}: class={pred}, probabilities={np.round(prob, 4)}')
# Visualize the input and the decision boundaries of the fitted model.
xx, yy = np.meshgrid(np.linspace(X[:,0].min()-0.5, X[:,0].max()+0.5, 250), np.linspace(X[:,1].min()-0.5, X[:,1].max()+0.5, 250))
zz = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
for label, xs, ys, boundary in [('input',X,y,False),('train',X_train,y_train,True),('test',X_test,y_test,True),('confidence',points,model.predict(points),True)]:
    fig, ax = plt.subplots(figsize=(7,5))
    if boundary:
        ax.contourf(xx,yy,zz,levels=[-.5,.5,1.5,2.5],alpha=.22,cmap='viridis')
    for c, marker in enumerate(['s','o','^']):
        sel=xs[ys==c]
        ax.scatter(sel[:,0],sel[:,1],marker=marker,label=f'Class {c}',edgecolors='black',s=35)
    ax.set(title=f'{name} - {label}',xlabel='Feature 1',ylabel='Feature 2')
    ax.legend(); fig.tight_layout(); fig.savefig(root / f'task1_{kind}_{label}.png',dpi=150)
plt.show()
