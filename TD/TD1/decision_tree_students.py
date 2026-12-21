"""Binary splits for multiclass classification on finite numeric features."""
from collections import Counter
from dataclasses import dataclass

import numpy as np


def entropy(y):
    if not len(y):
        return 0.
    p = np.unique(y, return_counts=True)[1] / len(y)
    return -p @ np.log2(p)


def gini(y):
    if not len(y):
        return 0.
    p = np.unique(y, return_counts=True)[1] / len(y)
    return 1 - p @ p


@dataclass
class Node:
    feature: int = None
    threshold: float = None
    left: object = None
    right: object = None
    label: object = None


class DecisionTreeClassifier:
    def __init__(self, criterion=entropy, max_depth=None):
        self.criterion = criterion
        self.max_depth = max_depth

    def _impurity(self, y, y_left, y_right):
        return sum(len(v) * self.criterion(v) for v in (y_left, y_right)) / len(y)

    def _best_split(self, X, y):
        best, split = np.inf, (None, None)
        # Only distinct neighboring values can separate observations.
        for j in range(X.shape[1]):
            values = np.unique(X[:, j])
            for lo, hi in zip(values, values[1:]):
                threshold = lo / 2 + hi / 2
                if threshold <= lo:
                    threshold = hi
                left = X[:, j] < threshold
                impurity = self._impurity(y, y[left], y[~left])
                if impurity < best:
                    best, split = impurity, (j, threshold)
                    if best == 0:
                        return split
        return split

    def _build(self, X, y, depth):
        leaf = Node(label=Counter(y).most_common(1)[0][0])
        if depth == self.max_depth or np.all(y == y[0]):
            return leaf
        j, threshold = self._best_split(X, y)
        if j is None:
            return leaf
        left = X[:, j] < threshold
        return Node(j, threshold, self._build(X[left], y[left], depth+1),
                    self._build(X[~left], y[~left], depth+1))

    @staticmethod
    def _predict_one(x, node):
        while node.feature is not None:
            node = node.left if x[node.feature] < node.threshold else node.right
        return node.label

    @staticmethod
    def _features(X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or not X.shape[1] or not np.isfinite(X).all():
            raise ValueError('Expected finite rows of numeric features')
        return X

    def fit(self, X, y):
        X, y = self._features(X), np.asarray(y)
        if not len(X) or y.shape != (len(X),):
            raise ValueError('Provide one label per row and at least one row')
        if self.max_depth is not None and (
                not isinstance(self.max_depth, (int, np.integer)) or self.max_depth < 0):
            raise ValueError('max_depth must be a nonnegative integer or None')
        self.tree = self._build(X, y, 0)
        self.n_features_in_ = X.shape[1]
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        if not hasattr(self, 'tree'):
            raise RuntimeError('Fit the classifier first')
        X = self._features(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError('Feature count differs from training')
        return np.asarray([self._predict_one(x, self.tree) for x in X])

    def score(self, X, y):
        pred = self.predict(X)
        if not len(pred) or pred.shape != np.shape(y):
            raise ValueError('Expected a nonempty label vector matching predictions')
        return np.mean(pred == y)

    def rules(self):
        def visit(node, indent):
            if node.feature is None:
                yield f'{indent}predict {node.label}'
                return
            yield f'{indent}if x[{node.feature}] < {node.threshold}:'
            yield from visit(node.left, indent + '  ')
            yield f'{indent}else:'
            yield from visit(node.right, indent + '  ')
        return '\n'.join(visit(self.tree, ''))


if __name__ == '__main__':
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split
    X, y = load_iris(return_X_y=True)
    A, B, a, b = train_test_split(X, y, stratify=y, test_size=.3, random_state=42)
    model = DecisionTreeClassifier(max_depth=3).fit(A, a)
    print(model.rules())
    print('Correct on held-out Iris rows:', sum(model.predict(B) == b), '/', len(b))
