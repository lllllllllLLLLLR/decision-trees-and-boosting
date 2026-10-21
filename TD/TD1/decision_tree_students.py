import numpy as np
from collections import Counter

def entropy(y):
    # TODO: compute the entropy in the list of class labels y.
    # https://scikit-learn.org/stable/modules/tree.html#classification-criteria
    raise NotImplementedError

def gini(y):
    # TODO: compute the gini impurity in the list of class labels y.
    # https://scikit-learn.org/stable/modules/tree.html#classification-criteria
    raise NotImplementedError

class Node:
    """Naive node class"""
    def __init__(self, feature=None, threshold=None, left=None, right=None, label=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.label = label

class DecisionTreeClassifier:
    """Naive decision tree classifier"""
    def __init__(self, criterion=entropy, max_depth=None):
        self.criterion = criterion
        self.max_depth = max_depth
    
    def _impurity(self, y, y_left, y_right):
        # TODO: implement this method to compute the impurity of a given dataset.
        # https://scikit-learn.org/stable/modules/tree.html#mathematical-formulation
        raise NotImplementedError
    
    def _best_split(self, X, y):
        best_gain = float('inf')
        best_feature, best_threshold = None, None

        for j in range(X.shape[1]):
            for t in np.unique(X[:, j]):
                # TODO: find the best split for paritioning X, y in terms of information gain.
                pass

        return best_feature, best_threshold
    
    def _build(self, X, y, depth):
        """This builds the tree recursively"""
        # TODO: implement the condition to exit the recursions.
        # When exiting the recursion, e.g. when the maximum depth of the tree is reached, the tree node should contain a class label.

        feature, threshold = self._best_split(X, y)

        if feature is None:
            # if no split is found, the node is a leaf node containing a class label.
            return Node(label=Counter(y).most_common(1)[0][0])

        left = X[:, feature] < threshold

        return Node(
            feature=feature,
            threshold=threshold,
            left=self._build(X[left], y[left], depth + 1),
            right=self._build(X[~left], y[~left], depth + 1),
        )
    
    def _predict_one(self, x, node):
        # TODO: implement a tree traversal on the datum x.
        # This should return a class label.
        raise NotImplementedError
    
    def fit(self, X, y):
        self.tree = self._build(X, y, depth=0)

    def predict(self, X):
        # TODO: use the decision tree to give predictions for the whole dataset.
        raise NotImplementedError
    
    def score(self, X, y):
        # TODO: compute the misclassification socre between the true labels y and the predictions of your decision tree.
        raise NotImplementedError
        
if __name__ == '__main__':
    from sklearn.datasets import load_iris
    clf = DecisionTreeClassifier(max_depth=2, criterion=entropy)
    X, y = load_iris(return_X_y=True)
    clf.fit(X, y)
    print(clf.score(X, y))

    clf = DecisionTreeClassifier(max_depth=5, criterion=entropy)
    X, y = load_iris(return_X_y=True)
    clf.fit(X, y)
    print(clf.score(X, y))

    clf = DecisionTreeClassifier(max_depth=2, criterion=gini)
    X, y = load_iris(return_X_y=True)
    clf.fit(X, y)
    print(clf.score(X, y))