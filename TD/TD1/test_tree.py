import unittest
import numpy as np
from decision_tree_students import DecisionTreeClassifier, entropy, gini


class TreeTests(unittest.TestCase):
    def test_impurity(self):
        self.assertEqual(entropy([0, 1]), 1)
        self.assertEqual(gini([0, 1]), .5)
        self.assertEqual(entropy([]), 0)

    def test_xor(self):
        X = [[0, 0], [1, 0], [0, 1], [1, 1]]
        y = ['a', 'b', 'b', 'a']
        for criterion in (gini, entropy):
            model = DecisionTreeClassifier(criterion, 2).fit(X, y)
            self.assertEqual(model.score(X, y), 1)
            self.assertIn('predict b', model.rules())

    def test_stopping(self):
        for X, depth in [([[1]]*3, None), ([[0], [1], [2]], 0)]:
            model = DecisionTreeClassifier(max_depth=depth).fit(X, [1, 0, 0])
            self.assertEqual(model.predict([[2]])[0], 0)

    def test_invalid_input(self):
        model = DecisionTreeClassifier()
        with self.assertRaises(RuntimeError):
            model.predict([[1]])
        for X, y in [([[np.nan]], [0]), ([[1]], []), ([[1]], [[0]])]:
            with self.assertRaises(ValueError):
                model.fit(X, y)

    def test_adjacent_floats(self):
        X = [[1.], [np.nextafter(1., 2.)]]
        self.assertEqual(DecisionTreeClassifier().fit(X, [1, 2]).score(X, [1, 2]), 1)
