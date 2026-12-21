# Decision Trees and Boosting

These implementations expose how a decision tree chooses a split, how AdaBoost shifts weight toward difficult examples and how least squares fits a linear model. The notebooks pair algorithm steps with numerical examples.

[Read the split search](TD/TD1/decision_tree_students.py) · [Project index](https://github.com/lllllllllLLLLLR/lllllllllLLLLLR#projects-by-research-area) · Jan – Feb 2026 source files · GitHub, Oct 2026

![Synthetic two-moon data used to compare boosting losses. Noise makes some examples near the boundary ambiguous.](docs/figures/two-moons.png)

_Synthetic two-moon data used to compare boosting losses. Noise makes some examples near the boundary ambiguous._ [Notebook · cell 4](TD/TD2/Boosting.ipynb)

## What to check

On XOR, the first split can give zero immediate gain even though a second split separates the classes. The test suite also checks constant columns and adjacent floating-point values.

Run `python -m unittest discover -s TD/TD1`, then print the Iris rules with the command below.

## Inspect a tree prediction

Run `python TD/TD1/decision_tree_students.py` to print the learned rules. A depth-three entropy tree classified **42 of 45** held-out Iris samples correctly in a stratified split with seed 42. The splitter checks midpoints of distinct feature values and stops at pure nodes, constant inputs or the depth limit. The implementation favors readable rules over training speed.

Run `python -m unittest discover -s TD/TD1` for five checks covering impurity, XOR, stopping, input validation and adjacent floating-point values.

## Three boosting losses on the same split

Run [Boosting.ipynb](TD/TD2/Boosting.ipynb) from the first cell. It generates 1,000 noisy two-moon examples locally and uses 200 for training. Each ensemble has a budget of 50 depth-five trees. No external data or accelerator is required.

| Loss | How each stage is fitted | Test accuracy |
|---|---|---:|
| Exponential | Reweight misclassified points | 89.875% |
| Squared | Fit residual signs using residual magnitudes | 87.125% |
| Logistic | Take a Newton step along the tree prediction | 90.250% |

These are single-split results with NumPy 1.26.4 and scikit-learn 1.3.2. The scikit-learn comparison also scored 90.250% in that environment. Its default boosting algorithm varies by version. The small differences here do not establish superiority.

## What’s inside

- **Decision trees** from scratch (`TD/TD1/decision_tree_students.py`) with
  entropy / Gini split implementations.
- **Boosting**: Adaboost walkthrough and a boosting practical
  (`TD/TD2/Boosting.ipynb`).
- **Bias-variance / OLS** regression study
  (`TD/script_bias_variance_OLS.ipynb`) and the Iris decision-tree example
  (`TD/plot_iris_dataset.ipynb`).
- Midterm exam notebook (`TD/Midterm.ipynb`) and imbalanced-classification TP
  (`TD/Ran_LU_TP3.ipynb`, uses `imblearn`).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab TD/
```

## Layout

```
TD/
├── Midterm.ipynb                     # midterm exam
├── Ran_LU_TP3.ipynb                  # imbalanced-classification practical
├── plot_iris_dataset.ipynb           # iris decision-tree visualization
├── script_bias_variance_OLS.ipynb    # bias-variance / OLS study
├── TD1/
│   ├── decision_tree_students.py      # hand-written decision tree
│   └── exercises.txt
└── TD2/
    ├── Boosting.ipynb                 # Adaboost practical
    └── Practical_assignment.md
```

## Notes

- Lectures 1-6 directories in the source tree contained only PDF slides, so no
  lecture subfolders are created here.
