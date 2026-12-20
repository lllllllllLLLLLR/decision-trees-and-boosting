# Decision trees, boosting and least squares

These implementations expose how a decision tree chooses a split, how AdaBoost shifts weight toward difficult examples and how least squares fits a linear model. The notebooks pair algorithm steps with numerical examples.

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
