import numpy as np
from sklearn.neural_network import MLPClassifier
from helper_fn import split, plot_accuracy

EXERCISE_RANGES  = {0: (0, 0),  1: (1, 12), 2: (13, 29), 3: (30, 52)}
EXERCISE_OFFSETS = {0: 0,       1: 0,       2: 12,       3: 29}

def label_to_exercise(labels):
    ex = np.zeros(len(labels), dtype=int)
    ex[(labels >= 1) & (labels <= 12)] = 1
    ex[(labels >= 13) & (labels <= 29)] = 2
    ex[(labels >= 30) & (labels <= 52)] = 3
    return ex

def run_hierarchical(train_set, test_set, show=True, save=False, oracle=False, stage1_clf=None, stage2_fn=None, return_predictions=False):
    X, y, X_test, y_test = split(train_set, test_set)

    y_ex = label_to_exercise(y.astype(int))
    y_test_ex = label_to_exercise(y_test.astype(int))

    # Stage 1: 3-way exercise classifier (or oracle ground truth)
    if oracle:
        pred_ex = y_test_ex
        name = "Hierarchical_oracle"
        print("Stage 1 (exercise) accuracy: oracle (perfect)")
    else:
        if stage1_clf is None:
            stage1_clf = MLPClassifier(hidden_layer_sizes=(512,), max_iter=1000)
        stage1_clf.fit(X, y_ex)
        pred_ex = stage1_clf.predict(X_test)
        stage1_acc = np.mean(pred_ex == y_test_ex)
        clf_name = type(stage1_clf).__name__
        print(f"Stage 1 (exercise) accuracy [{clf_name}]: {stage1_acc:.3f}")
        name = f"Hierarchical_{clf_name}"

    # Stage 2: one N-way classifier per exercise
    predictions = np.zeros(len(X_test), dtype=int)

    if stage2_fn is None:
        # Default: sklearn MLP per exercise
        stage2 = {}
        for ex, (lo, hi) in EXERCISE_RANGES.items():
            if ex == 0:
                continue  # rest is a single class — no classifier needed
            mask = (y >= lo) & (y <= hi)
            if not mask.any():
                continue
            clf = MLPClassifier(hidden_layer_sizes=(512,), max_iter=1000)
            clf.fit(X[mask], y[mask] - EXERCISE_OFFSETS[ex])
            stage2[ex] = clf

        for ex in EXERCISE_RANGES:
            mask = (pred_ex == ex)
            if not mask.any():
                continue
            if ex == 0:
                predictions[mask] = 0  # rest group: single class, assign directly
                continue
            if ex in stage2:
                within_pred = stage2[ex].predict(X_test[mask])
                predictions[mask] = within_pred + EXERCISE_OFFSETS[ex]
    else:
        # Custom: use provided classifier wrapper (must support return_predictions=True)
        s2_name = stage2_fn.__name__ if hasattr(stage2_fn, '__name__') else type(stage2_fn).__name__
        name = f"Hierarchical_{s2_name}_S2"
        for ex, (lo, hi) in EXERCISE_RANGES.items():
            if ex == 0:
                predictions[pred_ex == 0] = 0  # rest group: assign directly
                continue
            offset = EXERCISE_OFFSETS[ex]
            train_mask = (y >= lo) & (y <= hi)
            test_mask = (pred_ex == ex)
            if not train_mask.any() or not test_mask.any():
                continue

            # Build per-exercise datasets with within-exercise 1-indexed labels
            ex_train = np.column_stack([X[train_mask], y[train_mask] - offset])
            # Clip test labels to valid within-exercise range (handles Stage 1 misclassifications)
            y_test_within = np.clip(y_test[test_mask] - offset, 1, hi - lo + 1)
            ex_test = np.column_stack([X_test[test_mask], y_test_within])

            _, within_pred = stage2_fn(ex_train, ex_test, show=False, save=False, return_predictions=True)
            predictions[test_mask] = within_pred + offset

    acc = plot_accuracy(name, predictions, y_test, show, save)
    if return_predictions:
        return acc, predictions
    return acc


def run_hierarchical_v2(train_set, test_set, show=False, save=False, return_predictions=False):
    """Hierarchical with deep MLP (v2) as Stage 2 classifier."""
    from mlp import run_MLP_v2
    return run_hierarchical(train_set, test_set, show=show, save=save,
                            stage2_fn=run_MLP_v2, return_predictions=return_predictions)
