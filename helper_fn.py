import time
import numpy as np
import matplotlib.pyplot as plt
import scipy.io as sio

def split(train_set, test_set):
    X = train_set[:,:-1]
    y = train_set[:,-1]
    X_test = test_set[:, :-1]
    y_test = test_set[:,-1]

    return X, y, X_test, y_test

def plot_accuracy(method, predictions, y_test, show, save):
    acc_dict = dict()
    all_classes = sorted(set(predictions.astype(int)) | set(y_test.astype(int)))
    for i in all_classes:
        true_mask = (y_test == i)
        correct = np.sum(predictions[true_mask] == i)

        if np.sum(true_mask) == 0:
            acc_dict[i] = float('nan')
            continue
        avg = correct / np.sum(true_mask)
        acc_dict[i] = avg

    avg_test_accuracy = np.mean(predictions == y_test)

    plt.bar(acc_dict.keys(), acc_dict.values())
    plt.xticks(list(acc_dict.keys()), list(acc_dict.keys()), fontsize=5)
    plt.xlabel("Movement Label")
    plt.ylabel("Test Accuracy")
    plt.title(f"{method}, total accuracy = {avg_test_accuracy}")
    if save:
        plt.savefig(f"{method}_acc.png", dpi=300)
    if show:
        plt.show()
    plt.close()

    return avg_test_accuracy


def fit_sklearn(name, model, X, y):
    """Fit a sklearn model with elapsed-time progress prints (no training loop to bar)."""
    print(f"Fitting {name}...", end=" ", flush=True)
    t0 = time.time()
    model.fit(X, y)
    print(f"done in {time.time() - t0:.1f}s")
    return model


def smooth_predictions(preds, clip_ids, window_size=21):
    """
    Apply sliding majority-vote smoothing within each clip independently.
    preds, clip_ids: 1-D arrays of the same length.
    Returns smoothed predictions array.
    """
    smoothed = preds.copy()
    half = window_size // 2
    for clip_id in np.unique(clip_ids):
        mask = clip_ids == clip_id
        clip_preds = preds[mask]
        n = len(clip_preds)
        smoothed_clip = np.empty(n, dtype=preds.dtype)
        for i in range(n):
            window = clip_preds[max(0, i - half):min(n, i + half + 1)]
            values, counts = np.unique(window, return_counts=True)
            smoothed_clip[i] = values[np.argmax(counts)]
        smoothed[mask] = smoothed_clip
    return smoothed