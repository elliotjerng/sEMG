import numpy as np
from helper_fn import split, plot_accuracy, fit_sklearn
from sklearn.neighbors import KNeighborsClassifier
from sklearn.decomposition import PCA
from collections import Counter

def sklearn_KNN(train_set, test_set, show=True, save=False, return_predictions=False):
    X, y, X_test, y_test = split(train_set, test_set)

    neigh = KNeighborsClassifier(n_neighbors=3)
    neigh.fit(X, y)

    predictions = neigh.predict(X_test)

    acc = plot_accuracy("sklearn KNN.png", predictions, y_test, show, save)
    if return_predictions:
        return acc, predictions
    return acc

def predict(x, y, X):
    distances = np.linalg.norm(X - x, axis=1)

    k_indices = np.argsort(distances)[:3]
    k_nearest_labels = y[k_indices]

    return Counter(k_nearest_labels).most_common(1)[0][0]

def KNN(train_set, test_set, show = True, save = False):
    X, y, X_test, y_test = split(train_set, test_set)

    predictions = np.array([predict(x, y, X) for x in X_test])

    avg_test_accuracy = plot_accuracy("KNN from scratch.png", predictions, y_test, show, save)
    return avg_test_accuracy


def sklearn_KNN_v2(train_set, test_set, k=7, show=False, save=False, return_predictions=False):
    """PCA(50) whitened → kNN. Reduces curse of dimensionality on 180-dim features."""
    X, y, X_test, y_test = split(train_set, test_set)
    pca = PCA(n_components=50, whiten=True)
    X_pca = pca.fit_transform(X)
    X_test_pca = pca.transform(X_test)
    neigh = fit_sklearn(f"KNN_v2 (k={k})", KNeighborsClassifier(n_neighbors=k), X_pca, y)
    predictions = neigh.predict(X_test_pca)
    acc = plot_accuracy(f"KNN_v2_k{k}", predictions, y_test, show, save)
    if return_predictions:
        return acc, predictions
    return acc
