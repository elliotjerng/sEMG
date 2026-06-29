print("running")
import numpy as np
from pathlib import Path
from lda import sklearn_LDA, LDA
from svm import sklearn_SVM, linear_SVM, rbf_SVM, sklearn_LinearSVC
from knn import sklearn_KNN, KNN
from mlp import run_MLP
from cnn import run_CNN
from hierarchical import run_hierarchical, EXERCISE_RANGES
from functools import partial
from load_data import load_data, sample_temporal_clips
from helper_fn import smooth_predictions
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
import pickle


if __name__ == "__main__":
    """
    load the data:
    - each train/test set:
    - 2D array: [num windows/input samples, per each input sample --> (18 features for each window * 10 recordings) + 1 movement label (target)]
    """
    window_len = 400 # either 100, 200, or 400, or 500
    files = ["Ninapro Data/s1/S1_A1_E1.mat", "Ninapro Data/s1/S1_A1_E2.mat", "Ninapro Data/s1/S1_A1_E3.mat"]
    features = ["all"]

    PRESETS = {
        "small": {"stride": 10, "subsample_factor": 10},
        "full":  {"stride": 1,  "subsample_factor": 1},
    }
    preset           = "full"  # ← change to "full" for full dataset run

    exercises = None  # None = all 52 classes
                      # [1]    = E1 only (movements 1-12)
                      # [2]    = E2 only (movements 13-29)
                      # [3]    = E3 only (movements 30-52)
                      # [1, 2] = E1 + E2, etc.
    stride           = PRESETS[preset]["stride"]
    subsample_factor = PRESETS[preset]["subsample_factor"]

    # rest-balanced: include rest (label 0) sampled to avg samples per movement class
    include_rest = True
    rest_mode    = "balanced"

    clips_per_rep   = 4
    clip_length     = 200
    smooth_window   = 21 if stride == 1 else 3

    for feature in features:
        acc_dict = dict()

        rest_tag       = f"_rest{rest_mode}" if include_rest else ""
        cache_train    = f"train_set_{window_len}_{feature}_s{stride}_sf{subsample_factor}{rest_tag}.npy"
        cache_test_raw = f"test_set_raw_{window_len}_{feature}_s{stride}_sf{subsample_factor}{rest_tag}.npy"

        if not Path(cache_train).exists() or not Path(cache_test_raw).exists():
            train_set, raw_test_set = load_data(
                files, window_len=window_len, feature=feature, save=True, show_data=False,
                stride=stride, subsample_factor=subsample_factor,
                include_rest=include_rest, rest_mode=rest_mode
            )
        else:
            train_set    = np.load(cache_train)
            raw_test_set = np.load(cache_test_raw)

        test_set  = sample_temporal_clips(raw_test_set, clips_per_rep=clips_per_rep, clip_length=clip_length)
        clip_ids  = test_set[:, -1].astype(int)
        test_set  = test_set[:, :-1]  # drop clip_id; last col is now movement_label
        y_test    = test_set[:, -1]
        print(f"train: {train_set.shape}, test: {test_set.shape}, classes: {len(np.unique(train_set[:, -1]))}")

        def run_and_smooth(name, fn, *args, **kwargs):
            raw_acc, preds = fn(*args, **kwargs, show=False, save=False, return_predictions=True)
            smoothed_acc = np.mean(smooth_predictions(preds, clip_ids, window_size=smooth_window) == y_test)
            acc_dict[name]              = raw_acc
            acc_dict[name + " smoothed"] = smoothed_acc
            print(f"{name}: raw={raw_acc:.4f}, smoothed={smoothed_acc:.4f}")

        run_and_smooth("LDA",        sklearn_LDA,       train_set, test_set)
        run_and_smooth("LinearSVC",  sklearn_LinearSVC, train_set, test_set)
        run_and_smooth("MLP",        run_MLP,           train_set, test_set, model_config="my_config")
        run_and_smooth("CNN (1D)",   run_CNN,           train_set, test_set, model_config="electrode")
        run_and_smooth("CNN (2D)",   run_CNN,           train_set, test_set, model_config="2d")
        run_and_smooth("Hier.(MLP)", run_hierarchical,  train_set, test_set)
        run_and_smooth("kNN",        sklearn_KNN,       train_set, test_set)

        print("\nacc_dict:", acc_dict)

        with open(f'acc_dict_{window_len}_{feature}.pickle', 'wb') as f:
            pickle.dump(acc_dict, f)
    
    