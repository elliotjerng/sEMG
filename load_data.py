import numpy as np
import scipy.io as sio
from compute_features import get_features
from collections import Counter
from helper_fn import split
from scipy.special import softmax
def load_data(files, feature, window_len=400, save=False, show_data=False, stride=1, subsample_factor=10, include_rest=False, rest_mode="original"):
    """
    each file contains data for an excercise type

    data is a dictionary, with these keys:
    emg, stimulus, glove, subject, exercise, repetition, restimulus, rerepetition

    data["emg"] is a numpy array of shape (101014, 10), where the 10 columns correspond to different recording areas, and each column contains emg signal values.
    """
    features = get_all_features(files, window_len, feature, stride)

    if include_rest:
        train_set, test_set, raw_train_set = split_with_rest(features, mode=rest_mode)
    else:
        train_set, test_set = split_dataset_movement_only(features)
        raw_train_set = None

    n_samples = max(1, len(train_set) // subsample_factor)
    idx = np.random.choice(len(train_set), size=n_samples, replace=False)
    train_set = train_set[idx]
    
    if show_data:
        X, y, X_test, y_test = split(train_set, test_set)
        probabilities = softmax(list(Counter(y).values()))
        print("y counter values:", Counter(y))
        print("y counter keys:", Counter(y).keys())
        print("y counter values softmaxed", probabilities)
        print("train set shape:", train_set.shape)
        print("test set shape:", test_set.shape)


    if save:
        rest_tag = f"_rest{rest_mode}" if include_rest else ""
        np.save(f'train_set_{window_len}_{feature}_s{stride}_sf{subsample_factor}{rest_tag}.npy', train_set)
        np.save(f'test_set_raw_{window_len}_{feature}_s{stride}_sf{subsample_factor}{rest_tag}.npy', test_set)
        if raw_train_set is not None:
            np.save(f'train_set_raw_{window_len}_{feature}_s{stride}_sf{subsample_factor}{rest_tag}.npy', raw_train_set)

    return train_set, test_set


def sample_temporal_clips(raw_test_set, clips_per_rep=4, clip_length=200):
    """
    Sample evenly spaced contiguous clips from each test repetition.
    raw_test_set: [...features, movement_label, rep_label]
    Returns: [...features, movement_label, clip_id]  (rep_label replaced by clip_id)
    """
    rep_col = raw_test_set[:, -1].astype(int)
    unique_reps = sorted(np.unique(rep_col))

    clips = []
    for rep_idx, rep in enumerate(unique_reps):
        rep_windows = raw_test_set[rep_col == rep]
        n = len(rep_windows)
        if n < clip_length:
            continue
        start_positions = np.linspace(0, n - clip_length, clips_per_rep, dtype=int)
        for i, start in enumerate(start_positions):
            clip = rep_windows[start:start + clip_length].copy()
            clip[:, -1] = rep_idx * clips_per_rep + i  # assign clip_id
            clips.append(clip)

    return np.vstack(clips)

def get_all_features(files, window_len, feature, stride=1):
    maxi, mini = global_max_min(files)

    all_features = []
    label_offset = 0

    for file_name in files:
        data = sio.loadmat(file_name)

        features = [get_features(recording, window_len, maxi, mini, feature, stride) for recording in data["emg"].T]
        features = np.concatenate(features, axis=1)

        # Use actual window start positions (stride-aware) to get correct labels
        window_size = int(window_len / 10)
        n_windows_full = data["emg"].shape[0] - window_size + 1
        positions = range(0, n_windows_full, stride)
        raw_movement_label = np.array([data["restimulus"][int(pos - 1 + window_len / 10)] for pos in positions]).squeeze()

        movement_label = raw_movement_label.copy()
        nonzero = movement_label != 0
        movement_label[nonzero] += label_offset

        if np.any(nonzero):
            label_offset += int(raw_movement_label[nonzero].max())

        repetition_label = np.array([data["rerepetition"][int(pos - 1 + window_len / 10)] for pos in positions]).squeeze()

        file_features = np.concatenate((features, movement_label.reshape(-1, 1), repetition_label.reshape(-1, 1)), axis=1)
        all_features.append(file_features)

    return np.concatenate(all_features, axis=0)

def global_max_min(files):

    train_set_repetitions = [1, 3, 4, 5, 9]
    all_data = [sio.loadmat(f) for f in files]
    all_train_emg = np.concatenate([d["emg"][np.isin(d["rerepetition"].squeeze(), train_set_repetitions),:] for d in all_data], axis=0)

    maxi = np.percentile(all_train_emg, 99)
    mini = np.min(all_train_emg)

    return maxi, mini

def split_dataset(features):
    # split train and test based on repetition number
    train_reps = [1, 3, 4, 5, 9]
    test_reps  = [2, 6, 7, 8, 10]

    reps = features[:, -1].copy()
    assigned_reps = reps.copy()

    for i in range(len(reps) - 2, -1, -1):
        if assigned_reps[i] == 0:
            assigned_reps[i] = assigned_reps[i + 1]

    train_mask = np.isin(assigned_reps, train_reps)
    test_mask  = np.isin(assigned_reps, test_reps)

    train_set = features[train_mask][:, :-1]
    test_set  = features[test_mask][:, :-1]

    train_set = train_set[np.random.permutation(len(train_set))]
    test_set  = test_set[np.random.permutation(len(test_set))]

    return train_set, test_set

def split_dataset_movement_only(features):
    # split train and test based on repetition number
    train_reps = [1, 3, 4, 5, 9]
    test_reps  = [2, 6, 7, 8, 10]

    reps = features[:, -1]

    train_mask = np.isin(reps, train_reps)
    test_mask  = np.isin(reps, test_reps)

    train_set    = features[train_mask][:, :-1]
    train_set    = train_set[np.random.permutation(len(train_set))]
    raw_test_set = features[test_mask]  # unshuffled, rep label kept as last column

    return train_set, raw_test_set

def split_with_rest(features, mode="original"):
    train_reps = [1, 3, 4, 5, 9]
    test_reps  = [2, 6, 7, 8, 10]

    reps = features[:, -1].copy()

    # Backward-fill: assign each rest window the rep of the next non-rest window
    for i in range(len(reps) - 2, -1, -1):
        if reps[i] == 0:
            reps[i] = reps[i + 1]

    # Separate movement windows (original rep != 0) and rest windows (original rep == 0)
    orig_reps = features[:, -1]
    rest_mask  = (orig_reps == 0)

    rest_train = features[rest_mask & np.isin(reps, train_reps)]
    rest_test  = features[rest_mask & np.isin(reps, test_reps)]

    train_move = features[np.isin(orig_reps, train_reps)]
    test_move  = features[np.isin(orig_reps, test_reps)]

    if mode == "balanced":
        # Sample as many rest windows as the average number of samples per movement class
        all_move = np.vstack([train_move, test_move])
        avg = int(np.mean(list(Counter(all_move[:, -2]).values())))
        n_train = min(avg, len(rest_train))
        rest_train = rest_train[np.random.choice(len(rest_train), n_train, replace=False)]
        print(f"Rest (balanced) — train: {n_train}  (avg per movement class: {avg})")
    else:
        print(f"Rest (original) — train: {len(rest_train)}")

    train_set = np.vstack([train_move, rest_train])[:, :-1]
    train_set = train_set[np.random.permutation(len(train_set))]

    # Raw temporal train set: all train windows in original temporal order with backward-filled reps
    train_temporal_mask = np.isin(reps, train_reps)
    raw_train_set = features[train_temporal_mask].copy()
    raw_train_set[:, -1] = reps[train_temporal_mask]

    # Raw temporal test set: all test windows (movement + rest) in original temporal order
    # with backward-filled rep labels so rest windows are assigned to their rep
    test_temporal_mask = np.isin(reps, test_reps)
    raw_test_set = features[test_temporal_mask].copy()
    raw_test_set[:, -1] = reps[test_temporal_mask]  # backward-filled rep labels

    return train_set, raw_test_set, raw_train_set


def split_dataset_revamp(features):
    # split train and test based on repetition number
    train_reps = [1, 3, 4, 5, 9]
    test_reps  = [2, 6, 7, 8, 10]

    reps = features[:, -1]

    train_mask = np.isin(reps, train_reps)
    test_mask  = np.isin(reps, test_reps)

    zero_mask = np.isin(reps, [0])
    zero_set = features[zero_mask]

    nonzero_mask = np.isin(reps, [0], invert=True)
    nonzero_set = features[nonzero_mask]

    avg_rep_count = int(np.round(np.mean(list(Counter(nonzero_set[:, -2]).values()))))
    
    # sample indices from zero_set
    n_samples = min(avg_rep_count, len(zero_set))
    sampled_idx = np.random.choice(len(zero_set), size=n_samples, replace=False)
    sampled_zeros_train = zero_set[:len(sampled_idx)//2]
    sampled_zeros_test = zero_set[len(sampled_idx)//2:]

    train_set = np.vstack([features[train_mask], sampled_zeros_train])
    test_set  = np.vstack([features[test_mask], sampled_zeros_test])

    train_set = train_set[:, :-1]
    test_set  = test_set[:, :-1]

    train_set = train_set[np.random.permutation(len(train_set))]
    test_set  = test_set[np.random.permutation(len(test_set))]

    return train_set, test_set