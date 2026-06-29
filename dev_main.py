"""
Development testing harness — one new classifier + LDA v2 control.
Change TEST_FN (and its import) to iterate on a different classifier.
"""
import numpy as np
from pathlib import Path
from load_data import load_data, sample_temporal_clips
from helper_fn import smooth_predictions
from lda import sklearn_LDA_v2

# ── configure which classifier to test ───────────────────────────────────────
from cnn_lstm import run_CNN_LSTM
TEST_FN   = lambda train, test: run_CNN_LSTM(train, test, raw_train_set, clip_stride=20, epochs=50)
TEST_NAME = "CNN_LSTM (50ep)"
# ─────────────────────────────────────────────────────────────────────────────

PRESET        = "full"    # "small" (fast) | "full" (production)
INCLUDE_REST  = True
REST_MODE     = "balanced"
CLIPS_PER_REP = 4
CLIP_LENGTH   = 200

PRESETS = {
    "small": {"stride": 10, "subsample_factor": 10},
    "full":  {"stride": 1,  "subsample_factor": 1},
}

window_len       = 400
files            = ["Ninapro Data/s1/S1_A1_E1.mat",
                    "Ninapro Data/s1/S1_A1_E2.mat",
                    "Ninapro Data/s1/S1_A1_E3.mat"]
stride           = PRESETS[PRESET]["stride"]
subsample_factor = PRESETS[PRESET]["subsample_factor"]
smooth_window    = 21 if stride == 1 else 3

rest_tag         = f"_rest{REST_MODE}" if INCLUDE_REST else ""
cache_train      = f"train_set_{window_len}_all_s{stride}_sf{subsample_factor}{rest_tag}.npy"
cache_test_raw   = f"test_set_raw_{window_len}_all_s{stride}_sf{subsample_factor}{rest_tag}.npy"
cache_train_raw  = f"train_set_raw_{window_len}_all_s{stride}_sf{subsample_factor}{rest_tag}.npy"

if not Path(cache_train).exists() or not Path(cache_test_raw).exists():
    train_set, raw_test_set = load_data(
        files, window_len=window_len, feature="all", save=True, show_data=False,
        stride=stride, subsample_factor=subsample_factor,
        include_rest=INCLUDE_REST, rest_mode=REST_MODE,
    )
else:
    train_set    = np.load(cache_train)
    raw_test_set = np.load(cache_test_raw)

raw_train_set = np.load(cache_train_raw) if Path(cache_train_raw).exists() else None

test_set = sample_temporal_clips(raw_test_set, clips_per_rep=CLIPS_PER_REP, clip_length=CLIP_LENGTH)
clip_ids = test_set[:, -1].astype(int)
test_set = test_set[:, :-1]
y_test   = test_set[:, -1]

print(f"train: {train_set.shape}, test: {test_set.shape}, preset={PRESET}")
if raw_train_set is not None:
    print(f"raw_train_set: {raw_train_set.shape}")

def evaluate(name, fn, *args, **kwargs):
    raw_acc, preds = fn(*args, **kwargs, show=False, save=False, return_predictions=True)
    smoothed_acc = np.mean(smooth_predictions(preds, clip_ids, window_size=smooth_window) == y_test)
    print(f"{name}: raw={raw_acc:.4f}  smoothed={smoothed_acc:.4f}")
    return smoothed_acc

evaluate(f"[CONTROL] LDA_v2", sklearn_LDA_v2, train_set, test_set)
evaluate(f"[TEST]    {TEST_NAME}", TEST_FN, train_set, test_set)
