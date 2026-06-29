# sEMG Classification Results

All runs: subject S1, window_len=400, features=all (MAV, VAR, WL, HIST×10, CC×5 = 18/channel × 10 channels = 180 features), train/test split by repetition number, test capped at 1000 samples, all 52 classes (3 exercise groups).

---

## Small dataset
**Settings:** stride=10, subsample_factor=10 | **Train:** ~906 samples | **Test:** 1000 samples

| Classifier | Details | Accuracy |
|---|---|---|
| k-NN (sklearn) | k=3, euclidean | 40.0% |
| k-NN (scratch) | k=3, euclidean | 43.8% |
| MLP (paper) | 1 hidden layer (512), sigmoid, 10 epochs | 49.8% |
| MLP (mod) | 2 hidden layers (512, 512), ReLU, 10 epochs | 53.9% |
| CNN (basic) | Conv1d over features, 10 epochs, no BN/Dropout | 43.2% |
| CNN (basic) v2 | Conv1d over features, BatchNorm + Dropout, 50 epochs | 50.8% |
| CNN (electrode) | Conv1d over electrodes, BatchNorm + Dropout, 50 epochs | **52.4%** |
| CNN (2D) | Conv2d over electrodes×features, BatchNorm + Dropout, 50 epochs | 48.3% |
| Hier. oracle | Perfect Stage 1 + sklearn MLP Stage 2 | 54.1% |
| Hier. MLP | sklearn MLP Stage 1 + sklearn MLP Stage 2 | 48.2% |
| Hier. CNN S2 | sklearn MLP Stage 1 + CNN Stage 2 | 39.4% |

**Best:** Hier. oracle 54.1% (ceiling) | MLP (mod) 53.9% (trained) | CNN (electrode) 52.4%

---

## Full dataset
**Settings:** stride=1, subsample_factor=1 | **Train:** ~90,671 samples | **Test:** 1000 samples

| Classifier | Details | Accuracy |
|---|---|---|
| k-NN (sklearn) | k=3, euclidean | 56.4% |
| k-NN (scratch) | k=3, euclidean | 56.6% |
| MLP (paper) | 1 hidden layer (512), sigmoid, 10 epochs | 65.1% |
| MLP (mod) | 2 hidden layers (512, 512), ReLU, 10 epochs | 63.1% |
| CNN (basic) | Conv1d over features, 10 epochs, no BN/Dropout | 61.4% |
| CNN (basic) v2 | Conv1d over features, BatchNorm + Dropout, 50 epochs | 66.4% |
| CNN (electrode) | Conv1d over electrodes, BatchNorm + Dropout, 50 epochs | 67.7% |
| CNN (2D) | Conv2d over electrodes×features, BatchNorm + Dropout, 50 epochs | **68.5%** |
| Hier. oracle | Perfect Stage 1 + sklearn MLP Stage 2 | 70.0% |
| Hier. MLP | sklearn MLP Stage 1 + sklearn MLP Stage 2 | 61.7% |
| Hier. CNN S2 | sklearn MLP Stage 1 + CNN Stage 2 | 63.8% |
| Hier. MLP S2 | sklearn MLP Stage 1 + MLP (mod) Stage 2 | 62.5% |
| Hier. LDA S2 | sklearn MLP Stage 1 + sklearn LDA Stage 2 | 58.4% |
| Hier. kNN S2 | sklearn MLP Stage 1 + sklearn k-NN Stage 2 | 56.0% |

**Best:** Hier. oracle 70.0% (ceiling) | CNN (2D) 68.5% (trained)

---

---

## Small dataset — with rest (label 0)
**Settings:** stride=10, subsample_factor=10 | **Test:** 1000 samples (includes rest) | **Classes:** 53

| Classifier | Details | Train samples | Overall acc | Note |
|---|---|---|---|---|
| CNN (2D) no-rest | Baseline, 52 classes | 906 | 48.3% | movement-only, reference |
| CNN (2D) rest-original | ~50% rest in train+test | 2545 | **72.7%** | inflated — ~50% of test is easy rest samples |
| Hier. rest-original | 4-way S1 (rest/E1/E2/E3) + MLP S2, S1 acc=86.0% | 2545 | 72.6% | matches flat CNN; rest group assigned directly |
| CNN (2D) rest-balanced | rest sampled to avg per class (~349) | 941 | 53.2% | modest boost over no-rest |
| Hier. rest-balanced | same structure, S1 acc=84.3% | 941 | 49.4% | data starvation hurts S2 again |

**Caution on rest-original accuracy:** test set is also ~50% rest. Since rest is a single trivially-separable class, overall accuracy is inflated relative to movement-only runs. True movement classification performance is better measured by filtering to movement samples only, or comparing to the no-rest baseline on movements.

**Best (movements only):** CNN (2D) no-rest 48.3% | rest-balanced 53.2% (slight lift, rest included without dominating)

## Full dataset — with rest (balanced)
**Settings:** stride=1, subsample_factor=1 | **Train:** ~94,161 samples | **Test:** 1000 samples | **Classes:** 53 | Rest sampled to avg per class (~3490)

| Classifier | Details | Accuracy |
|---|---|---|
| CNN (2D) | Conv2d over electrodes×features, BatchNorm + Dropout, 50 epochs | 67.6% |
| Hier. (MLP) | sklearn MLP Stage 1 (acc=88.6%) + sklearn MLP Stage 2 | **64.7%** |

**vs. full dataset no-rest:** CNN (2D) 68.5%→67.6% (−0.9pp), Hier. MLP 61.7%→64.7% (+3.0pp)  
**Note:** Adding rest hurts CNN (2D) slightly but helps the hierarchical model — stronger Stage 1 (88.6% vs prior) likely improves exercise routing, partially offsetting S2 data dilution.

**Best (trained):** CNN (2D) 67.6%

---

## Full dataset — temporal clips + post-prediction smoothing (baseline)
**Settings:** stride=1, subsample_factor=1 | **Train:** ~94,161 samples (rest-balanced) | **Test:** 4,000 windows (4 clips × 200 windows × 5 reps, natural rest distribution) | **Classes:** 53  
**Smoothing:** sliding majority vote, window=21 predictions (~210ms)

| Classifier | Raw accuracy | Smoothed accuracy | Smoothing gain |
|---|---|---|---|
| LDA (sklearn) | 59.1% | 61.6% | +2.5pp |
| LinearSVC | 59.6% | 61.1% | +1.5pp |
| MLP (my_config) | 58.7% | 60.9% | +2.2pp |
| CNN (1D electrode) | 66.9% | 67.8% | +0.9pp |
| CNN (2D) | 66.9% | 67.3% | +0.4pp |
| **Hier. (MLP)** | **72.1%** | **73.7%** | **+1.6pp** |
| kNN (k=3) | 59.3% | 62.5% | +3.2pp |

**Note:** Test set includes rest at natural proportions (not balanced). 4,000 test windows vs. 1,000 in prior runs.  
**Best (smoothed):** Hier. (MLP) 73.7% | CNN (1D) 67.8% | CNN (2D) 67.3%

---

---

## v2 classifier development — reaching 90% smoothed accuracy
**Settings:** stride=1, sf=1, full dataset (94,161 train, 4,000 test), rest-balanced, temporal clips, smoothing window=21  
Goal: get each of the 7 classifiers to ≥90% smoothed accuracy using new v2 functions.

### LDA family (best version per variant)
| Variant | Raw | Smoothed | Notes |
|---|---|---|---|
| LDA_v2 (SVD, all 51 components) | 59.2% | 60.7% | baseline LDA ceiling |
| LDA_lw (Ledoit-Wolf shrinkage) | 59.3% | 61.0% | no improvement over SVD |
| QDA (reg_param=0.01) | 62.6% | 63.7% | per-class covariance helps |
| **PCA_QDA (n=51, reg=1e-4)** | **61.5%** | **64.8%** | best LDA-family result |
| PCA_QDA (n=120) | 55.2% | 56.3% | rank-deficient, worse |

**LDA ceiling: ~65% smoothed.** LDA/QDA family limited by Gaussian assumptions on 52-class EMG feature space.

### SVM family
| Variant | Raw | Smoothed | Notes |
|---|---|---|---|
| LinearSVC (baseline) | 59.6% | 61.1% | no kernel approximation |
| SVM_v2 (Nystroem RBF, n=500, γ=0.01, C=1) | 62.4% | 64.5% | first nonlinear attempt |
| SVM_v3 (Nystroem RBF, n=3000, γ=1/180, C=10) | 68.4% | 71.5% | large jump from better γ and more components |
| **SVM_v4 (Nystroem RBF, n=5000, γ=1/180, C=50)** | **70.0%** | **72.6%** | +1.1pp from 3k→5k — diminishing returns |
| SVM_v5 (RBFSampler, n=15000, γ=1/180, C=10) | — | — | killed after 3h — plateau confirmed |

**SVM ceiling: ~73% smoothed.** 500→3k components gave +7pp; 3k→5k gave only +1.1pp. Killed v5 early as plateau was clear.

### MLP family
| Variant | Epochs | Raw | Smoothed | Notes |
|---|---|---|---|---|
| MLP baseline (my_config) | 10 | 58.7% | 60.9% | 2-layer 512→512, sigmoid |
| MLP_v2 (deep) | 20 | 70.9% | 73.0% | 1024→1024→512, BN, dropout=0.3 |
| MLP_v2 (deep) | 50 | 73.6% | 76.0% | same — converged |
| **MLP_v2 (deep)** | **100** | **73.5%** | **76.1%** | same — fully converged at 50ep |
| MLP_v3 (residual) | 50 | 72.9% | 75.6% | ResBlocks, dropout=0.1, batch=128 |

**MLP ceiling: ~76% smoothed.** Model converges by 50 epochs; residual connections gave no benefit on pre-computed tabular features. Moving to CNN.

### CNN-LSTM
| Variant | Epochs | Stride | Raw | Smoothed | Notes |
|---|---|---|---|---|---|
| **CNN_LSTM (bidir, sliding window)** | **50** | **20** | **65.7%** | **65.7%** | smoothed == raw — LSTM already captures temporal context |

**CNN-LSTM ceiling: ~66% smoothed.** Bidirectional 2-layer LSTM with 128 hidden, sliding-window training clips (stride=20, rest-filtered). Smoothing adds nothing on top of LSTM sequence modeling.

## Pending
- Isolate movement-only accuracy for rest-original/balanced conditions to get a fair comparison
