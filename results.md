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

## Pending
- Isolate movement-only accuracy for rest-original/balanced conditions to get a fair comparison
