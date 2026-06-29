import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm


class CNN_LSTM(nn.Module):
    def __init__(self, out_features, hidden=128, n_layers=2):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        # CNN output: 64*2*2 = 256 per timestep
        # bidirectional=True → LSTM output is hidden*2 per timestep
        self.lstm = nn.LSTM(input_size=256, hidden_size=hidden,
                            num_layers=n_layers, dropout=0.2,
                            batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden * 2, out_features)

    def forward(self, x):
        # x: (batch, seq, 180)
        batch, seq, _ = x.shape
        x = x.view(batch * seq, 1, 10, 18)   # (B*T, 1, 10, 18)
        x = self.cnn(x)                        # (B*T, 64, 2, 2)
        x = x.view(batch, seq, -1)             # (B, T, 256)
        x, _ = self.lstm(x)                    # (B, T, hidden*2)
        return self.fc(x)                      # (B, T, num_classes)


def generate_training_clips(raw_train_set, clip_length=200, stride=20):
    """Sliding-window clip generation from temporal training data.

    Returns (N, clip_length, 181) — last column is movement label, rep label dropped.
    """
    rep_col = raw_train_set[:, -1].astype(int)
    clips = []
    for rep in sorted(np.unique(rep_col)):
        windows = raw_train_set[rep_col == rep, :-1]   # drop rep label → (n, 181)
        n = len(windows)
        for start in range(0, n - clip_length + 1, stride):
            clips.append(windows[start:start + clip_length])
    return np.stack(clips).astype(np.float32)   # (N, clip_length, 181)


def run_CNN_LSTM(train_set, test_set, raw_train_set,
                 seq_len=200, clip_stride=20, epochs=50,
                 show=False, save=False, return_predictions=False):
    """CNN-LSTM trained on sliding-window temporal clips; evaluates on sequential test windows.

    train_set:     (N, 181) — determines num_classes and min_label
    test_set:      (M, 181) — sequential windows in clip order, last col = movement label
    raw_train_set: (K, 182) — temporal training windows with backward-filled rep labels last
    """
    min_label    = int(train_set[:, -1].min())
    out_features = len(np.unique(train_set[:, -1]))

    # ── training clips via sliding window ─────────────────────────────────────
    raw_clips = generate_training_clips(raw_train_set, clip_length=seq_len, stride=clip_stride)
    # raw_clips: (N, seq, 181) — last col is movement label

    y_tr_all = raw_clips[:, :, -1]    # (N, seq) movement labels (raw, 0=rest)
    X_tr_all = raw_clips[:, :, :-1]   # (N, seq, 180) features

    # Filter clips where >50% of windows are rest (label=0)
    rest_frac = (y_tr_all == 0).mean(axis=1)
    keep = rest_frac < 0.5
    X_tr = X_tr_all[keep]
    y_tr = (y_tr_all[keep] - min_label).astype(np.int64)
    print(f"Training clips: {len(raw_clips)} total → {keep.sum()} after rest filter "
          f"(removed {(~keep).sum()} rest-dominated)")

    # ── test clips: test_set is already in sequential clip order ──────────────
    n_te = len(test_set) // seq_len
    y_test_flat = test_set[:, -1]                                            # (M,) labels
    X_te = test_set[:, :-1].reshape(n_te, seq_len, 180).astype(np.float32)
    y_te = (y_test_flat - min_label).reshape(n_te, seq_len).astype(np.int64)

    # ── data loaders ──────────────────────────────────────────────────────────
    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr)),
        batch_size=16, shuffle=True,
    )
    test_loader = DataLoader(
        TensorDataset(torch.tensor(X_te), torch.tensor(y_te)),
        batch_size=16, shuffle=False,
    )

    # ── model, optimizer, scheduler ───────────────────────────────────────────
    model     = CNN_LSTM(out_features)
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn   = nn.CrossEntropyLoss(label_smoothing=0.1)

    # ── training ──────────────────────────────────────────────────────────────
    last_loss = [0.0]
    pbar = tqdm(range(epochs), desc="Training CNN_LSTM", ncols=80, leave=True)
    for _ in pbar:
        model.train()
        for data, target in train_loader:
            optimizer.zero_grad()
            out  = model(data)
            loss = loss_fn(out.reshape(-1, out_features), target.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            last_loss[0] = loss.item()
        scheduler.step()
        pbar.set_postfix(loss=f"{last_loss[0]:.4f}")

    # ── evaluation ────────────────────────────────────────────────────────────
    preds_list = []
    model.eval()
    with torch.no_grad():
        for data, _ in tqdm(test_loader, desc="Testing CNN_LSTM", ncols=80, leave=False):
            p = model(data).argmax(dim=-1)   # (batch, seq)
            preds_list.extend(p.reshape(-1).tolist())

    predictions = np.array(preds_list) + min_label   # (M,) flat
    acc = float((predictions == y_test_flat).mean())

    if return_predictions:
        return acc, predictions
    return acc
