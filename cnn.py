from helper_fn import split, plot_accuracy
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
import torch.nn as nn
import torch.optim as optim
import torch
import numpy as np


def run_CNN(train_set, test_set, model_config="basic", show=True, save=False, return_predictions=False):
    X, y, X_test, y_test = split(train_set, test_set)

    out_features = len(np.unique(y))

    numpy_y_test = y_test
    min_label = int(y.min())  # 0 when rest included, 1 when movement-only
    y = y - min_label
    y_test = y_test - min_label

    # TensorDataset requires tensors; explicit float32/long dtypes avoid dtype mismatch
    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.long)
    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_test = torch.tensor(y_test, dtype=torch.long)
    train_loader = DataLoader(TensorDataset(X, y), batch_size=32, shuffle=True)
    test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=32, shuffle=False)

    configs = {"basic": basic_cnn, "electrode": electrode_cnn, "2d": cnn_2d}
    model = configs[model_config](out_features=out_features)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    loss_function = nn.CrossEntropyLoss()
    epochs = 50

    last_loss = [0.0]
    pbar = tqdm(range(epochs), desc=f"Training CNN ({model_config})", ncols=80, leave=True)
    for _ in pbar:
        model.train()
        for data, target in train_loader:
            optimizer.zero_grad()
            output = model(data)
            loss = loss_function(output, target)
            loss.backward()
            optimizer.step()
            last_loss[0] = loss.item()
        pbar.set_postfix(loss=f"{last_loss[0]:.4f}")

    predictions = []
    model.eval()
    with torch.no_grad():
        for data, target in tqdm(test_loader, desc=f"Testing CNN ({model_config})", ncols=80, leave=False):
            output = model(data)
            pred = output.argmax(dim=1).tolist()
            predictions.extend(pred if isinstance(pred, list) else [pred])

    predictions = np.array(predictions) + min_label
    acc = plot_accuracy(f"CNN_{model_config}", predictions, numpy_y_test, show, save)
    if return_predictions:
        return acc, predictions
    return acc


class basic_cnn(nn.Module):
    def __init__(self, out_features=52):
        super().__init__()
        # Input reshaped to (batch, 10, 18): 10 EMG channels x 18 features each
        # Convolves across the 18-feature dimension (heterogeneous — MAV, VAR, WL, HIST, CC)
        self.conv1 = nn.Conv1d(in_channels=10, out_channels=32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(32)
        self.bn2 = nn.BatchNorm1d(64)
        self.pool = nn.AdaptiveAvgPool1d(4)
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(64 * 4, out_features)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = x.view(x.size(0), 10, -1)          # (batch, 10, 18)
        x = self.relu(self.bn1(self.conv1(x)))  # (batch, 32, 18)
        x = self.relu(self.bn2(self.conv2(x)))  # (batch, 64, 18)
        x = self.pool(x)                         # (batch, 64, 4)
        x = self.dropout(x.view(x.size(0), -1)) # (batch, 256)
        return self.fc(x)                        # (batch, out_features)


class electrode_cnn(nn.Module):
    def __init__(self, out_features=52):
        super().__init__()
        # Input reshaped to (batch, 18, 10): 18 features as channels, 10 electrodes as sequence
        # Convolves across electrode positions — physically meaningful (adjacent electrodes correlate)
        self.conv1 = nn.Conv1d(in_channels=18, out_channels=64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.pool = nn.AdaptiveAvgPool1d(4)
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(128 * 4, out_features)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = x.view(x.size(0), 18, 10)          # (batch, 18 features, 10 electrodes)
        x = self.relu(self.bn1(self.conv1(x)))  # (batch, 64, 10)
        x = self.relu(self.bn2(self.conv2(x)))  # (batch, 128, 10)
        x = self.pool(x)                         # (batch, 128, 4)
        x = self.dropout(x.view(x.size(0), -1)) # (batch, 512)
        return self.fc(x)                        # (batch, out_features)


class cnn_2d(nn.Module):
    def __init__(self, out_features=52):
        super().__init__()
        # Input reshaped to (batch, 1, 10, 18): 2D view over electrodes x features
        # Conv2d captures both cross-electrode and cross-feature-group patterns
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(64 * 4 * 4, out_features)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = x.view(x.size(0), 1, 10, 18)       # (batch, 1, 10 electrodes, 18 features)
        x = self.relu(self.bn1(self.conv1(x)))  # (batch, 32, 10, 18)
        x = self.relu(self.bn2(self.conv2(x)))  # (batch, 64, 10, 18)
        x = self.pool(x)                         # (batch, 64, 4, 4)
        x = self.dropout(x.view(x.size(0), -1)) # (batch, 1024)
        return self.fc(x)                        # (batch, out_features)


# ── v2 additions ──────────────────────────────────────────────────────────────

class ResBlock1d(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1)
        self.bn1   = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=1)
        self.bn2   = nn.BatchNorm1d(out_ch)
        self.relu  = nn.ReLU()
        self.skip  = nn.Sequential(nn.Conv1d(in_ch, out_ch, 1), nn.BatchNorm1d(out_ch)) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        residual = self.skip(x)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return self.relu(x + residual)


class ResBlock2d(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.bn1   = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.bn2   = nn.BatchNorm2d(out_ch)
        self.relu  = nn.ReLU()
        self.skip  = nn.Sequential(nn.Conv2d(in_ch, out_ch, 1), nn.BatchNorm2d(out_ch)) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        residual = self.skip(x)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return self.relu(x + residual)


class cnn_electrode_resnet(nn.Module):
    def __init__(self, out_features=52):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(18, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
        )
        self.res1    = ResBlock1d(128, 256)
        self.res2    = ResBlock1d(256, 256)
        self.pool    = nn.AdaptiveAvgPool1d(4)
        self.dropout = nn.Dropout(0.4)
        self.fc      = nn.Linear(256 * 4, out_features)

    def forward(self, x):
        x = x.view(x.size(0), 18, 10)   # (batch, 18 features, 10 electrodes)
        x = self.stem(x)
        x = self.res1(x)
        x = self.res2(x)
        x = self.pool(x)
        x = self.dropout(x.view(x.size(0), -1))
        return self.fc(x)


class cnn_2d_resnet(nn.Module):
    def __init__(self, out_features=52):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )
        self.res1    = ResBlock2d(64, 128)
        self.res2    = ResBlock2d(128, 256)
        self.pool    = nn.AdaptiveAvgPool2d((2, 2))
        self.dropout = nn.Dropout(0.4)
        self.fc      = nn.Linear(256 * 4, out_features)

    def forward(self, x):
        x = x.view(x.size(0), 1, 10, 18)  # (batch, 1, 10 electrodes, 18 features)
        x = self.stem(x)
        x = self.res1(x)
        x = self.res2(x)
        x = self.pool(x)
        x = self.dropout(x.view(x.size(0), -1))
        return self.fc(x)


def _run_cnn_v2(model, train_set, test_set, name, epochs=100, show=False, save=False, return_predictions=False):
    X, y, X_test, y_test = split(train_set, test_set)

    out_features = len(np.unique(y))
    numpy_y_test = y_test
    min_label    = int(y.min())
    y      = y      - min_label
    y_test = y_test - min_label

    X      = torch.tensor(X,      dtype=torch.float32)
    y      = torch.tensor(y,      dtype=torch.long)
    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_test = torch.tensor(y_test, dtype=torch.long)
    train_loader = DataLoader(TensorDataset(X, y),           batch_size=64, shuffle=True)
    test_loader  = DataLoader(TensorDataset(X_test, y_test), batch_size=64, shuffle=False)

    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn   = nn.CrossEntropyLoss(label_smoothing=0.1)

    last_loss = [0.0]
    pbar = tqdm(range(epochs), desc=f"Training {name}", ncols=80, leave=True)
    for _ in pbar:
        model.train()
        for data, target in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(data), target)
            loss.backward()
            optimizer.step()
            last_loss[0] = loss.item()
        scheduler.step()
        pbar.set_postfix(loss=f"{last_loss[0]:.4f}")

    predictions = []
    model.eval()
    with torch.no_grad():
        for data, _ in tqdm(test_loader, desc=f"Testing {name}", ncols=80, leave=False):
            pred = model(data).argmax(dim=1).tolist()
            predictions.extend(pred if isinstance(pred, list) else [pred])

    predictions = np.array(predictions) + min_label
    acc = plot_accuracy(name, predictions, numpy_y_test, show, save)
    if return_predictions:
        return acc, predictions
    return acc


def run_CNN_electrode_v2(train_set, test_set, epochs=100, show=False, save=False, return_predictions=False):
    """Electrode CNN with residual blocks, cosine LR, label smoothing."""
    out_features = len(np.unique(train_set[:, -1]))
    return _run_cnn_v2(cnn_electrode_resnet(out_features), train_set, test_set,
                       "CNN_electrode_v2", epochs, show, save, return_predictions)


def run_CNN_2d_v2(train_set, test_set, epochs=100, show=False, save=False, return_predictions=False):
    """2D CNN with residual blocks, cosine LR, label smoothing."""
    out_features = len(np.unique(train_set[:, -1]))
    return _run_cnn_v2(cnn_2d_resnet(out_features), train_set, test_set,
                       "CNN_2d_v2", epochs, show, save, return_predictions)
