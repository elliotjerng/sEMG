from helper_fn import split, plot_accuracy
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
import torch.nn as nn
import torch.optim as optim
import torch
import numpy as np
import matplotlib.pyplot as plt
import math





def weight_changes(initial_params, trained_params):
    """
    initial weights vs trained weights plot for all layers

    """
    #@title What fraction of parameters flip sign?
    for key in initial_params:
        n_weights=initial_params[key].numel()
        n_flip = (initial_params[key].sign()*trained_params[key].sign()<0).count_nonzero().item()
        print(key + ' flipped: % .2f%% (%d/%d)' %(100*n_flip/n_weights, n_flip, n_weights))

    for key in initial_params:
        n_weights=initial_params[key].numel()
        n_changed = (initial_params[key] != trained_params[key]).count_nonzero().item()
        print(key + ' changed: % .2f%% (%d/%d)' %(100*n_changed/n_weights, n_changed, n_weights))

    # (plot suppressed)

def run_MLP(train_set, test_set, model_config, show=True, save=False, return_predictions=False):
    X, y, X_test, y_test = split(train_set, test_set)

    model_config = {"paper_config": paper_config, "my_config": my_config}[model_config]

    # model params
    in_features = X.shape[1]
    out_features = len(np.unique(y))  # 52 movement classes (labels 1-52, no class 0)

    numpy_y_test = y_test
    min_label = int(y.min())  # 0 when rest included, 1 when movement-only
    y = y - min_label
    y_test = y_test - min_label

    # reformat data
    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.long)
    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_test = torch.tensor(y_test, dtype=torch.long)
    train_dataset = TensorDataset(X, y)
    test_dataset = TensorDataset(X_test, y_test)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    # params
    model = model_config(in_features=in_features, h1=512, h2=512, out_features=out_features, batch_size=32)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    loss_function = nn.CrossEntropyLoss()
    epochs = 10
    losses = []

    # record initial params
    initial_params = model.record_params()

    # train
    pbar = tqdm(range(epochs), desc="Training MLP", ncols=80, leave=True)
    for _ in pbar:
        model.train()
        for data, target in train_loader:
            optimizer.zero_grad()
            output = model(data)
            loss = loss_function(output, target)
            losses.append(loss.item())
            loss.backward()
            optimizer.step()
        pbar.set_postfix(loss=f"{losses[-1]:.4f}")

    # plt.plot(losses)
    # plt.title("Loss")
    # plt.show()
    # plt.close()

    trained_params = model.record_params()

    weight_changes(initial_params, trained_params)

    # test
    predictions = []
    model.eval()
    with torch.no_grad():
        for data, target in tqdm(test_loader, desc="Testing MLP", ncols=80, leave=False):
            output = model(data)
            pred = output.argmax(dim=1, keepdim=True)
            pred = pred.squeeze().tolist()
            predictions.extend(pred)

    predictions = np.array(predictions) + min_label
    acc = plot_accuracy(f"MLP_{model_config}.png", predictions, numpy_y_test, show, save)
    if return_predictions:
        return acc, predictions
    return acc


class paper_config(nn.Module):
    def __init__ (self, in_features=180, h1=512, h2=None, out_features = 12, batch_size = 32):
        super().__init__()

        self.w1 = nn.Linear(in_features, h1)
        self.out = nn.Linear(h1, out_features)

        self.sigmoid = nn.Sigmoid()

        self.init_weights = self.record_params(calc_sign=False)



    def forward(self, x):
        x = self.w1(x)
        x = self.sigmoid(x)

        x = self.out(x)

        return x

    def record_params(self, calc_sign: bool = True, print_sign: bool = False):
        """Save the network weights/biases for all nn.Linear layers."""
        recorded_params = {}

        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                recorded_params[f"{name}.weight"] = module.weight.detach().cpu().clone()
                if module.bias is not None:
                    recorded_params[f"{name}.bias"] = module.bias.detach().cpu().clone()

        if calc_sign:
            for name, cur_data in recorded_params.items():
                frac_pos = 100 * (torch.sum(cur_data > 0).item() / cur_data.numel())
                frac_zero = 100 * (torch.sum(cur_data == 0).item() / cur_data.numel())
                frac_neg = 100 * (torch.sum(cur_data < 0).item() / cur_data.numel())
                print(f"{name}: Positive: {frac_pos:.2f}%; Negative: {frac_neg:.2f}%; Zero: {frac_zero:.2f}%")

        return recorded_params

class my_config(nn.Module):
    def __init__ (self, in_features=180, h1=512, h2=512, out_features = 12, batch_size = 32):
        super().__init__()

        self.w1 = nn.Linear(in_features, h1)
        self.w2 = nn.Linear(h1, h2)
        self.out = nn.Linear(h2, out_features)

        self.relu = nn.ReLU()

        self.init_weights = self.record_params(calc_sign=False)

    def forward(self, x):
        x = self.w1(x)
        x = self.relu(x)

        x = self.w2(x)
        x = self.relu(x)

        x = self.out(x)

        return x

    def record_params(self, calc_sign: bool = True, print_sign: bool = False):
        """Save the network weights/biases for all nn.Linear layers."""
        recorded_params = {}

        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                recorded_params[f"{name}.weight"] = module.weight.detach().cpu().clone()
                if module.bias is not None:
                    recorded_params[f"{name}.bias"] = module.bias.detach().cpu().clone()

        if calc_sign:
            for name, cur_data in recorded_params.items():
                frac_pos = 100 * (torch.sum(cur_data > 0).item() / cur_data.numel())
                frac_zero = 100 * (torch.sum(cur_data == 0).item() / cur_data.numel())
                frac_neg = 100 * (torch.sum(cur_data < 0).item() / cur_data.numel())
                print(f"{name}: Positive: {frac_pos:.2f}%; Negative: {frac_neg:.2f}%; Zero: {frac_zero:.2f}%")

        return recorded_params


# ── v2 / v3 additions ─────────────────────────────────────────────────────────

class deep_mlp(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(1024, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, out_features),
        )

    def forward(self, x):
        return self.net(x)


def run_MLP_v2(train_set, test_set, epochs=100, show=False, save=False, return_predictions=False):
    """Deep MLP: 4 layers, BN+Dropout, cosine LR, label smoothing."""
    X, y, X_test, y_test = split(train_set, test_set)

    in_features  = X.shape[1]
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

    model     = deep_mlp(in_features, out_features)
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn   = nn.CrossEntropyLoss(label_smoothing=0.1)

    last_loss = [0.0]
    pbar = tqdm(range(epochs), desc="Training MLP_v2", ncols=80, leave=True)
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
        for data, _ in tqdm(test_loader, desc="Testing MLP_v2", ncols=80, leave=False):
            pred = model(data).argmax(dim=1).tolist()
            predictions.extend(pred if isinstance(pred, list) else [pred])

    predictions = np.array(predictions) + min_label
    acc = plot_accuracy("MLP_v2", predictions, numpy_y_test, show, save)
    if return_predictions:
        return acc, predictions
    return acc


class _ResMLPBlock(nn.Module):
    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.BatchNorm1d(dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.BatchNorm1d(dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + self.net(x)


class res_mlp(nn.Module):
    def __init__(self, in_features, out_features, dim=512, n_blocks=4, dropout=0.1):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(in_features, dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(),
        )
        self.blocks = nn.Sequential(*[_ResMLPBlock(dim, dropout) for _ in range(n_blocks)])
        self.head = nn.Linear(dim, out_features)

    def forward(self, x):
        return self.head(self.blocks(self.embed(x)))


def run_MLP_v3(train_set, test_set, epochs=100, show=False, save=False, return_predictions=False):
    """Residual MLP: skip connections, lighter dropout (0.1), wider expansion in each block."""
    X, y, X_test, y_test = split(train_set, test_set)

    in_features  = X.shape[1]
    out_features = len(np.unique(y))
    numpy_y_test = y_test
    min_label    = int(y.min())
    y      = y      - min_label
    y_test = y_test - min_label

    X      = torch.tensor(X,      dtype=torch.float32)
    y      = torch.tensor(y,      dtype=torch.long)
    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_test = torch.tensor(y_test, dtype=torch.long)
    train_loader = DataLoader(TensorDataset(X, y),           batch_size=128, shuffle=True)
    test_loader  = DataLoader(TensorDataset(X_test, y_test), batch_size=128, shuffle=False)

    model     = res_mlp(in_features, out_features)
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn   = nn.CrossEntropyLoss(label_smoothing=0.05)

    last_loss = [0.0]
    pbar = tqdm(range(epochs), desc="Training MLP_v3", ncols=80, leave=True)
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
        for data, _ in tqdm(test_loader, desc="Testing MLP_v3", ncols=80, leave=False):
            pred = model(data).argmax(dim=1).tolist()
            predictions.extend(pred if isinstance(pred, list) else [pred])

    predictions = np.array(predictions) + min_label
    acc = plot_accuracy("MLP_v3", predictions, numpy_y_test, show, save)
    if return_predictions:
        return acc, predictions
    return acc
