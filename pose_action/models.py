"""Model definition and checkpoint helpers."""
import torch
import torch.nn as nn

from . import config


class LSTMNet(nn.Module):
    """2-layer LSTM classifier over a (T, 99) keypoint sequence."""

    def __init__(self, n_classes=len(config.ACTIONS), input_size=config.FEATURES,
                 hidden_size=config.HIDDEN_SIZE, num_layers=config.NUM_LAYERS,
                 dropout=config.DROPOUT):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers,
                            batch_first=True, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, n_classes)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(self.drop(out[:, -1]))


class Conv1DNet(nn.Module):
    """Small temporal convolution classifier over a (T, 99) keypoint sequence."""

    def __init__(self, n_classes=len(config.ACTIONS), input_size=config.FEATURES):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(input_size, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(64, 96, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(config.DROPOUT),
            nn.Linear(96, n_classes),
        )

    def forward(self, x):
        return self.net(x.transpose(1, 2))


class LinearWindowNet(nn.Module):
    """Torch inference wrapper for a fitted standardised logistic regression."""

    def __init__(self, mean, scale, coefficients, intercept):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))
        self.linear = nn.Linear(len(mean), len(intercept))
        with torch.no_grad():
            self.linear.weight.copy_(torch.as_tensor(coefficients, dtype=torch.float32))
            self.linear.bias.copy_(torch.as_tensor(intercept, dtype=torch.float32))

    def forward(self, x):
        x = x.flatten(start_dim=1)
        return self.linear((x - self.mean) / self.scale)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_checkpoint(model, path=None, model_type="lstm", extra=None):
    path = path or config.MODEL_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {"state_dict": model.state_dict(), "actions": config.ACTIONS,
                  "window": config.WINDOW, "model_type": model_type}
    if extra:
        checkpoint.update(extra)
    torch.save(checkpoint, path)


def load_checkpoint(path=config.MODEL_PATH, device=None):
    device = device or get_device()
    if not path.exists():
        raise FileNotFoundError(
            f"No trained model found at {path}.\n"
            "Run the training step first:  python main.py train")
    ckpt = torch.load(path, map_location=device)
    model_type = ckpt.get("model_type", "lstm")
    if model_type == "lstm":
        model = LSTMNet(n_classes=len(ckpt["actions"]))
    elif model_type == "cnn":
        model = Conv1DNet(n_classes=len(ckpt["actions"]))
    elif model_type == "linear":
        model = LinearWindowNet(
            ckpt["mean"], ckpt["scale"], ckpt["coefficients"], ckpt["intercept"])
    else:
        raise ValueError(f"Unsupported checkpoint model type: {model_type}")
    model = model.to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt["actions"]
