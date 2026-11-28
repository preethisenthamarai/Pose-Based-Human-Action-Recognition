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


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_checkpoint(model, path=config.MODEL_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "actions": config.ACTIONS,
                "window": config.WINDOW}, path)


def load_checkpoint(path=config.MODEL_PATH, device=None):
    device = device or get_device()
    if not path.exists():
        raise FileNotFoundError(
            f"No trained model found at {path}.\n"
            "Run the training step first:  python main.py train")
    ckpt = torch.load(path, map_location=device)
    model = LSTMNet(n_classes=len(ckpt["actions"])).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt["actions"]
