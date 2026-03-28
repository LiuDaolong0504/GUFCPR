from __future__ import annotations


DEFAULT_TARGETS = ["Naringin", "Paeoniflorin", "Amygdalin"]
DEFAULT_SENSORS = ["atp8000", "bruker"]
DEFAULT_MODELS = ["pls", "bp", "cnn", "cnn_lstm", "lstm_cnn"]


GLOBAL_DEFAULTS = {
    "val_ratio": 0.2,
    "random_state": 44,
    "print_every": 20,
}


MODEL_HPARAMS = {
    "pls": {
        "max_components": 100,
    },
    "bp": {
        "epochs": 200,
        "batch_size": 32,
        "lr": 1e-4,
        "use_scheduler": True,
    },
    "cnn": {
        "epochs": 200,
        "batch_size": 32,
        "lr": 1e-4,
        "use_scheduler": True,
    },
    "cnn_lstm": {
        "epochs": 200,
        "batch_size": 32,
        "lr": 1e-4,
        "use_scheduler": True,
    },
    "lstm_cnn": {
        "epochs": 200,
        "batch_size": 32,
        "lr": 1e-4,
        "use_scheduler": True,
    },
}
