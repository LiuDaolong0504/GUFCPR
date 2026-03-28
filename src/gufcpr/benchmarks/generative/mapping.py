from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.kernel_ridge import KernelRidge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


@dataclass
class SklearnMapper:
    name: str
    model: object

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        self.model.fit(x, y)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict(x)


class SVRLatentMapper:
    """SVR baseline with PCA target compression for tractable 4096-d output mapping."""

    def __init__(self, latent_dim: int = 64):
        self.latent_dim = latent_dim
        self.x_scaler = StandardScaler()
        self.y_scaler = StandardScaler()
        self.y_pca = PCA(n_components=latent_dim, random_state=42)
        self.reg = Pipeline(
            steps=[
                (
                    "svr_latent",
                    SVR(C=4.0, epsilon=0.02, kernel="rbf", gamma="scale"),
                )
            ]
        )

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        xz = self.x_scaler.fit_transform(x)
        yz = self.y_scaler.fit_transform(y)
        z = self.y_pca.fit_transform(yz)
        # Train one SVR per latent dimension to avoid 4096 independent models.
        self.reg = np.array([SVR(C=4.0, epsilon=0.02, kernel="rbf", gamma="scale") for _ in range(z.shape[1])], dtype=object)
        for i in range(z.shape[1]):
            self.reg[i].fit(xz, z[:, i])

    def predict(self, x: np.ndarray) -> np.ndarray:
        xz = self.x_scaler.transform(x)
        z_pred = np.column_stack([m.predict(xz) for m in self.reg])
        yz_pred = self.y_pca.inverse_transform(z_pred)
        return self.y_scaler.inverse_transform(yz_pred)


def build_mapper(method: str) -> SklearnMapper:
    method = method.lower()
    if method == "krr":
        model = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("krr", KernelRidge(alpha=1.0, kernel="rbf", gamma=5e-3)),
            ]
        )
        return SklearnMapper(name="KernelRidge", model=model)

    if method == "svr":
        model = SVRLatentMapper(latent_dim=64)
        return SklearnMapper(name="SVR", model=model)

    if method == "mlp":
        model = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "mlp",
                    MLPRegressor(
                        hidden_layer_sizes=(1024, 1024),
                        activation="relu",
                        solver="adam",
                        alpha=1e-4,
                        batch_size=32,
                        learning_rate_init=1e-3,
                        max_iter=1000,
                        random_state=42,
                        verbose=False,
                    ),
                ),
            ]
        )
        return SklearnMapper(name="MLPRegressor", model=model)

    raise ValueError(f"Unsupported mapping baseline: {method}")
