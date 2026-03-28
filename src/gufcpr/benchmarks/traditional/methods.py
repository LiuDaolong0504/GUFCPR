from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.cross_decomposition import CCA
from sklearn.linear_model import Ridge
from sklearn.metrics.pairwise import pairwise_kernels
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class DirectStandardization:
    def __init__(self):
        self.coef_: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        x_aug = np.hstack([x, np.ones((x.shape[0], 1), dtype=x.dtype)])
        self.coef_ = np.linalg.pinv(x_aug) @ y

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("Model not fitted")
        x_aug = np.hstack([x, np.ones((x.shape[0], 1), dtype=x.dtype)])
        return x_aug @ self.coef_


class PiecewiseDirectStandardization:
    def __init__(self, half_window: int = 8, alpha: float = 10.0):
        self.half_window = half_window
        self.alpha = alpha
        self.models: list[Ridge] = []

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        n_feat = y.shape[1]
        self.models = []
        for j in range(n_feat):
            lo = max(0, j - self.half_window)
            hi = min(n_feat, j + self.half_window + 1)
            reg = Ridge(alpha=self.alpha)
            reg.fit(x[:, lo:hi], y[:, j])
            self.models.append(reg)

    def predict(self, x: np.ndarray) -> np.ndarray:
        if not self.models:
            raise RuntimeError("Model not fitted")
        n = x.shape[0]
        n_feat = len(self.models)
        out = np.empty((n, n_feat), dtype=np.float32)
        for j, reg in enumerate(self.models):
            lo = max(0, j - self.half_window)
            hi = min(n_feat, j + self.half_window + 1)
            out[:, j] = reg.predict(x[:, lo:hi])
        return out


class CCAMapping:
    def __init__(self, n_components: int = 64, alpha: float = 1.0):
        self.n_components = n_components
        self.alpha = alpha
        self.x_scaler = StandardScaler()
        self.y_scaler = StandardScaler()
        self.cca: CCA | None = None
        self.reg: Ridge | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        xz = self.x_scaler.fit_transform(x)
        yz = self.y_scaler.fit_transform(y)
        n_comp = min(self.n_components, xz.shape[1], yz.shape[1], xz.shape[0] - 1)
        self.cca = CCA(n_components=n_comp, max_iter=2000)
        x_c, y_c = self.cca.fit_transform(xz, yz)
        self.reg = Ridge(alpha=self.alpha)
        self.reg.fit(x_c, y_c)

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.cca is None or self.reg is None:
            raise RuntimeError("Model not fitted")
        xz = self.x_scaler.transform(x)
        x_c, _ = self.cca.transform(xz, np.zeros((len(xz), self.cca.n_components)))
        y_c_hat = self.reg.predict(x_c)
        # Approximate inverse projection with pseudo-inverse on canonical weights.
        y_weights = self.cca.y_weights_
        y_scores = y_c_hat
        yz_hat = y_scores @ np.linalg.pinv(y_weights)
        return self.y_scaler.inverse_transform(yz_hat)


@dataclass
class TCAConfig:
    n_components: int = 64
    mu: float = 1.0
    kernel: str = "rbf"
    gamma: float = 1e-3


class TCAMapping:
    """TCA alignment + latent mapping + linear reconstruction baseline."""

    def __init__(self, cfg: TCAConfig):
        self.cfg = cfg
        self.x_scaler = StandardScaler()
        self.y_scaler = StandardScaler()
        self.a_: np.ndarray | None = None
        self.x_ref_: np.ndarray | None = None
        self.map_z_: Ridge | None = None
        self.dec_y_: Ridge | None = None

    def _kernel(self, x: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
        return pairwise_kernels(x, y, metric=self.cfg.kernel, gamma=self.cfg.gamma)

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        xs = self.x_scaler.fit_transform(x)
        yt = self.y_scaler.fit_transform(y)

        n = xs.shape[0]
        x_all = np.vstack([xs, yt])
        self.x_ref_ = x_all
        k = self._kernel(x_all)

        e = np.vstack([np.ones((n, 1)) / n, -np.ones((n, 1)) / n])
        m = e @ e.T
        h = np.eye(2 * n) - (1.0 / (2 * n)) * np.ones((2 * n, 2 * n))

        left = k @ m @ k + self.cfg.mu * np.eye(2 * n)
        right = k @ h @ k
        eigvals, eigvecs = np.linalg.eig(np.linalg.pinv(left) @ right)

        idx = np.argsort(-eigvals.real)
        a = eigvecs[:, idx[: self.cfg.n_components]].real
        self.a_ = a

        z = k @ a
        z_src, z_tgt = z[:n], z[n:]

        self.map_z_ = Ridge(alpha=1.0)
        self.map_z_.fit(z_src, z_tgt)

        self.dec_y_ = Ridge(alpha=1.0)
        self.dec_y_.fit(z_tgt, yt)

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.a_ is None or self.x_ref_ is None or self.map_z_ is None or self.dec_y_ is None:
            raise RuntimeError("Model not fitted")
        xs = self.x_scaler.transform(x)
        kx = self._kernel(xs, self.x_ref_)
        z_src = kx @ self.a_
        z_tgt_hat = self.map_z_.predict(z_src)
        yz_hat = self.dec_y_.predict(z_tgt_hat)
        return self.y_scaler.inverse_transform(yz_hat)


def build_method(name: str):
    name = name.lower()
    if name == "ds":
        return DirectStandardization()
    if name == "pds":
        return PiecewiseDirectStandardization()
    if name == "cca":
        return CCAMapping(n_components=64)
    if name == "tca":
        return TCAMapping(TCAConfig(n_components=64, mu=1.0, kernel="rbf", gamma=1e-3))
    raise ValueError(f"Unsupported method: {name}")
