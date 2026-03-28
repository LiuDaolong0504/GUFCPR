import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity
from scipy.spatial.distance import cdist
from scipy.linalg import sqrtm, svd
from scipy.signal import find_peaks
from umap import UMAP


def compute_mmd_fast(x, y, gamma=1.0, max_samples=500):
    if x.shape[0] > max_samples:
        x = x[np.random.choice(x.shape[0], max_samples, replace=False)]
    if y.shape[0] > max_samples:
        y = y[np.random.choice(y.shape[0], max_samples, replace=False)]

    xx = cdist(x, x, 'sqeuclidean')
    yy = cdist(y, y, 'sqeuclidean')
    xy = cdist(x, y, 'sqeuclidean')
    kxx = np.exp(-gamma * xx).mean()
    kyy = np.exp(-gamma * yy).mean()
    kxy = np.exp(-gamma * xy).mean()
    return kxx + kyy - 2 * kxy


def compute_fid_fast(x, y):
    mu_x, mu_y = x.mean(axis=0), y.mean(axis=0)
    sigma_x = np.cov(x, rowvar=False)
    sigma_y = np.cov(y, rowvar=False)
    diff = np.sum((mu_x - mu_y) ** 2)

    cov_prod = sqrtm(sigma_x @ sigma_y)
    if np.iscomplexobj(cov_prod):
        cov_prod = cov_prod.real
    if np.any(np.isnan(cov_prod)) or np.any(np.isinf(cov_prod)):
        U, _, V = svd(sigma_x @ sigma_y)
        cov_prod = U @ V

    fid = diff + np.trace(sigma_x + sigma_y - 2 * cov_prod)
    return fid


def peak_match_accuracy_fast(real, fake, tolerance=5):
    peaks_real = [find_peaks(r)[0] for r in real]
    peaks_fake = [find_peaks(f)[0] for f in fake]
    acc = []
    for pr, pf in zip(peaks_real, peaks_fake):
        if len(pr) == 0:
            continue
        matched = sum(any(abs(pr_i - pf_j) <= tolerance for pf_j in pf) for pr_i in pr)
        acc.append(matched / len(pr))
    return np.mean(acc)


def cosine_diag_similarity(a, b):
    dot = np.sum(a * b, axis=1)
    norm_a = np.linalg.norm(a, axis=1)
    norm_b = np.linalg.norm(b, axis=1)
    return np.mean(dot / (norm_a * norm_b + 1e-8))


def plot_umap(real, fake, title):
    umap = UMAP(n_components=2, random_state=42)
    X = np.concatenate([real, fake], axis=0)
    X_umap = umap.fit_transform(X)
    n = real.shape[0]
    plt.figure(figsize=(6, 4))
    plt.scatter(X_umap[:n, 0], X_umap[:n, 1], alpha=0.6, label='Real', c='blue')
    plt.scatter(X_umap[n:, 0], X_umap[n:, 1], alpha=0.6, label='Generated', c='red')
    plt.title(title)
    plt.xlabel('UMAP 1')
    plt.ylabel('UMAP 2')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def evaluation_fast(
        # real_train,
        real_test,
        # fake_train,
        fake_test,
        visualize=False):
    results = {}
    # MAE / RMSE
    # results['MAE_train'] = mean_absolute_error(real_train, fake_train)
    # results['RMSE_train'] = np.sqrt(mean_squared_error(real_train, fake_train))
    results['MAE_test'] = mean_absolute_error(real_test, fake_test)
    results['RMSE_test'] = np.sqrt(mean_squared_error(real_test, fake_test))

    # Cosine similarity
    # results['CosineSimilarity_train'] = cosine_diag_similarity(real_train, fake_train)
    results['CosineSimilarity_test'] = cosine_diag_similarity(real_test, fake_test)

    # MMD
    # results['MMD_train'] = compute_mmd_fast(real_train, fake_train)
    results['MMD_test'] = compute_mmd_fast(real_test, fake_test)

    # FID
    # results['FID_train'] = compute_fid_fast(real_train, fake_train)
    results['FID_test'] = compute_fid_fast(real_test, fake_test)

    # Peak match
    # results['PeakMatch_train'] = peak_match_accuracy_fast(real_train, fake_train)
    results['PeakMatch_test'] = peak_match_accuracy_fast(real_test, fake_test)

    # Visualization (optional)
    if visualize:
        # plot_umap(real_train, fake_train, 'UMAP: Real vs Generated (Train)')
        plot_umap(real_test, fake_test, 'UMAP: Real vs Generated (Test)')

    return results
