"""Spectral-spatial teacher features and source-fitted logistic regression."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fft import rfft, rfftfreq
from scipy.signal import get_window
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sadt_baseline import band_features, select_threshold

MONTAGES = (3, 30)
SHRINKAGE = 0.35

def band_correlations(wave, protocol):
    """Shrunken, atanh-transformed band-integrated normalized cospectrum coefficients."""
    linear = protocol["linear"]
    width = linear["welch_samples"]
    step = width - linear["welch_overlap"]
    hz = rfftfreq(width, 1 / protocol["sample_rate_hz"])
    taper = get_window("hann", width)
    upper = np.triu_indices(wave.shape[1], 1)
    chunks = []
    for batch in np.array_split(wave, int(np.ceil(len(wave) / 128))):
        windows = sliding_window_view(batch, width, axis=-1)[..., ::step, :]
        detrended = windows - windows.mean(axis=-1, keepdims=True)
        spectrum = rfft(detrended * taper, axis=-1)
        bands = []
        for low, high in linear["bands_hz"]:
            freqs = (hz >= low) & (hz < high)
            selected = spectrum[..., freqs].reshape(len(batch), batch.shape[1], -1)
            real, imag = selected.real, selected.imag
            cov = real @ real.swapaxes(1, 2) + imag @ imag.swapaxes(1, 2)
            amplitude = np.sqrt(cov.diagonal(axis1=1, axis2=2))
            denominator = amplitude[:, upper[0]] * amplitude[:, upper[1]]
            cross = cov[:, upper[0], upper[1]]
            correlation = np.divide(cross, denominator, out=np.zeros_like(cross), where=denominator > 0)
            bands.append(np.arctanh((1 - SHRINKAGE) * np.clip(correlation, -1, 1)))
        chunks.append(np.concatenate(bands, axis=1))
    return np.concatenate(chunks)


def fit_features(blocks, train, dev, probe, labels, groups, spec):
    transformed = [[], [], []]
    for block in blocks:
        scaler = StandardScaler().fit(block[train])
        for slot, mask in zip(transformed, (train, dev, probe)):
            slot.append(scaler.transform(block[mask]) / np.sqrt(block.shape[1]))
    x_train, x_dev, x_probe = [np.concatenate(parts, axis=1) for parts in transformed]
    weights = train.sum() / (2 * np.bincount(labels[train], minlength=2))
    fit = LogisticRegression(C=spec["linear"]["C"], solver="lbfgs", max_iter=2000, tol=1e-7)
    fit.fit(x_train, labels[train], sample_weight=weights[labels[train]])
    if fit.n_iter_[0] >= fit.max_iter:
        raise RuntimeError("Teacher logistic regression did not converge")
    p_dev = fit.predict_proba(x_dev)[:, 1]
    threshold, dev_ba, dev_auroc = select_threshold(p_dev, labels[dev], groups[dev], spec)
    scores = fit.predict_proba(x_probe)[:, 1]
    return scores, threshold, {"parameters": fit.coef_.size + 1, "iterations": int(fit.n_iter_[0]),
                                "dev_ba": dev_ba, "dev_auroc": dev_auroc}


def batch_features(wave, spec):
    result = {}
    for channels in MONTAGES:
        indices = spec["montages"][str(channels)]["indices"]
        selected = np.ascontiguousarray(wave[:, indices, :], dtype=np.float32)
        powers = band_features(selected, spec)
        correlations = band_correlations(selected, spec)
        bands = len(spec["linear"]["bands_hz"])
        expected = (len(wave), bands * channels * (channels - 1) // 2)
        if correlations.shape != expected or not np.all(np.isfinite(correlations)):
            raise ValueError(f"Invalid correlation features for {channels} channels")
        result[channels] = {"power": (powers,), "spatial": (powers, correlations)}
    return result
