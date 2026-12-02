"""Seven spectral summary targets for the same-channel and posterior-channel comparisons."""

import numpy as np
from sklearn.preprocessing import StandardScaler

from sadt_baseline import band_features
from spectral_teacher import band_correlations


LEADS = {"same": ("Oz", "Cz", "Pz"), "extra": ("P3", "P4", "O1", "O2")}
NAMES = ("delta_log_power", "theta_log_power", "alpha_log_power", "beta_log_power",
         "30_45Hz_log_power", "theta_correlation", "alpha_correlation")
AUX_WEIGHT = 0.25


def mapping(order, student_indices):
    result = {key: [order.index(lead) for lead in leads] for key, leads in LEADS.items()}
    if result["same"] != list(student_indices) or set(result["same"]) & set(result["extra"]):
        raise ValueError("Summary electrode mapping differs from the fixed student montage")
    return result


def features(waves, config):
    return band_features(waves, config), band_correlations(waves, config)


def aggregate(powers, correlations):
    power = powers.reshape(len(powers), -1, 5).mean(axis=1)
    spatial = correlations.reshape(len(correlations), 5, -1).mean(axis=2)
    return np.column_stack((power, spatial[:, 1:3]))


def standardized(values, fit):
    scaler = StandardScaler().fit(values[fit])
    return scaler.transform(values[fit]).astype(np.float32), scaler.mean_, scaler.scale_
