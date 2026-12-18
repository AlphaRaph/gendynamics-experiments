import numpy as np
from scipy.stats import entropy
import torch
import gendynamics.metrics

def kl_divergence(x_ref : np.array, x_gen : np.array, bins : int) -> float:
    """Compute the Kullback Leibler divergence between reference and generated samples."""
    epsilon = 1e-12
    assert(x_ref.shape[1] == x_gen.shape[1])
    dim = x_ref.shape[1]

    # Compute the histograms
    mins = np.minimum(x_ref.min(axis=0), x_gen.min(axis=0)) - epsilon
    maxs = np.maximum(x_ref.max(axis=0), x_gen.max(axis=0)) + epsilon

    h_ref, edges = np.histogramdd(x_ref, bins=bins, range=list(zip(mins, maxs)))
    h_gen, _ = np.histogramdd(x_gen, bins=bins, range=list(zip(mins, maxs)))


    # Compute the KL divergence
    ref_size = np.size(x_ref, 0)
    gen_size = np.size(x_gen, 0)

    if np.any(h_ref == 0):
        print("[WARNING] ref_cnt = 0 in one cell of the histogram.")
    if np.any(h_gen == 0):
        print("[WARNING] gen_cnt = 0 in one cell of the histogram.")

    p_dist = (h_ref.ravel() / ref_size) + epsilon   # P distribution
    q_dist = (h_gen.ravel() / gen_size) + epsilon   # Q distribution
    kl = float(np.sum(p_dist * np.log(p_dist / q_dist)))

    kl_scipy = entropy(p_dist, q_dist)

    return kl, kl_scipy, h_ref, h_gen, edges


def tce(x_ref: np.array, x_gen: np.array):
    """Compute the Tail Coverage Error (TCE) between reference and generated samples."""
    assert x_ref.shape[1] == x_gen.shape[1]
    n = min(len(x_ref), len(x_gen))
    probs = gendynamics.metrics._default_tail_probs(n, device="cpu", dtype=torch.float64)
    cache = gendynamics.metrics.tail_coverage_reference(x_ref, probs, tail="upper")

    if any(torch.any(ref_mass == 0) for _, ref_mass in cache):
        print("[WARNING] ref_mass = 0 in tail for some quantile/feature.")

    values = gendynamics.metrics.tail_coverage_curve(
        x_gen, cache, mode="log", reduction="none", tail="upper"
    )
    curve = values.mean(dim=1)
    return float(values.mean().item()), probs.cpu().numpy(), curve.cpu().numpy()
