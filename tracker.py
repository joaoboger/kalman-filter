"""Charged-particle tracking in a toy detector with a combinatorial Kalman filter.

Ten concentric layers at r = 1, ..., 10 cm measure only the azimuth phi of a hit,
with Gaussian error sigma_phi. In a uniform field B along z, a particle produced at
the origin moves on a circle through the origin. Two parameters fix that circle,
x = (phi0, kappa): the production angle and the signed curvature kappa = q / R.
The hit on the layer at radius r then sits at phi(r) = phi0 - arcsin(kappa r / 2).
"""
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from scipy.stats import chi2 as chi2_dist

RADII = np.arange(1.0, 11.0)  # cm
PT, B_FIELD = 0.9, 20.0  # GeV, T (the dissertation's pions)
R_TRUE = PT / (0.003 * B_FIELD)  # R[cm] = pT[GeV] / (0.003 |q| B[T]) = 15 cm
SIGMA_PHI = 0.01  # rad
P0 = np.diag([1.0, 1.0])  # diffuse prior on (phi0, kappa): rad^2, cm^-2


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def hit_phi(x, r):
    return x[0] - np.arcsin(x[1] * r / 2)


@dataclass
class Event:
    phi: np.ndarray  # (layers, particles) measured azimuths, shuffled within each layer
    pid: np.ndarray  # (layers, particles) true particle of each hit
    truth: np.ndarray  # (2, particles) true (phi0, kappa)


def simulate_event(rng, n_tracks=15, sigma=SIGMA_PHI):
    """The dissertation's sample: pions with phi0 in (0, pi/2) and either charge."""
    truth = np.stack([rng.uniform(0, np.pi / 2, n_tracks),
                      rng.choice([-1.0, 1.0], n_tracks) / R_TRUE])
    phi = hit_phi(truth, RADII[:, None]) + sigma * rng.standard_normal((RADII.size, n_tracks))
    pid = rng.permuted(np.tile(np.arange(n_tracks), (RADII.size, 1)), axis=1)
    return Event(wrap(np.take_along_axis(phi, pid, axis=1)), pid, truth)


def predict(x, P, r, sigma=SIGMA_PHI):
    """Predicted hit azimuth on the layer at radius r, the Jacobian H and the residual variance S."""
    H = np.array([1.0, -r / (2 * np.sqrt(1 - (x[1] * r / 2) ** 2))])
    return hit_phi(x, r), H, H @ P @ H + sigma**2


def update(x, P, phi, r, sigma=SIGMA_PHI):
    """Extended Kalman update with one hit. Returns x, P and the hit's predicted chi2."""
    phi_hat, H, S = predict(x, P, r, sigma)
    resid = wrap(phi - phi_hat)
    K = P @ H / S
    return x + K * resid, P - np.outer(K, H @ P), resid**2 / S


def fit(phis, sigma=SIGMA_PHI):
    """Kalman fit of one track whose hits are known, layer by layer."""
    x, P, chi2 = np.array([phis[0], 0.0]), P0, 0.0
    for phi, r in zip(phis, RADII):
        x, P, c = update(x, P, phi, r, sigma)
        chi2 += c
    return x, P, chi2


class Track(NamedTuple):
    hits: tuple  # hit index on each layer so far
    x: np.ndarray
    P: np.ndarray
    chi2: float


def seed_window(sigma, r_min=R_TRUE):
    """Largest |phi2 - phi1| a track with R >= r_min can make, plus 3 sigma of noise."""
    return np.arcsin(RADII[1] / (2 * r_min)) - np.arcsin(RADII[0] / (2 * r_min)) + 3 * np.sqrt(2) * sigma


def ckf(phi, sigma=SIGMA_PHI, gate=16.0, max_cand=5, trace=None):
    """Combinatorial Kalman filter. Seeds pair hits on layers 1-2; each branch then grows
    on every hit whose predicted chi2 passes the gate (16 = 4 sigma, losing a true hit with
    probability 6e-5), keeping the max_cand
    lowest-chi2 branches per seed (CMS's default is 5). `trace` collects each tested
    (layer, branch hits, hit, chi2) for the animation."""
    n_layers, n = phi.shape
    live = []
    for i in range(n):
        for j in np.flatnonzero(np.abs(wrap(phi[1] - phi[0, i])) < seed_window(sigma)):
            x, P, _ = update(np.array([phi[0, i], 0.0]), P0, phi[0, i], RADII[0], sigma)
            x, P, _ = update(x, P, phi[1, j], RADII[1], sigma)
            live.append(Track((i, j), x, P, 0.0))
    for k in range(2, n_layers):
        grown = []
        for t in live:
            if abs(t.x[1] * RADII[k] / 2) >= 1:  # curls up before reaching this layer
                continue
            phi_hat, _, S = predict(t.x, t.P, RADII[k], sigma)
            chi2 = wrap(phi[k] - phi_hat) ** 2 / S
            if trace is not None:
                trace.extend((k, t.hits, h, c) for h, c in enumerate(chi2))
            for h in np.flatnonzero(chi2 < gate):
                x, P, c = update(t.x, t.P, phi[k, h], RADII[k], sigma)
                grown.append(Track(t.hits + (h,), x, P, t.chi2 + c))
        per_seed = {}
        for t in sorted(grown, key=lambda t: t.chi2):
            per_seed.setdefault(t.hits[:2], []).append(t)
        live = [t for branches in per_seed.values() for t in branches[:max_cand]]
    return live


def select(tracks, p_min=1e-3):
    """The dissertation's unique tracks: in ascending chi2, keep a track if it shares no
    hit with a kept one. Tracks with chi2 p-value below p_min are dropped first."""
    cut = chi2_dist.isf(p_min, RADII.size - 2)
    kept, used = [], set()
    for t in sorted(tracks, key=lambda t: t.chi2):
        hits = set(enumerate(t.hits))
        if t.chi2 < cut and not hits & used:
            kept.append(t)
            used |= hits
    return kept


def match(track, pid):
    """True particle of a track if it owns a strict majority of its hits (TrackML-style), else -1."""
    owners = pid[np.arange(len(track.hits)), list(track.hits)]
    best = np.bincount(owners).argmax()
    return best if 2 * np.sum(owners == best) > len(owners) else -1


def efficiency_and_fakes(event, tracks):
    matched = [match(t, event.pid) for t in tracks]
    found = {m for m in matched if m >= 0}
    return len(found) / event.truth.shape[1], matched.count(-1) / max(len(tracks), 1)
