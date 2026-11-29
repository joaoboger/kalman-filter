import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

from tracker import (R_TRUE, RADII, SIGMA_PHI, Event, ckf, efficiency_and_fakes, fit, hit_phi, match,
                     select, simulate_event, wrap)

NDF = RADII.size - 2


def true_tracks(n, seed=0):
    rng = np.random.default_rng(seed)
    truth = np.stack([rng.uniform(0, np.pi / 2, n), rng.choice([-1.0, 1.0], n) / R_TRUE])
    phis = hit_phi(truth, RADII[:, None]) + SIGMA_PHI * rng.standard_normal((RADII.size, n))
    return truth, phis


def test_lorentz_force_lands_on_the_measurement_model():
    """Dissertation eqs. 5.5-5.6 (Lorentz force in polar coordinates, path length as time)."""
    for q in (1, -1):
        kb = q / R_TRUE  # K B per unit speed is the curvature 1/R

        def eom(t, s):
            r, phi, vr, vphi = s
            return [vr, vphi, r * vphi * (vphi + kb), -vr * (2 * vphi + kb) / r]

        hits = []
        for r_layer in RADII:
            sol = solve_ivp(eom, [0, 20], [1e-6, 0.3, 1.0, 0.0], rtol=1e-10, atol=1e-12,
                            events=lambda t, s, r=r_layer: s[0] - r)
            hits.append(sol.y_events[0][0][1])
        np.testing.assert_allclose(hits, hit_phi([0.3, q / R_TRUE], RADII), atol=1e-6)


def test_kalman_fit_matches_batch_least_squares():
    """With no process noise the filter must reproduce the global least-squares circle fit."""
    truth, phis = true_tracks(50)
    for i in range(phis.shape[1]):
        x, P, _ = fit(phis[:, i])
        ls = least_squares(lambda p: wrap(phis[:, i] - hit_phi(p, RADII)), x0=truth[:, i]).x
        assert np.all(np.abs(x - ls) < 0.05 * np.sqrt(np.diag(P)))


def test_filter_is_statistically_consistent():
    """Pulls are standard normal and the track chi2 follows chi2(ndf = 10 hits - 2 parameters)."""
    truth, phis = true_tracks(4000)
    fits = [fit(phis[:, i]) for i in range(phis.shape[1])]
    pulls = np.array([(x - t) / np.sqrt(np.diag(P)) for (x, P, _), t in zip(fits, truth.T)])
    chi2 = np.array([c for *_, c in fits])
    np.testing.assert_allclose(pulls.mean(axis=0), 0, atol=0.05)
    np.testing.assert_allclose(pulls.std(axis=0), 1, atol=0.05)
    np.testing.assert_allclose(chi2.mean() / NDF, 1, atol=0.05)


def test_simulated_hits_follow_their_particles():
    ev = simulate_event(np.random.default_rng(1))
    expected = hit_phi(ev.truth[:, ev.pid], RADII[:, None])
    assert np.abs(wrap(ev.phi - expected)).max() < 6 * SIGMA_PHI


def test_ckf_finds_every_well_separated_track_and_no_fake():
    rng = np.random.default_rng(3)
    truth = np.array([[0.1, 0.45, 0.8, 1.15, 1.5], np.array([1, -1, 1, -1, 1]) / R_TRUE])
    phi = hit_phi(truth, RADII[:, None]) + SIGMA_PHI * rng.standard_normal((RADII.size, 5))
    pid = rng.permuted(np.tile(np.arange(5), (RADII.size, 1)), axis=1)
    ev = Event(wrap(np.take_along_axis(phi, pid, axis=1)), pid, truth)
    tracks = select(ckf(ev.phi))
    assert efficiency_and_fakes(ev, tracks) == (1.0, 0.0)
    assert sorted(match(t, ev.pid) for t in tracks) == list(range(5))
    assert all(np.sign(t.x[1]) == np.sign(truth[1, match(t, ev.pid)]) for t in tracks)
