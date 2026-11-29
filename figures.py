"""Regenerate every figure and number in the README: `uv run python figures.py`."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from scipy.stats import chi2 as chi2_dist, norm

from tracker import (R_TRUE, RADII, SIGMA_PHI, ckf, efficiency_and_fakes, fit, hit_phi,
                     match, select, simulate_event)

OUT = Path("figures")
POS, NEG = dict(color="#D55E00", ls="-"), dict(color="#009E73", ls="--")  # q > 0, q < 0
TESTED, KEPT, HIT = "#E69F00", "#0072B2", "0.15"
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 10})


def xy(k, phi):
    return RADII[k] * np.cos(phi), RADII[k] * np.sin(phi)


def detector(ax):
    for r in RADII:
        ax.add_patch(plt.Circle((0, 0), r, fill=False, lw=0.5, color="0.75"))
    ax.set(xlim=(-4, 10.5), ylim=(-4, 10.5), aspect="equal", xlabel="$x$ [cm]", ylabel="$y$ [cm]")


def arc(ax, x, **kw):
    r = np.linspace(0, RADII[-1], 100)
    ax.plot(r * np.cos(hit_phi(x, r)), r * np.sin(hit_phi(x, r)), lw=1.2, **(POS if x[1] > 0 else NEG), **kw)


def event_display(ev, tracks):
    fig, axs = plt.subplots(1, 2, figsize=(9, 4.4), sharey=True)
    for ax in axs:
        detector(ax)
        ax.plot(*np.reshape(xy(np.arange(10)[:, None], ev.phi), (2, -1)), ".", ms=3, color=HIT)
    for t in tracks:
        arc(axs[1], t.x)
    axs[0].set_title(f"Input: {ev.phi.size} hits")
    axs[1].set_title(f"Output: {len(tracks)} tracks ({efficiency_and_fakes(ev, tracks)[0]:.0%} of particles)")
    axs[1].plot([], [], **POS, label="$q>0$")
    axs[1].plot([], [], **NEG, label="$q<0$")
    axs[1].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "event.png", dpi=150)


def validation(rng, n=4000):
    truth = np.stack([rng.uniform(0, np.pi / 2, n), rng.choice([-1.0, 1.0], n) / R_TRUE])
    phis = hit_phi(truth, RADII[:, None]) + SIGMA_PHI * rng.standard_normal((RADII.size, n))
    fits = [fit(phis[:, i]) for i in range(n)]
    est = np.array([x for x, _, _ in fits])
    pulls = (est - truth.T) / np.array([np.sqrt(np.diag(P)) for _, P, _ in fits])
    chi2 = np.array([c for *_, c in fits])
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.2))
    z = np.linspace(-4, 4, 200)
    for p, name, style in zip(pulls.T, (r"\phi_0", r"\kappa"), ("-", "--")):
        axs[0].hist(p, 50, range=(-4, 4), density=True, histtype="step", ls=style,
                    label=f"${name}$: mean {p.mean():+.2f}, sd {p.std():.2f}")
    axs[0].plot(z, norm.pdf(z), "k:", label="$\\mathcal{N}(0,1)$")
    axs[0].set(xlabel="pull $(\\hat{x}-x)/\\hat{\\sigma}$", ylabel="density", title="Error bars are right")
    c = np.linspace(0, 30, 200)
    axs[1].hist(chi2, 60, range=(0, 30), density=True, histtype="step", label=f"tracks, mean {chi2.mean():.2f}")
    axs[1].plot(c, chi2_dist.pdf(c, RADII.size - 2), "k:", label="$\\chi^2_8$, mean 8")
    axs[1].set(xlabel="track $\\chi^2$", title="Fit quality: 10 hits, 2 parameters")
    radius = 1 / np.abs(est[:, 1])
    axs[2].hist(radius, 60, range=(12, 19), histtype="step")
    axs[2].axvline(R_TRUE, color="k", ls=":", label=f"$p_T/(0.003\\,qB)$ = {R_TRUE:.0f} cm")
    axs[2].set(xlabel="fitted radius $R=1/|\\kappa|$ [cm]", ylabel="tracks",
               title=f"Momentum: $\\sigma_{{p_T}}/p_T$ = {np.std(radius) / R_TRUE:.1%}")
    for ax in axs:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "validation.png", dpi=150)
    return dict(pull_sd=pulls.std(axis=0).round(3).tolist(), chi2_mean=round(chi2.mean(), 2),
                pt_resolution=round(np.std(radius) / R_TRUE, 4))


def nearest_same_charge(truth):
    d = np.abs(truth[0][:, None] - truth[0][None, :])
    d[truth[1][:, None] != truth[1][None, :]] = np.inf
    np.fill_diagonal(d, np.inf)
    return d.min(axis=1)


def performance(rng, n_events=1000, scan_events=200):
    sigmas = np.array([0.0025, 0.005, 0.01, 0.02, 0.03, 0.04])
    scan = np.array([[efficiency_and_fakes(ev, select(ckf(ev.phi, s)))
                      for ev in (simulate_event(rng, sigma=s) for _ in range(scan_events))]
                     for s in sigmas]).mean(axis=1)
    gaps, found, eff, fake = [], [], [], []
    for _ in range(n_events):
        ev = simulate_event(rng)
        tracks = select(ckf(ev.phi))
        e, f = efficiency_and_fakes(ev, tracks)
        eff.append(e), fake.append(f)
        gaps.extend(nearest_same_charge(ev.truth))
        hit = {match(t, ev.pid) for t in tracks}
        found.extend(p in hit for p in range(ev.truth.shape[1]))
    gaps, found = np.array(gaps), np.array(found)
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
    axs[0].plot(sigmas * 1e3, scan[:, 0], "o-", color=KEPT, label="efficiency")
    axs[0].plot(sigmas * 1e3, scan[:, 1], "s--", color=POS["color"], label="fake rate")
    axs[0].axvline(SIGMA_PHI * 1e3, color="0.6", lw=0.8)
    axs[0].set(xlabel="hit resolution $\\sigma_\\phi$ [mrad]", ylim=(0, 1),
               title=f"15 tracks/event, {scan_events} events per point")
    edges = np.array([0, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, np.inf])
    idx = np.digitize(gaps, edges) - 1
    centres = np.r_[(edges[:-2] + edges[1:-1]) / 2, 0.3]
    axs[1].plot(centres, [found[idx == i].mean() for i in range(len(centres))], "o-", color=KEPT)
    axs[1].axvline(3 * SIGMA_PHI, color="0.6", lw=0.8, label="$3\\sigma_\\phi$")
    axs[1].set(xscale="log", xlabel="$|\\Delta\\phi_0|$ to nearest same-charge track [rad]",
               ylabel="efficiency", ylim=(0, 1.02), title="Losses are unresolvable pairs")
    for ax in axs:
        ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "performance.png", dpi=150)
    return dict(events=n_events, efficiency=round(np.mean(eff), 3), fake_rate=round(np.mean(fake), 3),
                sigma_scan={f"{s:g}": scan[i].round(3).tolist() for i, s in enumerate(sigmas)})


def animation(ev, block=6, hold=16):
    """CKF on one event: every compatible continuation appears (amber), the Kalman chi2
    gate and the branch cap keep a few (blue), the rest fade; then the selected tracks."""
    trace = []
    tracks = ckf(ev.phi, trace=trace)
    selected = select(tracks)
    live = {k: {hits for kk, hits, _, _ in trace if kk == k} for k in range(2, 10)}
    live[10] = {t.hits for t in tracks}
    edges = {}  # (layer, hit_a, hit_b) -> [birth stage, last stage alive]
    for k, hits, h, c in trace:
        if c < 50:  # a wide window: the continuations a human would call possible
            edges.setdefault((k - 1, hits[-1], h), [k, k])
    for k in range(2, 11):
        for hits in live[k]:
            for layer in range(len(hits)):  # layer 0 edges start at the origin
                e = edges.setdefault((layer - 1, hits[layer - 1] if layer else 0, hits[layer]), [max(k - 1, 1), k])
                e[1] = max(e[1], k)
    segs = np.array([[xy(l, ev.phi[l, a]) if l >= 0 else (0, 0), xy(l + 1, ev.phi[l + 1, b])]
                     for l, a, b in edges])
    life = np.array(list(edges.values()))
    fig, ax = plt.subplots(figsize=(5, 5))
    detector(ax)
    ax.plot(*np.reshape(xy(np.arange(10)[:, None], ev.phi), (2, -1)), ".", ms=3, color=HIT, zorder=3)
    lines = ax.add_collection(LineCollection(segs, lw=1.1))
    title = ax.set_title("Seeds: hit pairs on layers 1-2")
    fig.tight_layout()
    n_frames = (10 - 1) * block + hold

    def draw(f):
        rgba = np.zeros((len(segs), 4))
        born, last = life[:, 0], life[:, 1]
        for artist in ax.lines[1:]:
            artist.remove()
        if f >= 9 * block:
            t = (f - 9 * block) / 6
            rgba[last == 10] = (*to_rgb(KEPT), 0.8 * max(0.0, 1 - t))
            for tr in selected:
                arc(ax, tr.x, alpha=min(1.0, t))
            title.set_text(f"Selected: {len(selected)} tracks, "
                           f"{efficiency_and_fakes(ev, selected)[0]:.0%} of particles")
        else:
            stage, j = divmod(f, block)
            stage += 1  # stage 1 shows the seeds, stage k tests layer k + 1
            shown = (born <= stage) & (last >= stage)
            testing = shown & (born == stage) & (j < 2)
            kept = shown & ~testing & (last > stage)
            dying = shown & ~testing & (last == stage)
            rgba[testing] = (*to_rgb(TESTED), 0.7)
            rgba[kept] = (*to_rgb(KEPT), 0.8)
            rgba[dying] = (*to_rgb(TESTED), 0.7 * max(0.0, 1 - (j - 1) / (block - 2)))
            title.set_text("Seeds: hit pairs on layers 1-2" if stage == 1
                           else f"Layer {stage + 1}: Kalman $\\chi^2$ gate")
        lines.set_color(rgba)
        return [lines]

    FuncAnimation(fig, draw, frames=n_frames, interval=1).save(
        OUT / "ckf.gif", writer=PillowWriter(fps=6), dpi=200)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2022)
    ev = simulate_event(rng)
    event_display(ev, select(ckf(ev.phi)))
    animation(ev)
    summary = dict(validation=validation(rng), ckf=performance(rng))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
