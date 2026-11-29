# Charged-particle tracking with a combinatorial Kalman filter

Track finding and fitting for a toy silicon tracker, written from scratch in NumPy and SciPy. It is the track-reconstruction part (Chapter 5) of my MSc dissertation in experimental particle physics, [*Charged particle tracking applied to a search for dark matter in collider experiments*](https://repositorio.unesp.br/bitstream/handle/11449/218980/boger_jps_me_ift.pdf?sequence=5&isAllowed=y). I wrote it at the Institute for Theoretical Physics (IFT), São Paulo State University (Unesp), 2020–2022, supervised by Prof. Thiago R. F. P. Tomei (CMS Collaboration) and funded by a FAPESP MSc fellowship.

<p align="center"><img src="figures/ckf.gif" width="600" alt="The combinatorial Kalman filter on one event"></p>

*One event with 15 pions. Every continuation in a wide window appears in amber. The Kalman χ² gate keeps the compatible ones (blue) and the rest fade. At the end the selected tracks are drawn: solid for positive charge, dashed for negative.*

## The problem

At the LHC, each bunch crossing leaves the hits of about a thousand charged particles on the concentric silicon layers of the CMS tracker. Reconstruction has to group the hits by particle (track finding) and estimate each particle's momentum from the curvature of its path in the magnetic field (track fitting). CMS does both with a combinatorial Kalman filter.

This repository reproduces that problem in a toy detector:

- 10 cylindrical layers at radii $r_k = 1, \dots, 10$ cm, seen in the transverse plane. Each layer measures only the azimuth $\phi$ of a hit, with Gaussian resolution $\sigma_\phi = 10$ mrad.
- Each event has 15 pions ($p_T = 0.9$ GeV, charge $\pm 1$) produced at the origin, with directions in the first quadrant, in a field $B = 20$ T.
- The Lorentz force bends each pion on a circle through the origin, of radius $R = p_T / (0.003\, |q| B) = 15$ cm.

## Method

**State and measurement model.** A track is fixed by $x = (\phi_0, \kappa)$, its production angle and signed curvature $\kappa = q/R$. Its hit on the layer at radius $r$ is

$$\phi(r) = \phi_0 - \arcsin\left(\frac{\kappa r}{2}\right), \qquad z_k = \phi(r_k) + w_k, \quad w_k \sim \mathcal{N}(0, \sigma_\phi^2).$$

The dissertation integrates the Lorentz force in polar coordinates (its Eqs. 5.5–5.6). A unit test checks that this integration lands on the closed form above to $10^{-6}$ rad.

**Extended Kalman filter.** Without material there is no process noise, so the prediction step leaves $x$ and $P$ unchanged. Each layer adds one measurement update, with $H_k = \partial \phi(r_k) / \partial x$ (following Gelb, *Applied Optimal Estimation*, as in the dissertation):

$$S_k = H_k P H_k^\top + \sigma_\phi^2, \qquad K_k = P H_k^\top S_k^{-1}, \qquad x \leftarrow x + K_k (z_k - \hat z_k), \qquad P \leftarrow (I - K_k H_k) P.$$

The predicted residual gives each hit a $\chi^2_k = (z_k - \hat z_k)^2 / S_k$. A track's $\chi^2$ is their sum, with $10 - 2 = 8$ degrees of freedom.

**Combinatorial Kalman filter.** Track finding uses the filter's own prediction:

1. **Seeds.** Pair every hit on layer 1 with the hits on layer 2 that a track with $p_T \ge 0.9$ GeV can reach.
2. **Propagation.** Extrapolate each branch to the next layer and branch on every hit with $\chi^2_k < 16$, a 4σ gate that drops a true hit with probability $6 \times 10^{-5}$. Keep the 5 branches with the lowest $\chi^2$ per seed, as the CMS trajectory builder does by default. The charge needs no separate hypothesis because it is the sign of the fitted $\kappa$.
3. **Selection.** Drop tracks with a $\chi^2_8$ p-value below $10^{-3}$. Then, in ascending $\chi^2$, keep a track only if it shares no hit with a track already kept (the dissertation's "unique tracks").
4. **Matching.** A track finds a particle if a strict majority of its hits belong to that particle, the criterion of the TrackML challenge.

## Validation

The filter is first tested alone, on 4,000 tracks whose hits are known:

![Pulls, chi-squared and radius of 4,000 fitted tracks](figures/validation.png)

*Left: the pulls of both parameters are standard normal (sd 1.01), so the filter's error bars are right. Centre: the track χ² follows the χ² distribution with 8 degrees of freedom (mean 8.04). Right: the fitted radius is centred on 15 cm, a 3.1% momentum resolution.*

The tests in `tests/` check these properties and two more:

- The Lorentz-force integration agrees with the measurement model.
- The Kalman filter reproduces the global least-squares circle fit, the fit the dissertation used.
- The pulls and $\chi^2$ are statistically consistent.
- The simulated hits follow their particles.

## Results

![Input hits and reconstructed tracks for one event](figures/event.png)

*One event: the 150 hits the algorithm receives (left) and the tracks it returns (right).*

Over 1,000 events (15,000 pions), the CKF finds 77.3% of the particles with a 5.4% fake rate ([`figures/summary.json`](figures/summary.json)).

![Efficiency against hit resolution and against track separation](figures/performance.png)

*Left: efficiency and fake rate against the hit resolution. Right: efficiency against the angular distance to the nearest track of the same charge, at 10 mrad. Particles whose nearest same-charge track is more than 0.1 rad away are found about 95% of the time. Below 3σ the efficiency falls to 31–47%: two tracks that close leave hit patterns the resolution cannot tell apart, and that is where most losses happen.*

## Reproduce

```bash
uv sync
uv run pytest
uv run python figures.py
```

`figures.py` writes every figure and `figures/summary.json` from a fixed seed in about three minutes on one core.

## Repository history

The commits from 2021 are the original MSc code. The tag [`msc-2021`](../../tree/msc-2021) keeps it with its generated data. In 2026 I rewrote it as a single module (`tracker.py`) with tests and a seeded generator. The rewrite also uses variances in the Kalman gain, where the 2021 prototype used standard deviations.

The second half of the dissertation, the reconstruction of disappearing chargino tracks in CMS simulation with CMSSW, is in [charginosAnalysis](https://github.com/joaoboger/charginosAnalysis).

## Citation

```bibtex
@mastersthesis{boger2022tracking,
  author  = {B{\"o}ger, Jo{\~a}o Paulo de Souza},
  title   = {Charged particle tracking applied to a search for dark matter in collider experiments},
  school  = {Instituto de F{\'i}sica Te{\'o}rica, Universidade Estadual Paulista (Unesp)},
  address = {S{\~a}o Paulo},
  year    = {2022},
  url     = {http://hdl.handle.net/11449/218980}
}
```

## References

- R. E. Kalman, "A new approach to linear filtering and prediction problems", *J. Basic Eng.* 82, 35 (1960).
- A. Gelb (ed.), *Applied Optimal Estimation*, MIT Press (1974).
- R. Frühwirth, "Application of Kalman filtering to track and vertex fitting", *Nucl. Instrum. Meth. A* 262, 444 (1987).
- CMS Collaboration, "Description and performance of track and primary-vertex reconstruction with the CMS tracker", *JINST* 9, P10009 (2014).
- S. Amrouche et al., "The Tracking Machine Learning challenge: accuracy phase", arXiv:1904.06778 (2019).
