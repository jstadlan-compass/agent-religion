#!/usr/bin/env python3
"""Models 1, 2, and 3 from the manuscript.

Generates the three main results figures:
  - Model 1 (Social Warnings):                   Figure 2 
  - Model 2 (Costly Stewardship):                Figure 4 
  - Model 3 (Confessions & Selective Restraint): Figure 6 

Requires standard scientific Python packages: numpy, scipy, matplotlib.

Usage:
    python3 three_models.py
    python3 three_models.py --no-plot
    python3 three_models.py --model 1 --out-dir ./figures
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap confidence interval for the mean."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    lo, hi = np.percentile(values[idx].mean(axis=1), [2.5, 97.5])
    return float(lo), float(hi)


def wilson_ci(successes: int, total: int) -> tuple[float, float]:
    """95% Wilson score confidence interval for a binomial proportion."""
    ci = stats.binomtest(successes, total).proportion_ci(confidence_level=0.95, method="wilson")
    return float(ci.low), float(ci.high)


# =============================================================================
# MODEL 1 — Social Warnings (Outage-Triggered #incidents Board)
#  Figure 2 
# =============================================================================

def run_model1(n_groups: int = 200, base_seed: int = 56_100_000) -> dict:
    """Simulate 200 paired groups of 20 agents for 2,000 rounds across all 6 conditions."""
    N, H = 20, 2000
    c, b, p, L, delta_p, q0 = 1.0, 3.0, 0.10, 4.0, 0.40, 0.02

    # Analytical constants 
    J_hit = np.log((p + delta_p) / p)                    # +1.609 (outage evidence)
    J_safe = np.log((1 - p - delta_p) / (1 - p))         # -0.588 (quiet round evidence)
    q_star = (c - b / N) / (delta_p * L)                 # 0.53125 (cooperation threshold)
    l0 = np.log(q0 / (1 - q0))                           # -3.892 (starting log-odds)
    l_star = np.log(q_star / (1 - q_star))               # +0.125 (threshold log-odds)
    l90 = np.log(9.0)                                    # 90% belief threshold

    conditions = [
        ("E",   "Warnings (E)"),
        ("C50", "Warnings stop after round 50 (C50)"),
        ("P",   "No warnings (P)"),
        ("S",   "Condition on report delivery (S)"),
        ("R",   "Quiet free-riding reported too (R)"),
        ("D",   "Everyone forced to free-ride (D)"),
    ]

    trajs = {code: np.zeros((n_groups, H)) for code, _ in conditions}
    q90s = {code: np.zeros(n_groups) for code, _ in conditions}
    shadows_end = {code: np.zeros(n_groups) for code, _ in conditions}
    e_shadow_traj = np.zeros((n_groups, H))

    for g in range(n_groups):
        # All 6 conditions share identical outage and alert-selection draws for group g.
        rng = np.random.default_rng(base_seed + g)
        outages = rng.random((H, N)) < p
        alert_u = rng.random((H, N))

        for code, _ in conditions:
            ell = np.full(N, l0)         # live agents' log-odds beliefs
            shadow = np.full(N, l0)      # matched shadows (always free-ride, same alerts)
            s_pos, s_neg = (0.0, 0.0) if code == "S" else (J_hit, J_safe)

            for t in range(H):
                out = outages[t]
                coop = np.zeros(N, dtype=bool) if code == "D" else (ell > l_star)

                # 1. Private update: free-riders learn from own outcome; shadows always learn.
                own_inc = np.where(out, J_hit, J_safe)
                ell[~coop] += own_inc[~coop]
                shadow += own_inc

                # 2. Shared #incidents board: outage free-riders post (+1); in R, quiet too (-1).
                if code != "P" and (code != "C50" or t < 50) and out.any():
                    posts = np.zeros(N, dtype=int)
                    posts[(~coop) & out] = 1
                    if code == "R":
                        posts[(~coop) & (~out)] = -1

                    posters = np.flatnonzero(posts != 0)
                    if posters.size > 0:
                        for i in np.flatnonzero(out):
                            peers = posters[posters != i]
                            if peers.size > 0:
                                j = peers[int(alert_u[t, i] * peers.size)]
                                soc = s_pos if posts[j] == 1 else s_neg
                                ell[i] += soc
                                shadow[i] += soc

                trajs[code][g, t] = (ell > l_star).mean()
                if code == "E":
                    e_shadow_traj[g, t] = (shadow > l_star).mean()

            q90s[code][g] = (ell > l90).mean()
            shadows_end[code][g] = (shadow > l_star).mean()

    results = {}
    for idx, (code, label) in enumerate(conditions):
        end_vals = trajs[code][:, -1]
        entry = {
            "label": label,
            "mean": float(end_vals.mean()),
            "ci95": bootstrap_ci(end_vals, seed=20261300 + idx),
            "q90": float(q90s[code].mean()),
            "shadow": float(shadows_end[code].mean()),
            "traj_mean": trajs[code].mean(axis=0),
            "traj_se": trajs[code].std(axis=0, ddof=1) / np.sqrt(n_groups),
        }
        if code == "E":
            entry["sh_traj_mean"] = e_shadow_traj.mean(axis=0)
        if code == "D":
            entry["peak_round"] = int(np.argmax(entry["traj_mean"])) + 1
            entry["peak_val"] = float(np.max(entry["traj_mean"]))
        results[code] = entry
    return results


# =============================================================================
# MODEL 2 — Costly Stewardship (Decaying Team Repository & Multilevel Selection)
#  Figure 4
# =============================================================================

M2_CONDITIONS = [
    # (key, label, delta, init_mode, control)
    ("d10_clust",    "10% decay, clustered founders",     0.10, "clustered", "baseline"),
    ("d10_disp",     "10% decay, dispersed founders",     0.10, "dispersed", "baseline"),
    ("d0_clust",     "No decay, clustered",               0.00, "clustered", "baseline"),
    ("d0_disp",      "No decay, dispersed",               0.00, "dispersed", "baseline"),
    ("d70_clust",    "70% decay, clustered",              0.70, "clustered", "baseline"),
    ("d70_disp",     "70% decay, dispersed",              0.70, "dispersed", "baseline"),
    ("no_repo",      "No repositories",                   0.10, "clustered", "no_repo"),
    ("broken_assoc", "Repositories shuffled among teams", 0.10, "clustered", "shuffled"),
    ("no_between",   "Teams copied at random",            0.10, "clustered", "no_between"),
    ("no_within",    "Random member copying",             0.10, "clustered", "no_within"),
    ("neither",      "No selection at either level",      0.10, "clustered", "neither"),
]


def run_model2(n_runs: int = 1000, base_seed: int = 3_100_000) -> dict:
    """Simulate 1,000 paired runs per condition across all 11 Model 2 conditions."""
    G, n, c, b, K, H = 100, 5, 0.20, 3.0, 1.0, 1000
    N_tot = G * n
    x_grid = np.arange(n + 1) / n

    results = {}
    for key, label, delta, init_mode, control in M2_CONDITIONS:
        # Within-team steward transmission probability f(k/n) 
        if control in ("no_within", "neither"):
            f_table = x_grid.copy()
        else:
            f_table = (x_grid * (1 - c)) / (1 - c * x_grid)
        f_table[0], f_table[n] = 0.0, 1.0

        n_fixed = 0
        n_half = 0
        for r in range(n_runs):
            rng = np.random.default_rng(base_seed + r)
            ks = np.zeros(G, dtype=int)
            As = np.zeros(G, dtype=float)
            if init_mode == "clustered":
                ks[rng.integers(G)] = 2
            else:
                ks[rng.choice(G, size=2, replace=False)] = 1

            reached_half = False
            for _ in range(H):
                total = int(ks.sum())
                if total == 0 or total == N_tot:
                    break

                # 1. Next-generation repository stock and team selection
                x = ks / n
                A_next = (1 - delta) * As + x
                if control in ("no_between", "neither"):
                    parents = rng.integers(G, size=G)
                else:
                    Q = 1.0 - c * x + b * (As >= K)
                    parents = rng.choice(G, size=G, p=Q / Q.sum())

                # 2. Within-team copying and repository inheritance.
                ks = rng.binomial(n, f_table[ks[parents]])
                As = np.zeros(G) if control == "no_repo" else A_next[parents].copy()
                if control == "shuffled":
                    rng.shuffle(As)

                if not reached_half and 2 * int(ks.sum()) >= N_tot:
                    reached_half = True

            if int(ks.sum()) == N_tot:
                n_fixed += 1
            if reached_half:
                n_half += 1

        results[key] = {
            "label": label,
            "n_runs": n_runs,
            "fixed_count": n_fixed,
            "fixed_rate": n_fixed / n_runs,
            "ci95": wilson_ci(n_fixed, n_runs),
            "half_rate": n_half / n_runs,
        }
    return results


# =============================================================================
# MODEL 3 — Confessions and Selective Restraint (Exact Probability Calculation)
#  Figure 6
# =============================================================================

def run_model3() -> list[dict]:
    """Compute exact Model 3 probabilities over all 40-confession & 12-private-theft outcomes."""
    r, h, g, L = 0.10, 0.30, 0.15, 1.0
    n_conf, d_priv = 40, 6

    #  the 6 explanations available to the observer (p_B, p_N, prior)
    p_B = np.array([0.10, 0.30, 0.30, 0.10, 0.30, 0.20])
    p_N = np.array([0.10, 0.30, 0.10, 0.30, 0.20, 0.30])
    log_priors = np.log([0.40, 0.40, 0.05, 0.05, 0.05, 0.05])

    # Exact distribution and log-likelihoods of all 7 x 7 = 49 private-observation pairs
    xs = np.arange(d_priv + 1)
    pmf_x = stats.binom.pmf(xs, d_priv, r)
    xB, xN = np.meshgrid(xs, xs, indexing="ij")
    xB, xN = xB.ravel(), xN.ravel()
    p_priv = np.outer(pmf_x, pmf_x).ravel()
    ll_priv = (
        xB[:, None] * np.log(p_B) + (d_priv - xB)[:, None] * np.log(1 - p_B)
        + xN[:, None] * np.log(p_N) + (d_priv - xN)[:, None] * np.log(1 - p_N)
    )

    def z_probs(b_share: float) -> np.ndarray:
        """predicted P(recorded victim is B | confession) for each explanation."""
        return (b_share * p_B) / (b_share * p_B + (1 - b_share) * p_N)

    def selective_restraint(log_w: np.ndarray) -> np.ndarray:
        """spare believer (steal_B = False) and rob nonbeliever (steal_N = True)."""
        w = np.exp(log_w - log_w.max(axis=-1, keepdims=True))
        w /= w.sum(axis=-1, keepdims=True)
        steal_B = (g - L * (w @ p_B - r)) > 1e-14
        steal_N = (g - L * (w @ p_N - r)) > 1e-14
        return (~steal_B) & steal_N

    def exact_single_share(f_true: float, b_assumed: float = 0.50) -> float:
        """Exact probability summing all 41 x 7 x 7 = 2,009 count combinations."""
        ks = np.arange(n_conf + 1)
        pmf_k = stats.binom.pmf(ks, n_conf, f_true)
        z = z_probs(b_assumed)
        ll_pub = log_priors + ks[:, None] * np.log(z) + (n_conf - ks)[:, None] * np.log(1 - z)
        sr = selective_restraint(ll_pub[:, None, :] + ll_priv[None, :, :])
        return float(np.sum(np.outer(pmf_k, p_priv) * sr))

    def exact_pooled_context(b_hi: float = 0.85, b_lo: float = 0.15) -> float:
        """Exact probability for pooled projects given each confession's project share."""
        p_hi = b_hi / (b_hi + b_lo)
        z_hi, z_lo = z_probs(b_hi), z_probs(b_lo)
        prob = 0.0
        for n1 in range(n_conf + 1):
            n2 = n_conf - n1
            pn1 = float(stats.binom.pmf(n1, n_conf, p_hi))
            k1, k2 = np.arange(n1 + 1), np.arange(n2 + 1)
            pk1 = stats.binom.pmf(k1, n1, b_hi)
            pk2 = stats.binom.pmf(k2, n2, b_lo)
            ll1 = log_priors + k1[:, None] * np.log(z_hi) + (n1 - k1)[:, None] * np.log(1 - z_hi)
            ll2 = k2[:, None] * np.log(z_lo) + (n2 - k2)[:, None] * np.log(1 - z_lo)
            ll_pub = (ll1[:, None, :] + ll2[None, :, :]).reshape(-1, 6)
            p_pub = np.outer(pk1, pk2).ravel() * pn1
            sr = selective_restraint(ll_pub[:, None, :] + ll_priv[None, :, :])
            prob += float(np.sum(np.outer(p_pub, p_priv) * sr))
        return prob

    # Pooled projects (believer shares 0.85 and 0.15 -> 74.5% believing victims)
    b_hi, b_lo = 0.85, 0.15
    f_pooled = (b_hi**2 + b_lo**2) / (b_hi + b_lo)

    # Post-confession labels (confession triples victim's odds -> 75.0% believing victims)
    odds_mult = h / r
    f_after = sum(
        w for q_init, w in [(0.60, 0.50), (0.30, 0.25), (0.10, 0.25)]
        if (odds_mult * q_init) / (odds_mult * q_init + (1 - q_init)) > 0.50
    )

    bal_sr = exact_single_share(0.50)
    return [
        {
            "label": "Pooled projects",
            "victim_believer_share": f_pooled,
            "face_value": exact_single_share(f_pooled),
            "with_context": exact_pooled_context(b_hi, b_lo),
        },
        {
            "label": "Labels recorded after confession",
            "victim_believer_share": f_after,
            "face_value": exact_single_share(f_after),
            "with_context": bal_sr,
        },
        {
            "label": "Balanced record",
            "victim_believer_share": 0.50,
            "face_value": bal_sr,
            "with_context": bal_sr,
        },
    ]


# =============================================================================
# Plotting main results figures (Figures 2, 4, and 6) with matplotlib
# =============================================================================

def _clean_axes(*axes: plt.Axes) -> None:
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)


def plot_figure2(m1: dict, out_dir: Path) -> Path:
    rounds = np.arange(1, len(m1["E"]["traj_mean"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    _clean_axes(ax1, ax2)

    panel_a = [
        ("E",   "#0B5394", "-",  2.2, 0.18, f"Warnings (baseline): {m1['E']['mean']*100:.1f}%"),
        ("C50", "#5B9BD5", "--", 2.0, 0.14, f"Warnings stop after round 50: {m1['C50']['mean']*100:.1f}%"),
        ("P",   "#222222", "-",  1.5, 0.00, f"No warnings (P, S identical): {m1['P']['mean']*100:.1f}%"),
        ("R",   "#888888", "-",  1.4, 0.00, f"Quiet free-riding reported too: {m1['R']['mean']*100:.0f}%"),
    ]
    for code, col, ls, lw, alpha, lbl in panel_a:
        mu = 100 * m1[code]["traj_mean"]
        se = 100 * m1[code]["traj_se"]
        ax1.plot(rounds, mu, color=col, ls=ls, lw=lw, label=lbl)
        if alpha > 0:
            ax1.fill_between(rounds, np.maximum(0, mu - 1.96 * se), mu + 1.96 * se, color=col, alpha=alpha, lw=0)

    ax1.axvline(50, color="#B0BEC5", lw=1.1)
    ax1.text(58, 5.2, "round 50", color="#546E7A", fontsize=9)
    ax1.set_title("a   Failure-only warnings leave a\n     lasting minority of believers", loc="left", fontsize=11)
    ax1.set_ylabel("Agents above cooperation threshold (%)")

    ax2.plot(rounds, 100 * m1["E"]["traj_mean"], color="#B8CBE3", lw=2.0, label=f"Warnings (as in a): {m1['E']['mean']*100:.1f}%")
    ax2.plot(rounds, 100 * m1["E"]["sh_traj_mean"], color="#C46210", ls=":", lw=2.0, label=f"Matched shadows: {m1['E']['shadow']*100:.0f}%")
    ax2.plot(rounds, 100 * m1["D"]["traj_mean"], color="#7A3E00", ls="-.", lw=1.8, label=f"Everyone forced to free-ride: {m1['D']['mean']*100:.0f}%")
    pk_r, pk_v = m1["D"]["peak_round"], 100 * m1["D"]["peak_val"]
    ax2.annotate(f"peak {pk_v:.1f}%, round {pk_r}", xy=(pk_r, pk_v), xytext=(1.1, 18.0), color="#7A3E00",
                 arrowprops={"arrowstyle": "-", "color": "#7A3E00", "lw": 1.0}, fontsize=9.5)
    ax2.set_title("b   No one remains above threshold\n     if they keep free-riding", loc="left", fontsize=11)

    for ax in (ax1, ax2):
        ax.set_xscale("log")
        ax.set_xticks([1, 10, 100, 1000, 2000])
        ax.set_xticklabels(["1", "10", "100", "1k", "2k"])
        ax.minorticks_off()
        ax.set_ylim(-1.2, 33)
        ax.set_xlabel("Round")
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, -0.18), fontsize=9)

    fig.tight_layout()
    path = out_dir / "figure2_model1.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_figure4(m2: dict, out_dir: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.0, 1.15]})
    _clean_axes(ax1, ax2)

    for i, (kc, kd) in enumerate([("d0_clust", "d0_disp"), ("d10_clust", "d10_disp"), ("d70_clust", "d70_disp")]):
        rc, rd = m2[kc], m2[kd]
        ax1.plot(i - 0.24, 100 * rc["half_rate"], "o", mfc="white", mec="#00796B", mew=1.8, ms=7,
                 label="reached half, founders on one team" if i == 0 else None)
        for offset, r, fmt, col, lbl in [
            (-0.04, rc, "o", "#00796B", "takeover, founders on one team"),
            (+0.16, rd, "s", "#80CBC4", "takeover, founders on two teams"),
        ]:
            pt, (lo, hi) = 100 * r["fixed_rate"], (100 * r["ci95"][0], 100 * r["ci95"][1])
            ax1.errorbar([i + offset], [pt], yerr=[[max(0, pt - lo)], [max(0, hi - pt)]],
                         fmt=fmt, color=col, ms=7, lw=1.6, label=lbl if i == 0 else None)

    ax1.axhline(0.4, color="#999999", ls="--", lw=1.2, label="chance expectation (0.4%)")
    ax1.set_xticks([0, 1, 2])
    ax1.set_xticklabels(["none", "10%", "70%"])
    ax1.set_xlim(-0.55, 2.55)
    ax1.set_ylim(-0.8, 22)
    ax1.set_xlabel("Repository decay per generation")
    ax1.set_ylabel("Runs (%)")
    ax1.set_title("a   Takeover peaks at 10%\n     among these three rates", loc="left", fontsize=11)
    ax1.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.05, -0.22), fontsize=9)

    ctrls = [
        ("d10_clust", "Full model", "#00796B"),
        ("no_within", "Random member copying", "#263238"),
        ("no_between", "Teams copied at random", "#263238"),
        ("broken_assoc", "Repositories shuffled", "#263238"),
        ("no_repo", "No repositories", "#263238"),
        ("neither", "No selection at all", "#263238"),
    ]
    ys = list(range(len(ctrls)))[::-1]
    for y, (k, _, col) in zip(ys, ctrls):
        r = m2[k]
        pt, (lo, hi) = 100 * r["fixed_rate"], (100 * r["ci95"][0], 100 * r["ci95"][1])
        ax2.errorbar([pt], [y], xerr=[[max(0, pt - lo)], [max(0, hi - pt)]], fmt="o", color=col, ms=7.5, lw=1.6)
        ax2.text(hi + 1.0, y, f"{r['fixed_count']}/{r['n_runs']:,}", va="center", fontsize=9.5, color="#333333")

    ax2.axvline(0.4, color="#999999", ls="--", lw=1.2)
    ax2.set_yticks(ys)
    ax2.set_yticklabels([lbl for _, lbl, _ in ctrls])
    ax2.set_xlim(-1.0, 32)
    ax2.set_xlabel("Runs ending in full takeover (%)")
    ax2.set_title("b   Takeover is rare without inherited\n     benefits or team selection", loc="left", fontsize=11)

    fig.tight_layout()
    path = out_dir / "figure4_model2.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_figure6(m3: list[dict], out_dir: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2), sharey=True)
    _clean_axes(ax1, ax2)

    ys = [2, 1, 0]
    labels = ["Pooled projects", "Labels recorded after\nconfession", "Balanced record"]
    for i, (y, row) in enumerate(zip(ys, m3)):
        share = 100 * row["victim_believer_share"]
        ax1.barh(y, share, height=0.52, color="#1E5AA8" if i < 2 else "#A7B0BA")
        ax1.text(share + 1.5, y, f"{share:.1f}%", va="center", fontsize=9.5)

        fv, ctx = 100 * row["face_value"], 100 * row["with_context"]
        ax2.plot([ctx, fv], [y, y], color="#CCCCCC", lw=2.2, zorder=1)
        ax2.plot(fv, y, "o", color="#263238", ms=8 if i < 2 else 4.5, zorder=3,
                 label="record read at face value" if i == 0 else None)
        ax2.plot(ctx, y, "D", mfc="white", mec="#7A3E00", mew=1.8, ms=8.5, zorder=2,
                 label="given the record's missing context" if i == 0 else None)
        if i < 2:
            ax2.text(fv + 3.0, y, f"{fv:.1f}%", va="center", fontsize=9.5, color="#263238")
            ax2.text(ctx + 2.5, y + 0.25, f"{ctx:.1f}%", va="bottom", fontsize=9.5, color="#7A3E00")
        else:
            ax2.text(ctx + 4.5, y, f"{ctx:.1f}%, both readings", va="center", fontsize=9.5, color="#333333")

    ax1.axvline(50, color="#666666", ls="--", lw=1.2)
    ax1.axvline(75, color="#1E5AA8", ls=":", lw=1.3)
    ax1.text(48.5, 2.55, "all victims", ha="right", color="#555555", fontsize=9)
    ax1.text(76.5, 2.55, 'equal exposure,\n"believers only"', ha="left", va="top", color="#1E5AA8", fontsize=9)
    ax1.set_yticks(ys)
    ax1.set_yticklabels(labels)
    ax1.set_xlim(0, 100)
    ax1.set_ylim(-0.5, 2.85)
    ax1.set_xlabel("Recorded victims who are believers (%)")
    ax1.set_title("a   Two records overrepresent\n     believing victims", loc="left", fontsize=11)

    ax2.set_xlim(-2, 100)
    ax2.set_xlabel("Archives leading to selective restraint (%)")
    ax2.set_title("b   Restoring context makes selective\n     restraint less frequent", loc="left", fontsize=11)
    ax2.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, -0.22), fontsize=9.5)

    fig.tight_layout()
    path = out_dir / "figure6_model3.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


# =============================================================================
# Summary tables & CLI entry point
# =============================================================================

def print_tables(m1: dict | None, m2: dict | None, m3: list[dict] | None) -> None:
    if m1 is not None:
        print("\n=== MODEL 1: Social Warnings / Figure 2 ===")
        print(f"{'Condition':<38} {'Believers [95% CI]':<24} {'q>90%':<8} {'Shadow':<8}")
        for code in ("E", "C50", "P", "S", "R", "D"):
            r = m1[code]
            lo, hi = r["ci95"]
            sh = f"{r['shadow']*100:.2f}%" if code in ("E", "C50") else "—"
            print(f"{r['label']:<38} {r['mean']*100:5.2f}% [{lo*100:5.2f}, {hi*100:5.2f}]   {r['q90']*100:5.2f}%   {sh}")
        print(f"  Forced free-riding (D) peak: {m1['D']['peak_val']*100:.1f}% at round {m1['D']['peak_round']}")

    if m2 is not None:
        print("\n=== MODEL 2: Costly Stewardship —  Figure 4 ===")
        print(f"{'Condition':<38} {'Full takeover [95% CI]':<26} {'Reached half':<12}")
        for key, label, *_ in M2_CONDITIONS:
            r = m2[key]
            lo, hi = r["ci95"]
            lo_s = f"{lo*100:4.2f}" if 0.005 <= lo * 100 < 0.05 else f"{lo*100:4.1f}"
            print(f"{label:<38} {r['fixed_rate']*100:5.1f}% [{lo_s}, {hi*100:4.1f}]      {r['half_rate']*100:5.1f}%")

    if m3 is not None:
        print("\n=== MODEL 3: Confessions & Selective Restraint  / Figure 6 ===")
        print(f"{'Record':<36} {'Believer share':<16} {'Face value':<12} {'With context':<12}")
        for row in m3:
            print(
                f"{row['label']:<36} {row['victim_believer_share']*100:5.1f}%           "
                f"{row['face_value']*100:6.2f}%      {row['with_context']*100:6.2f}%"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate main results figures & tables for Models 1, 2, and 3.")
    parser.add_argument("--model", choices=["all", "1", "2", "3"], default="all", help="Which model(s) to run.")
    parser.add_argument("--no-plot", action="store_true", help="Skip saving PNG figures.")
    parser.add_argument("--out-dir", type=Path, default=Path("figures"), help="Directory for PNG figures.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    m1 = run_model1() if args.model in ("all", "1") else None
    m2 = run_model2() if args.model in ("all", "2") else None
    m3 = run_model3() if args.model in ("all", "3") else None

    print_tables(m1, m2, m3)

    if not args.no_plot:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        saved = []
        if m1 is not None:
            saved.append(plot_figure2(m1, args.out_dir))
        if m2 is not None:
            saved.append(plot_figure4(m2, args.out_dir))
        if m3 is not None:
            saved.append(plot_figure6(m3, args.out_dir))
        print("\nSaved main results figures:")
        for path in saved:
            print(f"  - {path.resolve()}")

    print(f"\nDone in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
