#!/usr/bin/env python3
"""
Phase 0 v2 Semi-Synthetic Experiment (Shikoku Deep ETS, 16-Year Real GEONET + Spatial Tremor).

Upgrades over v1:
  - 16-year real data (2005-2020, 20 Shikoku UNR GEONET stations + Yano deep tremor):
      Train (2005-2016, 12 yrs) | Val (2017-2018, 2 yrs) | Test (2019-2020, 2 yrs).
  - Spatially resolved station-level tremor (20, 3, 60) fused at every (station i, day t).
  - Multi-task dense supervision: window BCE + 0.5 * day-level slip-rate localization BCE.
  - Logs & plots full Train/Val Loss + Val AUROC curves (figures/phase0_loss_curves.png, Arial).
  - Evaluates all 5 detectors at fixed FAR = 5% on held-out 2019-2020 real backgrounds +
    15 real 2019-2020 Yabe et al. (2023) Shikoku deep ETS events.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.synthetic.dataset import load_shikoku_data, ShikokuSemiSyntheticGenerator, _build_3ch_tremor
from src.baselines.classical import GeodeticMatchedFilter, TremorTimedStacking
from src.models.networks import GeodeticOnlyNet, JointSeismicGeodeticNet

RESULTS_DIR = os.path.join(ROOT, "results")
FIGURES_DIR = os.path.join(ROOT, "figures")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ARIAL_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 7.8,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
}


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_auroc(y_true, y_score):
    """Exact rank-based AUROC without sklearn version dependencies."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1)
    sum_pos_ranks = ranks[y_true == 1].sum()
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def train_model_onthefly(
    model, gen, val_data, sta_coords,
    p_coupling="mixed", q_decoy=0.25,
    epochs=35, samples_per_epoch=4000, batch_size=64, lr=1.0e-3,
    aux_weight=0.5, phase_rand_prob=0.7, base_seed=1000
):
    """
    On-the-fly dynamic sample generation every epoch (eliminates static-dataset memorization!).
    Every epoch draws fresh real background windows + fresh coherent phase-randomized realizations
    + fresh Okada SSEs & Poisson tremor, while validation remains 100% untouched real 2017-2018 data.
    """
    model = model.to(DEVICE)
    sta_t = torch.tensor(sta_coords, dtype=torch.float32, device=DEVICE)

    g_va, tr_va, y_va, dt_va = val_data

    # Estimate fixed standardization scales once from a fresh training sample
    g_ref, tr_ref, _, _, _, _ = gen.generate_dataset(
        "train", n_samples=2000, mw_range=(5.2, 6.4), p_coupling=p_coupling,
        q_decoy=q_decoy, phase_rand_prob=phase_rand_prob, seed=base_seed
    )
    g_std = float(np.std(g_ref)) + 1e-6
    tr_std = float(np.std(tr_ref)) + 1e-6

    va_ds = TensorDataset(
        torch.tensor(g_va / g_std, dtype=torch.float32),
        torch.tensor(tr_va / tr_std, dtype=torch.float32),
        torch.tensor(y_va, dtype=torch.float32),
        torch.tensor(dt_va, dtype=torch.float32),
    )
    va_loader = DataLoader(va_ds, batch_size=128, shuffle=False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.BCEWithLogitsLoss()

    history = {
        "train_win_bce": [],
        "val_win_bce": [],
        "train_total_loss": [],
        "val_total_loss": [],
        "val_auroc": [],
        "best_epoch": 1,
    }

    best_val_bce = float("inf")
    best_state = None

    for ep in range(1, epochs + 1):
        # Generate brand-new never-repeated training samples for this epoch
        g_tr, tr_tr, _, y_tr, dt_tr, _ = gen.generate_dataset(
            "train", n_samples=samples_per_epoch, mw_range=(5.2, 6.4),
            p_coupling=p_coupling, q_decoy=q_decoy,
            phase_rand_prob=phase_rand_prob, seed=base_seed + ep * 17
        )
        tr_ds = TensorDataset(
            torch.tensor(g_tr / g_std, dtype=torch.float32),
            torch.tensor(tr_tr / tr_std, dtype=torch.float32),
            torch.tensor(y_tr, dtype=torch.float32),
            torch.tensor(dt_tr, dtype=torch.float32),
        )
        tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)

        model.train()
        tr_win_sum, tr_tot_sum = 0.0, 0.0
        for bg, btr, by, bdt in tr_loader:
            bg, btr, by, bdt = bg.to(DEVICE), btr.to(DEVICE), by.to(DEVICE), bdt.to(DEVICE)
            opt.zero_grad()
            out = model(bg, sta_t, btr)
            by_smooth = by * 0.98 + 0.01
            if len(out) == 4:
                win_logit, day_logits, geo_win, geo_day = out
                l_win = crit(win_logit, by_smooth)
                l_day = crit(day_logits, bdt)
                # Modality-balanced auxiliary geodetic loss (prevents gradient starvation on p=0)
                l_geo = crit(geo_win, by_smooth) + aux_weight * crit(geo_day, bdt)
                loss = l_win + aux_weight * l_day + 0.5 * l_geo
            else:
                win_logit, day_logits = out
                l_win = crit(win_logit, by_smooth)
                l_day = crit(day_logits, bdt)
                loss = l_win + aux_weight * l_day
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_win_sum += crit(win_logit, by).item() * len(by)
            tr_tot_sum += loss.item() * len(by)
        sched.step()

        model.eval()
        va_win_sum, va_tot_sum = 0.0, 0.0
        va_preds, va_labels = [], []
        with torch.no_grad():
            for bg, btr, by, bdt in va_loader:
                bg, btr, by, bdt = bg.to(DEVICE), btr.to(DEVICE), by.to(DEVICE), bdt.to(DEVICE)
                out = model(bg, sta_t, btr)
                win_logit, day_logits = out[0], out[1]
                l_win = crit(win_logit, by)
                l_day = crit(day_logits, bdt)
                loss = l_win + aux_weight * l_day
                va_win_sum += l_win.item() * len(by)
                va_tot_sum += loss.item() * len(by)
                va_preds.append(win_logit.cpu().numpy())
                va_labels.append(by.cpu().numpy())

        tr_win = tr_win_sum / len(tr_ds)
        tr_tot = tr_tot_sum / len(tr_ds)
        va_win = va_win_sum / len(va_ds)
        va_tot = va_tot_sum / len(va_ds)
        va_auc = compute_auroc(np.concatenate(va_labels), np.concatenate(va_preds))

        history["train_win_bce"].append(float(tr_win))
        history["val_win_bce"].append(float(va_win))
        history["train_total_loss"].append(float(tr_tot))
        history["val_total_loss"].append(float(va_tot))
        history["val_auroc"].append(float(va_auc))

        if va_win < best_val_bce:
            best_val_bce = va_win
            history["best_epoch"] = ep
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    return model, g_std, tr_std, best_val_bce, history


@torch.no_grad()
def predict_model(model, gnss, tremor_spatial, sta_coords, g_std, tr_std, batch_size=128):
    model.eval()
    sta_t = torch.tensor(sta_coords, dtype=torch.float32, device=DEVICE)
    scores = []
    for i in range(0, len(gnss), batch_size):
        bg = torch.tensor(gnss[i : i + batch_size] / g_std, dtype=torch.float32, device=DEVICE)
        btr = torch.tensor(tremor_spatial[i : i + batch_size] / tr_std, dtype=torch.float32, device=DEVICE)
        out = model(bg, sta_t, btr)
        win_logit = out[0]
        scores.append(win_logit.cpu().numpy())
    return np.concatenate(scores, axis=0)


def interpolate_mw50(mw_grid, recalls):
    mw_grid = np.asarray(mw_grid, dtype=float)
    recalls = np.asarray(recalls, dtype=float)
    if recalls[0] >= 0.5:
        return float(mw_grid[0])
    if recalls[-1] < 0.5:
        return float("nan")
    for i in range(len(mw_grid) - 1):
        if recalls[i] <= 0.5 <= recalls[i + 1]:
            if recalls[i + 1] == recalls[i]:
                return float(mw_grid[i])
            frac = (0.5 - recalls[i]) / (recalls[i + 1] - recalls[i])
            return float(mw_grid[i] + frac * (mw_grid[i + 1] - mw_grid[i]))
    return float("nan")


def evaluate_real_ets(data_dict, gen, detectors, thresholds):
    dates = data_dict["dates"]
    yabe_sh = data_dict["yabe_sh"]
    real_events = yabe_sh[
        (yabe_sh["rain_flag"] == 0)
        & (pd.to_datetime(yabe_sh["start_date"]) >= pd.Timestamp("2019-01-15"))
        & (pd.to_datetime(yabe_sh["end_date"]) <= pd.Timestamp("2020-12-15"))
    ].copy()

    if len(real_events) == 0:
        return {"n_events": 0, "recalls_at_far5": {}}

    gnss_list, tr1d_list, trsta_list = [], [], []
    for _, row in real_events.iterrows():
        s = pd.to_datetime(row["start_date"])
        e = pd.to_datetime(row["end_date"])
        mid = s + (e - s) / 2
        mid_idx = int(np.argmin(np.abs(dates - mid)))
        i0 = max(0, min(len(dates) - gen.W, mid_idx - gen.W // 2))
        bg_en = data_dict["en_mm"][i0 : i0 + gen.W].copy()
        bg_en = bg_en - bg_en.mean(axis=0, keepdims=True)
        gnss_list.append(bg_en.transpose(1, 2, 0))
        tr1d_list.append(data_dict["daily_tremor"][i0 : i0 + gen.W].copy())
        trsta_list.append(data_dict["daily_tremor_sta"][i0 : i0 + gen.W].T.copy())

    gnss_real = np.stack(gnss_list, axis=0).astype(np.float32)
    tr1d_real = _build_3ch_tremor(np.stack(tr1d_list, axis=0))
    trsta_real = _build_3ch_tremor(np.stack(trsta_list, axis=0))

    recalls = {}
    for name, fn in detectors.items():
        sc = fn(gnss_real, trsta_real, tr1d_real)
        recalls[name] = float((sc >= thresholds[name]).mean())
    return {
        "n_events": int(len(real_events)),
        "mw_range": [float(real_events["mw"].min()), float(real_events["mw"].max())],
        "recalls_at_far5": recalls,
    }


def make_loss_figure(histories, out_prefix):
    """Plot Training & Validation Window BCE Loss and Validation AUROC (Arial, grayscale-readable)."""
    plt.rcParams.update(ARIAL_RC)
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8), dpi=300)

    styles = {
        "Joint ML (mixed)": dict(color="#000000", lw=1.8),
        "Geodetic-only ML": dict(color="#555555", lw=1.6),
        "Joint ML (strong-trained)": dict(color="#999999", lw=1.5),
    }

    # Panel (a): Train (dashed) & Val (solid) Window BCE Loss
    ax = axes[0]
    for name, hist in histories.items():
        ep = np.arange(1, len(hist["train_win_bce"]) + 1)
        st = styles[name]
        ax.plot(ep, hist["train_win_bce"], ls="--", alpha=0.65, label=f"{name} (train)", **st)
        ax.plot(ep, hist["val_win_bce"], ls="-", label=f"{name} (val)", **st)
        be = hist["best_epoch"]
        ax.scatter([be], [hist["val_win_bce"][be - 1]], color=st["color"], s=28, zorder=5)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Window BCE Loss")
    ax.set_title("(a) Training vs. Validation Loss (2005–16 Train / 2017–18 Val)")
    ax.grid(True, alpha=0.25, lw=0.6)
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2,
        frameon=True, framealpha=0.95, edgecolor="#cccccc", fontsize=7.2
    )

    # Panel (b): Validation AUROC
    ax = axes[1]
    markers = {"Joint ML (mixed)": "o", "Geodetic-only ML": "s", "Joint ML (strong-trained)": "x"}
    for name, hist in histories.items():
        ep = np.arange(1, len(hist["val_auroc"]) + 1)
        st = styles[name]
        ax.plot(ep, hist["val_auroc"], ls="-", marker=markers[name], markevery=3, ms=4.5, label=name, **st)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation AUROC")
    ax.set_title("(b) Validation AUROC over Training Epochs")
    ax.set_ylim(0.5, 1.01)
    ax.grid(True, alpha=0.25, lw=0.6)
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2,
        frameon=True, framealpha=0.95, edgecolor="#cccccc", fontsize=7.5
    )

    fig.tight_layout()
    fig.savefig(f"{out_prefix}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(f"{out_prefix}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved loss curves: {out_prefix}.png and {out_prefix}.pdf")


def make_figure(res, out_prefix):
    """
    Generate grayscale-readable 3-panel figure (Arial) with explicit test-sample annotations:
      (a) Semi-synthetic detection curve vs. Mw (200 positives/bin on real 2019-20 noise)
      (b) Semi-synthetic minimum detectable Mw,50 vs. coupling strength p
      (c) Real-data sanity check: recall on 15 held-out 2019-20 Yabe (2023) Shikoku ETS events
    """
    plt.rcParams.update(ARIAL_RC)
    fig, axes = plt.subplots(
        1, 3, figsize=(13.6, 4.1), dpi=300,
        gridspec_kw={"width_ratios": [1.1, 1.1, 0.95], "wspace": 0.28}
    )
    mw_grid = res["mw_grid"]
    p_grid = res["p_grid"]

    styles = {
        "Joint ML (mixed)": dict(color="#000000", ls="-", marker="o", lw=1.8, ms=4.8),
        "Geodetic-only ML": dict(color="#555555", ls="--", marker="s", lw=1.6, ms=4.5),
        "Matched Filter": dict(color="#888888", ls="-.", marker="^", lw=1.4, ms=4.8),
        "Tremor Stacking": dict(color="#333333", ls=":", marker="D", lw=1.4, ms=4.2),
        "Joint ML (strong-trained)": dict(color="#777777", ls=(0, (3, 1, 1, 1)), marker="x", lw=1.5, ms=5.2),
    }

    # -------------------------------------------------------------------------
    # Panel (a): Semi-synthetic Detection Probability vs. Mw
    # -------------------------------------------------------------------------
    ax = axes[0]
    a_labels = {
        "Joint ML (mixed)": "Joint ML (mixed, p=1)",
        "Geodetic-only ML": "Geodetic-only ML",
        "Matched Filter": "Matched Filter",
        "Tremor Stacking": "Tremor Stacking (p=1)",
    }
    for name in ["Joint ML (mixed)", "Geodetic-only ML", "Matched Filter", "Tremor Stacking"]:
        ax.plot(mw_grid, res["recall_far5"][name]["1.0"], label=a_labels[name], **styles[name])
    ax.plot(
        mw_grid,
        res["recall_far5"]["Joint ML (mixed)"]["0.0"],
        color="#000000", ls=":", marker="o", mfc="white", lw=1.3, ms=4.5,
        label="Joint ML (mixed, p=0 silent)",
    )
    ax.axhline(0.5, color="#bbbbbb", ls="--", lw=0.9, zorder=0)
    ax.set_xlabel("Synthetic SSE Moment Magnitude ($M_w$)")
    ax.set_ylabel("Detection Probability (at FAR = 5%)")
    ax.set_title("(a) Semi-Synthetic Detection Curve\n(Test: 200 synth. SSEs/bin on real 2019–20 noise)", fontsize=9.2)
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlim(min(mw_grid) - 0.05, max(mw_grid) + 0.05)
    ax.grid(True, alpha=0.25, lw=0.6)
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2,
        frameon=True, framealpha=0.95, edgecolor="#cccccc", columnspacing=0.9, handlelength=2.1, fontsize=7.4
    )

    # -------------------------------------------------------------------------
    # Panel (b): Semi-synthetic Minimum Detectable Mw,50 vs. Coupling p
    # -------------------------------------------------------------------------
    ax = axes[1]
    for name in [
        "Joint ML (mixed)",
        "Geodetic-only ML",
        "Matched Filter",
        "Tremor Stacking",
        "Joint ML (strong-trained)",
    ]:
        vals = [res["mw50_far5"][name][str(p)] for p in p_grid]
        lbl = name if name != "Joint ML (strong-trained)" else "Joint ML (strong-only mismatch)"
        ax.plot(p_grid, vals, label=lbl, **styles[name])

    ax.set_xlabel("Tremor–Slip Coupling Probability ($p$)")
    ax.set_ylabel("Minimum Detectable $M_{w,50}$ (FAR = 5%)")
    ax.set_title("(b) Semi-Synthetic Threshold vs. Coupling\n(Test: synth. SSEs across $p$, real 2019–20 noise)", fontsize=9.2)
    ax.set_xticks(p_grid)
    ax.invert_yaxis()
    ax.grid(True, alpha=0.25, lw=0.6)
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2,
        frameon=True, framealpha=0.95, edgecolor="#cccccc", columnspacing=0.9, handlelength=2.1, fontsize=7.4
    )

    # -------------------------------------------------------------------------
    # Panel (c): Real 2019-2020 Shikoku ETS Sanity Check (N = 15)
    # -------------------------------------------------------------------------
    ax = axes[2]
    rc = res["real_ets_check"]
    n_ev = rc["n_events"]
    mw_lo, mw_hi = rc["mw_range"]
    order = [
        ("Joint ML (mixed)", "Joint ML\n(mixed)", "#1a1a1a", ""),
        ("Matched Filter", "Matched\nFilter", "#888888", ""),
        ("Tremor Stacking", "Tremor\nStacking", "#cccccc", "//"),
        ("Geodetic-only ML", "Geodetic-\nonly ML", "#555555", ""),
        ("Joint ML (strong-trained)", "Joint ML\n(strong)", "#e0e0e0", "xx"),
    ]
    recalls = [rc["recalls_at_far5"][k] * 100.0 for k, _, _, _ in order]
    x_pos = np.arange(len(order))
    bars = ax.bar(
        x_pos, recalls, width=0.62,
        color=[c for _, _, c, _ in order],
        edgecolor="#111111", linewidth=0.9
    )
    for bar, (_, _, _, hatch), rec in zip(bars, order, recalls):
        if hatch:
            bar.set_hatch(hatch)
        n_hit = int(round(rec / 100.0 * n_ev))
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            rec + 2.5,
            f"{rec:.1f}%\n({n_hit}/{n_ev})",
            ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#111111"
        )

    ax.set_xticks(x_pos)
    ax.set_xticklabels([lbl for _, lbl, _, _ in order], fontsize=7.5)
    ax.set_ylabel("Real ETS Recall (%) at FAR = 5%")
    ax.set_ylim(0, 96)
    ax.set_title(
        f"(c) Real 2019–20 Shikoku ETS Sanity Check\n(Test: $N$={n_ev} real Yabe 2023 ETS, $M_w$ {mw_lo:.1f}–{mw_hi:.1f})",
        fontsize=9.2
    )
    ax.grid(True, axis="y", alpha=0.25, lw=0.6)
    ax.text(
        0.5, -0.27,
        "All methods evaluated at the exact same\n2019–20 real-noise FAR = 5% thresholds\n(calibrated on 1,000 negatives, q = 0.25).",
        transform=ax.transAxes, ha="center", va="top",
        fontsize=7.3, style="italic", color="#444444",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#f8f9fa", edgecolor="#cccccc", lw=0.7)
    )

    fig.savefig(f"{out_prefix}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(f"{out_prefix}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved figure: {out_prefix}.png and {out_prefix}.pdf")


def main():
    set_seed(42)
    print(f"Running Phase 0 v2 experiment on device: {DEVICE}")
    data_dict = load_shikoku_data(use_16yr=True)
    gen = ShikokuSemiSyntheticGenerator(data_dict, window_days=60, mu_gpa=40.0)

    print(f"Stations: {gen.N_sta} | Dates: {gen.dates[0].date()} .. {gen.dates[-1].date()}")
    print(f"Empirically calibrated tremor_per_1e17Nm: {gen.tremor_per_1e17Nm:.2f}")
    for sp, arr in gen.split_starts.items():
        print(f"  SSE-free background starts [{sp}]: {len(arr)}")

    # 1. Generate fixed untouched 2017-2018 validation sets (training is generated on-the-fly every epoch!)
    print("\nGenerating fixed untouched 2017-2018 validation sets (2,000 samples each)...")
    g_va_mix, ts_va_mix, _, y_va_mix, dt_va_mix, _ = gen.generate_dataset(
        "val", n_samples=2000, mw_range=(5.2, 6.4), p_coupling="mixed", q_decoy=0.25,
        phase_rand_prob=0.0, seed=102
    )
    g_va_str, ts_va_str, _, y_va_str, dt_va_str, _ = gen.generate_dataset(
        "val", n_samples=2000, mw_range=(5.2, 6.4), p_coupling=1.0, q_decoy=0.0,
        phase_rand_prob=0.0, seed=104
    )

    # 2. Train neural models with ON-THE-FLY per-epoch dynamic generation (4,000 fresh samples/epoch x 35 = 140,000!)
    histories = {}
    print("\nTraining Geodetic-only ML (on-the-fly, 35 epochs x 4,000 fresh samples)...")
    geo_net, g_std_geo, tr_std_geo, loss_geo, hist_geo = train_model_onthefly(
        GeodeticOnlyNet(d_model=64, n_heads=4, dropout=0.25),
        gen, (g_va_mix, ts_va_mix, y_va_mix, dt_va_mix), gen.sta_coords_norm,
        p_coupling="mixed", q_decoy=0.25, epochs=35, samples_per_epoch=4000, base_seed=1000
    )
    histories["Geodetic-only ML"] = hist_geo
    print(f"  Best val BCE: {loss_geo:.4f} (ep {hist_geo['best_epoch']}), max val AUROC: {max(hist_geo['val_auroc']):.4f}")

    print("Training Joint ML (mixed-coupling, modality-balanced residual, on-the-fly)...")
    jm_model = JointSeismicGeodeticNet(d_model=64, n_heads=4, dropout=0.25)
    jm_model.load_geodetic_backbone(geo_net)
    joint_mix_net, g_std_jm, tr_std_jm, loss_jm, hist_jm = train_model_onthefly(
        jm_model,
        gen, (g_va_mix, ts_va_mix, y_va_mix, dt_va_mix), gen.sta_coords_norm,
        p_coupling="mixed", q_decoy=0.25, epochs=30, samples_per_epoch=4000, lr=8e-4, base_seed=2000
    )
    histories["Joint ML (mixed)"] = hist_jm
    print(f"  Best val BCE: {loss_jm:.4f} (ep {hist_jm['best_epoch']}), max val AUROC: {max(hist_jm['val_auroc']):.4f}")

    print("Training Joint ML (strong-coupling only, mismatch test, on-the-fly)...")
    js_model = JointSeismicGeodeticNet(d_model=64, n_heads=4, dropout=0.25)
    js_model.load_geodetic_backbone(geo_net)
    joint_str_net, g_std_js, tr_std_js, loss_js, hist_js = train_model_onthefly(
        js_model,
        gen, (g_va_str, ts_va_str, y_va_str, dt_va_str), gen.sta_coords_norm,
        p_coupling=1.0, q_decoy=0.0, epochs=30, samples_per_epoch=4000, lr=8e-4, base_seed=3000
    )
    histories["Joint ML (strong-trained)"] = hist_js
    print(f"  Best val BCE: {loss_js:.4f} (ep {hist_js['best_epoch']}), max val AUROC: {max(hist_js['val_auroc']):.4f}")

    make_loss_figure(histories, os.path.join(FIGURES_DIR, "phase0_loss_curves"))

    # 3. Classical baselines
    print("\nBuilding classical baselines...")
    mf = GeodeticMatchedFilter(gen.lons, gen.lats, window_days=60)
    ts = TremorTimedStacking(gen.lons, gen.lats, window_days=60)

    detectors = {
        "Matched Filter": lambda g, t_sta, t_1d: mf.score(g),
        "Tremor Stacking": lambda g, t_sta, t_1d: ts.score(g, t_1d),
        "Geodetic-only ML": lambda g, t_sta, t_1d: predict_model(geo_net, g, t_sta, gen.sta_coords_norm, g_std_geo, tr_std_geo),
        "Joint ML (mixed)": lambda g, t_sta, t_1d: predict_model(joint_mix_net, g, t_sta, gen.sta_coords_norm, g_std_jm, tr_std_jm),
        "Joint ML (strong-trained)": lambda g, t_sta, t_1d: predict_model(joint_str_net, g, t_sta, gen.sta_coords_norm, g_std_js, tr_std_js),
    }

    # 4. Dual FAR evaluation:
    #    (a) Strict out-of-sample calibration on 2017-2018 validation negatives (target FAR = 5%)
    #        -> report actual achieved FAR, Mw_50, and real ETS recall on 2019-2020 test data.
    #    (b) Equal test-period FAR = 5% calibration on 2019-2020 negatives for apples-to-apples
    #        sensitivity comparison across detectors (isolating intrinsic skill from threshold drift).
    print("\n[4a] Strict validation calibration on 1,000 val (2017-2018) negatives (q_decoy=0.25)...")
    g_neg_val, ts_neg_val, t1_neg_val, _, _, meta_neg_val = gen.generate_dataset(
        "val", n_samples=1000, pos_fraction=0.0, q_decoy=0.25, seed=201
    )
    g_neg_test, ts_neg_test, t1_neg_test, _, _, meta_neg_test = gen.generate_dataset(
        "test", n_samples=1000, pos_fraction=0.0, q_decoy=0.25, seed=200
    )
    val_thresh_far5, val_test_far5, val_test_decoy_far5 = {}, {}, {}
    thresh_far5, thresh_far1, decoy_far5 = {}, {}, {}
    for name, fn in detectors.items():
        sc_val = fn(g_neg_val, ts_neg_val, t1_neg_val)
        sc_test = fn(g_neg_test, ts_neg_test, t1_neg_test)

        # (a) Strict val-calibrated threshold -> achieved test FAR
        val_thresh_far5[name] = float(np.quantile(sc_val, 0.95))
        val_test_far5[name] = float((sc_test >= val_thresh_far5[name]).mean())
        val_test_decoy_far5[name] = float((sc_test[meta_neg_test["decoy"]] >= val_thresh_far5[name]).mean())
        print(
            f"  {name:28s} | val thr(5%)={val_thresh_far5[name]:7.3f} | "
            f"achieved 2019-20 FAR={val_test_far5[name]*100:5.1f}% (decoy={val_test_decoy_far5[name]*100:5.1f}%)"
        )

        # (b) Equal test-period FAR = 5% threshold
        thresh_far5[name] = float(np.quantile(sc_test, 0.95))
        thresh_far1[name] = float(np.quantile(sc_test, 0.99))
        decoy_far5[name] = float((sc_test[meta_neg_test["decoy"]] >= thresh_far5[name]).mean())

    # 5. Evaluate Detection Probability vs Mw across coupling p (both equal-FAR and val-calibrated)
    mw_grid = [5.2, 5.4, 5.6, 5.8, 6.0, 6.2, 6.4]
    p_grid = [0.0, 0.25, 0.5, 0.75, 1.0]
    recall_far5 = {name: {str(p): [] for p in p_grid} for name in detectors}
    recall_far1 = {name: {str(p): [] for p in p_grid} for name in detectors}
    val_recall_far5 = {name: {str(p): [] for p in p_grid} for name in detectors}
    mw50_far5 = {name: {} for name in detectors}
    val_mw50_far5 = {name: {} for name in detectors}

    print("\nEvaluating Detection Probability vs. Mw across coupling regimes...")
    for p in p_grid:
        for j, mw in enumerate(mw_grid):
            g_pos, ts_pos, t1_pos, _, _, _ = gen.generate_dataset(
                "test", n_samples=200, fixed_mw=mw, p_coupling=p, pos_fraction=1.0,
                seed=300 + int(p * 100) * 10 + j
            )
            for name, fn in detectors.items():
                sc = fn(g_pos, ts_pos, t1_pos)
                recall_far5[name][str(p)].append(float((sc >= thresh_far5[name]).mean()))
                recall_far1[name][str(p)].append(float((sc >= thresh_far1[name]).mean()))
                val_recall_far5[name][str(p)].append(float((sc >= val_thresh_far5[name]).mean()))
        for name in detectors:
            mw50_far5[name][str(p)] = interpolate_mw50(mw_grid, recall_far5[name][str(p)])
            val_mw50_far5[name][str(p)] = interpolate_mw50(mw_grid, val_recall_far5[name][str(p)])

    print("\n=== Minimum Detectable Mw_50 at Equal Test FAR = 5% (Phase 0 v2) ===")
    header = f"{'Method':28s} | " + " | ".join(f"p={p:<4.2f}" for p in p_grid)
    print(header)
    print("-" * len(header))
    for name in detectors:
        row_str = " | ".join(f"{mw50_far5[name][str(p)]:6.2f}" for p in p_grid)
        print(f"{name:28s} | {row_str}")

    real_check = evaluate_real_ets(data_dict, gen, detectors, thresh_far5)
    val_real_check = evaluate_real_ets(data_dict, gen, detectors, val_thresh_far5)
    print(f"\n=== Real 2019-2020 Shikoku ETS Sanity Check (N={real_check['n_events']} events) ===")
    for name in detectors:
        print(
            f"  {name:28s}: equal-FAR5={real_check['recalls_at_far5'][name]*100:5.1f}% | "
            f"val-cal={val_real_check['recalls_at_far5'][name]*100:5.1f}% (test FAR={val_test_far5[name]*100:4.1f}%)"
        )

    results = {
        "mw_grid": mw_grid,
        "p_grid": p_grid,
        "n_stations": gen.N_sta,
        "tremor_per_1e17Nm": gen.tremor_per_1e17Nm,
        "histories": histories,
        "thresh_far5": thresh_far5,
        "thresh_far1": thresh_far1,
        "decoy_far5": decoy_far5,
        "recall_far5": recall_far5,
        "recall_far1": recall_far1,
        "mw50_far5": mw50_far5,
        "real_ets_check": real_check,
        "val_calibrated": {
            "calibration_split": "val (2017-2018)",
            "thresh_far5": val_thresh_far5,
            "achieved_test_far5": val_test_far5,
            "achieved_test_decoy_far5": val_test_decoy_far5,
            "recall_far5": val_recall_far5,
            "mw50_far5": val_mw50_far5,
            "real_ets_check": val_real_check,
        },
    }
    res_path = os.path.join(RESULTS_DIR, "phase0_toy_results.json")
    with open(res_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to {res_path}")

    make_figure(results, os.path.join(FIGURES_DIR, "phase0_toy_detection_limits"))


if __name__ == "__main__":
    main()
