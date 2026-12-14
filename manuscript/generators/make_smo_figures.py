"""Generate polished SMO figures into the manuscript figures folder from verified revision_runs data.

Generates:
  - figures/fig_protocol.pdf
  - figures/fig_sm_calibration.pdf
  - figures/figure2_geometric_manifold.pdf
  - figures/fig_parity.pdf

Read-only with respect to revision_runs/ and flying_wing_optimizer/.
Usage:
  python3 make_smo_figures.py  (set the paths below to your layout)
"""
import json
import os
import sys
import glob
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
from flying_wing_optimizer.geometry import build_wing_geometry

RUNS = os.path.join(REPO, "revision_runs")
V3 = os.path.join(RUNS, "results_v3")
CALD = os.path.join(RUNS, "recal_h35", "cfd_calibration")
OOSD = os.path.join(RUNS, "recal_h35", "cfd_oos")
DB_PATH = os.path.join(REPO, "flying_wing_optimizer", "results", "database.csv")
RANS_PATH = os.path.join(RUNS, "cfd_overnight", "rans_summary.csv")
PARITY_PATH = os.path.join(RUNS, "results_revision", "surrogate_parity.csv")
OUT_DIR = os.path.join(HERE, "figures")
os.makedirs(OUT_DIR, exist_ok=True)

# Exact energy-basis conversion factor: e_u = 48*5.0*3.6*0.80/3.400 Wh/kg = 203.2941 Wh/kg
F = (48.0 * 5.0 * 3.6 * 0.80 / 3.400) / 160.0

# Palette and typography matching figstyle.py (STIX serif, colorblind-safe contrast)
K = "#000000"
NAVY = "#0b1a6e"
CRIMSON = "#dc143c"
GREEN = "#0b6623"
GREY = "#6e6e6e"
LGREY = "#c8c8c8"
LBLUE = "#dfe5f6"
LGREEN = "#dff0df"
LRED = "#f9dfe4"
LGREYF = "#f3f4f6"


def apply_style(size=9.0):
    mpl.rcParams.update({
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": size,
        "axes.labelsize": size,
        "axes.titlesize": size,
        "legend.fontsize": size - 1.2,
        "xtick.labelsize": size - 0.5,
        "ytick.labelsize": size - 0.5,
        "axes.linewidth": 0.8,
        "axes.edgecolor": K,
        "axes.labelcolor": K,
        "text.color": K,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.color": K,
        "ytick.color": K,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "lines.linewidth": 1.5,
        "lines.markersize": 4.5,
        "legend.frameon": True,
        "legend.fancybox": False,
        "legend.edgecolor": GREY,
        "legend.framealpha": 1.0,
        "patch.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": "#d9d9d9",
        "grid.linestyle": (0, (4, 3)),
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
    })


def build_fig_protocol():
    db = pd.read_csv(DB_PATH, low_memory=False)
    p1 = db[db.evaluation_type.str.startswith("Phase1")]
    n_pool = len(p1)
    pct_feas = 100.0 * p1.is_valid.mean()

    v4 = json.load(open(os.path.join(V3, "v4_summary", "v4_summary.json")))
    pool_best = v4["pool_best"]

    rans_df = pd.read_csv(RANS_PATH)
    n_rans = len(rans_df)

    long_files = glob.glob(os.path.join(V3, "long_budget", "**", "*.csv"), recursive=True)
    n_long_budget = len(pd.read_csv(long_files[0]))

    cj = json.load(open(os.path.join(CALD, "calibration.json")))
    oos = pd.read_csv(os.path.join(OOSD, "oos_validation.csv"))
    n_cal = cj["n_designs"]
    n_oos = len(oos)

    apply_style(8.5)
    fig, ax = plt.subplots(figsize=(7.4, 4.05))
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 56.0)
    ax.axis("off")

    def box(x, y, w, h, lines, bold_n=0, fc="white", ec=NAVY, lw=1.0, ls="-",
            title_fs=8.0, body_fs=7.3, line_gap=3.3):
        ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h,
                boxstyle="round,pad=0.25,rounding_size=0.9",
                fc=fc, ec=ec, lw=lw, ls=ls, clip_on=False,
            )
        )
        n = len(lines)
        yc = y + h / 2.0
        for i, line in enumerate(lines):
            yy = yc + ((n - 1) / 2.0 - i) * line_gap
            is_title = i < bold_n
            ax.text(
                x + w / 2.0, yy, line,
                ha="center", va="center",
                fontsize=title_fs if is_title else body_fs,
                fontweight="bold" if is_title else "normal",
                color=K,
            )

    def arrow(x0, y0, x1, y1, color=NAVY, lw=1.1, ls="-"):
        ax.add_patch(
            FancyArrowPatch(
                (x0, y0), (x1, y1),
                arrowstyle="-|>", mutation_scale=9.5,
                lw=lw, ls=ls, color=color, shrinkA=0, shrinkB=0, clip_on=False,
            )
        )

    # Column 1 (x=1..21): shared pool, external surrogate-free baseline, uninformed controls
    c1 = dict(bold_n=1, title_fs=8.0, body_fs=7.1, line_gap=3.1)
    box(1.0, 37.0, 20.0, 15.5, ["Shared initial pool", f"{n_pool:,} LHS designs", f"{pct_feas:.1f}% feasible", f"best {pool_best:.1f} km"],
        fc=LBLUE, ec=NAVY, **c1)
    box(1.0, 19.5, 20.0, 13.5, ["External baseline", "CMA-ES, no model", "starts at pool best", "287 evals, 20 seeds"],
        fc="#e6dcf0", ec="#6a3d9a", **c1)
    box(1.0, 2.5, 20.0, 13.5, ["Uninformed controls", "LHS, uniform", "(no initial pool)", "287 evals, 10 seeds"],
        fc=LGREYF, ec=GREY, **c1)
    arrow(11.0, 36.75, 11.0, 33.25, color="#6a3d9a", ls="--")

    # Column 2 (x=25.5..61.5): 3-level matched-control decomposition
    ax.add_patch(
        FancyBboxPatch(
            (25.5, 2.0), 36.0, 52.0,
            boxstyle="round,pad=0.25,rounding_size=1.0",
            fc="white", ec=NAVY, lw=1.0, ls=(0, (5, 3)), clip_on=False,
        )
    )
    ax.text(
        43.5, 51.3, "Matched-control decomposition",
        ha="center", va="center", fontsize=8.4, fontweight="bold", color=NAVY,
    )

    lv = dict(bold_n=1, title_fs=7.7, body_fs=7.1, line_gap=3.4)
    box(27.5, 38.6, 32.0, 8.6, [r"Level 1 ($\Delta_{\mathrm{loc}}$): fixed-parent local",
                                "local10, local5 (static pool parents)"], fc=LGREYF, ec=NAVY, **lv)
    box(27.5, 26.9, 32.0, 8.6, [r"Level 2 ($\Delta_{\mathrm{ctr}}$): moving center",
                                "adapt10 (batch 6, top-20 parents)"], fc=LGREEN, ec=GREEN, **lv)
    box(27.5, 15.2, 32.0, 8.6, [r"Level 3 ($\Delta_{\mathrm{tr}}$): trust region, no model",
                                "TR-random (TuRBO box, random batches)"], fc=LBLUE, ec=NAVY, **lv)
    box(27.5, 3.5, 32.0, 8.6, [r"Level 4 ($\Delta_{\mathrm{sur}}$): surrogate + acquisition",
                               "AL, AL-R (MLP+RF), TuRBO (GP)"], fc=LRED, ec=CRIMSON, **lv)

    # Telescopic arrows connecting decomposition levels
    arrow(43.5, 38.4, 43.5, 35.7, color=NAVY, lw=1.05)
    arrow(43.5, 26.7, 43.5, 24.0, color=GREEN, lw=1.05)
    arrow(43.5, 15.0, 43.5, 12.3, color=NAVY, lw=1.05)

    # Column 3 (x=65.5..99): Equal budget, Outcome, Audits
    box(
        65.5, 35.5, 15.5, 16.0,
        [
            "Equal budget",
            "287 evals/run",
            "10 to 20 seeds",
        ],
        bold_n=1, fc=LRED, ec=CRIMSON, title_fs=8.0, body_fs=7.2, line_gap=3.7,
    )

    box(
        83.5, 35.5, 15.5, 16.0,
        [
            "Outcome",
            "Best feasible",
            "range & stats",
            "(Welch, Holm)",
        ],
        bold_n=1, fc="white", ec=NAVY, title_fs=8.0, body_fs=7.1, line_gap=3.3,
    )

    box(
        65.5, 2.0, 33.5, 27.5,
        [
            "Verification and sensitivity audits",
            "Grid refinement; AeroBuildup & NeuralFoil",
            f"3.5 mm SU2 Euler SM cal. (n={n_cal} + {n_oos} OOS)",
            f"OpenFOAM RANS ranking check (n={n_rans})",
            f"{n_long_budget}-eval continuation (n={len(long_files)} runs)",
            "Pool size (288 to 9,800), bounds, PoF",
        ],
        bold_n=1, fc=LGREEN, ec=GREEN, title_fs=7.9, body_fs=7.1, line_gap=4.1,
    )

    # Flow arrows
    arrow(21.25, 42.9, 27.25, 42.9, color=NAVY)
    arrow(21.25, 26.0, 25.25, 26.0, color="#6a3d9a", ls="--")
    arrow(21.25, 9.0, 25.25, 9.0, color=GREY, ls="--")
    arrow(61.75, 43.5, 65.25, 43.5, color=NAVY)
    arrow(81.25, 43.5, 83.25, 43.5, color=NAVY)
    arrow(91.25, 35.25, 91.25, 29.75, color=NAVY)

    out_pdf = os.path.join(OUT_DIR, "fig_protocol.pdf")
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Wrote {out_pdf}")


def build_fig_sm_calibration():
    from matplotlib.lines import Line2D
    cj = json.load(open(os.path.join(CALD, "calibration.json")))
    cp = pd.read_csv(os.path.join(CALD, "cfd_points.csv"))
    rr = pd.read_csv(os.path.join(CALD, "rerank_per_run_fix.csv"))
    oos = pd.read_csv(os.path.join(OOSD, "oos_validation.csv"))
    cap = cj["SM_vlm_cap_equiv"]

    # Printed at full text width (~174 mm); every label and legend sits outside the data region
    apply_style(9.5)
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.55), gridspec_kw={"width_ratios": [1.0, 1.1]})

    # Panel (a): 3.5 mm SU2 Euler vs VLM static margin
    a = ax[0]
    xs = np.linspace(0.04, 0.27, 60)
    a.plot(xs, xs, color=GREY, lw=0.9, ls=(0, (2, 2)), zorder=1)
    a.plot(xs, cj["a"] + cj["b"] * xs, color=NAVY, lw=1.5, zorder=2)
    a.axhline(0.25, color=CRIMSON, lw=1.0, zorder=1)
    a.axvline(cap, color=NAVY, lw=1.0, ls=":", zorder=1)
    arm_sweep = cp[cp.src == "results_v3"]; earlier_ref = cp[cp.src != "results_v3"]
    kw = dict(edgecolor="white", linewidth=0.45)
    a.scatter(arm_sweep.SM_vlm, arm_sweep.SM_euler, s=24, marker="o", color=NAVY, zorder=3, **kw)
    a.scatter(earlier_ref.SM_vlm, earlier_ref.SM_euler, s=26, marker="s", color=CRIMSON, zorder=3, **kw)
    a.scatter(oos.SM_vlm, oos.SM_euler, s=30, marker="^", color=GREEN, zorder=4, **kw)
    a.set_xlim(0.04, 0.27); a.set_ylim(0.04, 0.30)
    a.set_xlabel("Static margin, VLM pipeline"); a.set_ylabel("Static margin, Euler CFD")
    a.set_title("(a) Euler against VLM static margin", fontsize=9.5, loc="left")

    # Panel (b): mean best-of-run range under the VLM band and under the calibrated band
    b = ax[1]
    grp = {"AL (soft)": "AL", "AL-R": "AL-R", "AL hard weight": "AL hard gate", "TuRBO": "TuRBO", "TuRBO extra": "TuRBO",
           "TuRBO + feas weight": "TuRBO+w", "TR-random": "TR-random", "CMA-ES": "CMA-ES", "adapt10": "adapt10", "local10": "local10", "local5": "local5",
           "local5 (v3 extra)": "local5", "lhs": "LHS", "lhs (v3 extra)": "LHS", "uniform": "uniform", "uniform (v3 extra)": "uniform"}
    r_ = rr[rr.arm.isin(grp)].copy(); r_["g"] = r_.arm.map(grp)
    order = ["LHS", "uniform", "local5", "local10", "AL", "adapt10", "TR-random", "AL-R", "AL hard gate", "CMA-ES", "TuRBO", "TuRBO+w"]
    for i, g in enumerate(order):
        x_ = r_[r_.g == g]; vlm_m = x_.best_vlm.mean() * F; cal_m = x_.best_cal.mean() * F; k = int(x_.champ_infeasible.sum())
        b.scatter(cal_m, i, s=26, color=NAVY, zorder=4, edgecolor="white", linewidth=0.4)
        b.text(cal_m + 4, i, f"{vlm_m - cal_m:.1f} km, {k}/{len(x_)}", va="center", fontsize=8.3, color=CRIMSON if k else K)
    b.set_yticks(range(len(order))); b.set_yticklabels(order)
    b.set_xlim(285, 455); b.set_ylim(-0.6, len(order) - 0.4); b.grid(axis="y", visible=False)
    b.set_xlabel("Mean best-of-run range, calibrated band, km")
    b.set_title("(b) Effect of the calibrated band on each strategy", fontsize=9.5, loc="left")

    # each panel gets its own legend directly below its axes
    Ha = [Line2D([], [], color=NAVY, marker="o", ls="", ms=5, mec="white", label=f"arm best & sweep (n={len(arm_sweep)})"),
          Line2D([], [], color=CRIMSON, marker="s", ls="", ms=5, mec="white", label=f"pool & baseline (n={len(earlier_ref)})"),
          Line2D([], [], color=GREEN, marker="^", ls="", ms=5.5, mec="white", label=f"held-out best (n={len(oos)})"),
          Line2D([], [], color=GREY, lw=0.9, ls=(0, (2, 2)), label="1:1 line"),
          Line2D([], [], color=NAVY, lw=1.5, label=f"fit, $R^2 = {cj['r2']:.3f}$"),
          Line2D([], [], color=CRIMSON, lw=1.0, label="physical cap 0.25"),
          Line2D([], [], color=NAVY, lw=1.0, ls=":", label=f"equivalent VLM cap {cap:.3f}")]
    Hb = [Line2D([], [], color=NAVY, marker="o", ls="", ms=5, mec="white", label=f"mean best range, calibrated band (VLM cap {cap:.3f})"),
          Line2D([], [], color="none", ls="", label="label: mean loss against the VLM band (km), runs whose"),
          Line2D([], [], color="none", ls="", label="best design leaves the calibrated band (red if any)")]
    lk = dict(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=8.3, frameon=False, handletextpad=0.5, labelspacing=0.35, borderaxespad=0.0)
    a.legend(handles=Ha, ncol=2, columnspacing=1.0, **lk)
    lb = b.legend(handles=Hb, ncol=1, **lk)
    fig.tight_layout(w_pad=1.5)
    out_pdf = os.path.join(OUT_DIR, "fig_sm_calibration.pdf")
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Wrote {out_pdf}")


def build_fig_planform():
    db = pd.read_csv(DB_PATH, low_memory=False)
    v = db[db.is_valid.astype(bool)]
    r = v.loc[v.range_calm_km.idxmax()]
    keys = [
        "sweep_inner", "sweep_outer", "y_blend", "c_root", "c_blend",
        "taper", "theta0", "theta1", "theta2", "tip_twist",
    ]
    ap, _ = build_wing_geometry(
        *[float(r[k]) for k in keys],
        battery_mass=float(r.battery_mass),
        winglet_sweep_deg=float(r.winglet_sweep_deg),
        winglet_twist_deg=float(r.winglet_twist_deg),
    )
    xs = ap.wings[0].xsecs
    y = np.array([float(s.xyz_le[1]) for s in xs])
    le = np.array([float(s.xyz_le[0]) for s in xs])
    te = le + np.array([float(s.chord) for s in xs])
    yb, cr, cb = float(r.y_blend), float(r.c_root), float(r.c_blend)
    nm = y <= 0.70 + 1e-9

    t = np.tan(np.radians(float(r.sweep_inner)))
    xi = np.linspace(0, 1, 100)
    yl = xi * yb
    xle = t * yb * (2 * xi**2 - xi**3)
    xte = cr + (t * yb + cb - cr) * xi

    Y = np.r_[yl, y[(y > yb) & nm]]
    LE = np.r_[xle, le[(y > yb) & nm]]
    TE = np.r_[xte, te[(y > yb) & nm]]
    ct = te[nm][-1] - le[nm][-1]

    # Single column is 76 mm (2.99 in); 0.92 * linewidth = 2.75 in.
    # Render at ~3.25 in width with >= 9.6 pt sans-serif so printed size >= 8.1 pt.
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 9.8,
        "axes.labelsize": 10.2,
        "xtick.labelsize": 9.6,
        "ytick.labelsize": 9.6,
        "axes.linewidth": 0.8,
        "axes.edgecolor": K,
        "axes.labelcolor": K,
        "text.color": K,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": False,
        "ytick.right": False,
        "axes.grid": False,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
    })

    fig, ax = plt.subplots(figsize=(3.45, 2.8))
    ax.fill_between(Y, LE, TE, color=NAVY, alpha=0.11, lw=0)
    ax.plot(Y, LE, color=NAVY, lw=1.6)
    ax.plot(Y, TE, color=NAVY, lw=1.6)
    wmask = ~nm | (y >= 0.70 - 1e-9)
    ax.plot(y[wmask], le[wmask], color=NAVY, ls="--", lw=1.1)
    ax.plot(y[wmask], te[wmask], color=NAVY, ls="--", lw=1.1)

    ax.plot([0, 0], [0, cr], color=CRIMSON, lw=2.2)
    ax.plot([yb, yb], [np.interp(yb, Y, LE), np.interp(yb, Y, TE)], color=GREY, ls=":", lw=1.1)
    ax.plot([0.70, 0.70], [le[nm][-1], te[nm][-1]], color=GREY, ls=":", lw=1.1)
    ax.plot([0, 0], [cr, cr + 0.19], color=GREY, lw=3.2, alpha=0.55)

    # Clean, uncluttered callouts (>= 9.6 pt) with zero overlapping leader lines
    ax.text(-0.018, cr * 0.50, r"$c_r$", ha="right", va="center", fontsize=10.4, color=CRIMSON, fontweight="bold")
    ax.text(yb - 0.015, np.interp(yb, Y, LE) + cb * 0.50, r"$c_b$", ha="right", va="center", fontsize=10.4, color="#444444")
    ax.text(yb - 0.005, np.interp(yb, Y, TE) + 0.015, r"$y_b$", ha="center", va="top", fontsize=10.2, color="#444444")

    ax.text(0.032, 0.25, "MH91", fontsize=9.8, color=CRIMSON, fontweight="bold", va="center")
    ax.text(0.35, 0.435, "MH60", fontsize=9.8, color="#444444", va="center")
    ax.text(0.025, cr + 0.205, "pusher nacelle", fontsize=9.6, color="#555555", va="center")
    ax.text(0.77, le[-1] - 0.085, "winglet", fontsize=9.6, color="#555555", ha="center", va="bottom")

    ar = dict(arrowstyle="-", color="#555555", lw=0.75)
    ax.annotate(
        r"cubic LE ($\Lambda_\mathrm{in}$)",
        xy=(yb * 0.48, np.interp(yb * 0.48, Y, LE)),
        xytext=(0.24, 0.015),
        fontsize=9.6, color=K, arrowprops=ar, va="center", ha="left",
    )
    ax.annotate(
        "straight TE",
        xy=(yb * 0.36, np.interp(yb * 0.36, Y, TE)),
        xytext=(0.025, 0.575),
        fontsize=9.6, color=K, arrowprops=ar, va="center", ha="left",
    )
    ax.annotate(
        r"$c_t = \lambda c_b$",
        xy=(0.70, te[nm][-1]),
        xytext=(0.61, 0.735),
        fontsize=9.6, color="#444444", arrowprops=ar, va="center", ha="right",
    )
    ax.annotate(
        r"outer LE ($\Lambda_\mathrm{out}$)" + "\nlinear taper",
        xy=(0.50, np.interp(0.50, Y, LE)),
        xytext=(0.54, 0.20),
        fontsize=9.6, color=K, arrowprops=ar, va="center", ha="left",
    )

    ax.set_xlabel("Spanwise $y$ (m)", fontsize=10.2)
    ax.set_ylabel("Chordwise $x$ (m)", fontsize=10.2)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax.set_yticks([0.0, 0.2, 0.4, 0.6])
    ax.set_xlim(-0.08, 0.88)
    ax.set_ylim(0.79, -0.05)
    ax.set_aspect("equal")

    fig.tight_layout()
    out_pdf = os.path.join(OUT_DIR, "figure2_geometric_manifold.pdf")
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Wrote {out_pdf}")


def build_fig_parity():
    pr = pd.read_csv(PARITY_PATH)
    apply_style(9.5)
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.9))
    panels = [
        ("random", "(a) random 80/20 split", NAVY),
        ("shift", "(b) trained on pool, tested on later designs", CRIMSON),
    ]
    for a, (panel, ttl, col) in zip(ax, panels):
        d = pr[pr.panel == panel]
        y, mu, sd = d.y * F, d.mu * F, d.sd * F
        r2 = 1.0 - ((y - mu) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        if panel == "shift":
            a.errorbar(y, mu, yerr=sd, fmt="none", ecolor=col, alpha=0.25, lw=0.6, zorder=1)
        a.scatter(y, mu, s=8, color=col, alpha=0.72, edgecolor="none", zorder=2)
        lo_, hi_ = (
            (40.0, 420.0)
            if panel == "random"
            else (float(min(y.min(), mu.min())) - 8.0, float(max(y.max(), mu.max())) + 8.0)
        )
        a.plot([lo_, hi_], [lo_, hi_], color=K, lw=0.7, ls=(0, (2, 2)))
        a.set_xlim(lo_, hi_)
        a.set_ylim(lo_, hi_)
        a.text(0.05, 0.93, f"$R^2$ = {r2:.3f}\nn = {len(d)}", transform=a.transAxes, fontsize=8.5, va="top")
        a.set_title(ttl, fontsize=8.8, loc="left")
        a.set_xlabel("Computed range, km")
        a.set_ylabel("Surrogate range, km")

    fig.tight_layout()
    out_pdf = os.path.join(OUT_DIR, "fig_parity.pdf")
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Wrote {out_pdf}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--with-protocol", action="store_true", help="Also regenerate fig_protocol.pdf")
    args = p.parse_args()
    if args.with_protocol:
        build_fig_protocol()
    build_fig_sm_calibration()
    build_fig_planform()
    build_fig_parity()
