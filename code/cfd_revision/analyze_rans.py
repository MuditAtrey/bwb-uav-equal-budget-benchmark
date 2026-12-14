"""Compare RANS (OpenFOAM, k-omega SST) with the lattice pipeline for the best design of each search arm.
For each design: RANS forces at the lattice cruise angle a0 and at a0+2 deg (when available). L/D is interpolated linearly in
alpha to the pipeline's cruise CL (matched lift). The RANS-based range scales the pipeline range by L/D_RANS / L/D_pipeline
(Breguet electric range is linear in L/D at fixed mass and energy, and mass is a pipeline quantity in both).
Static margin from two angles: SM = -(Cm2 - Cm1)/(CL2 - CL1), moment about the pipeline centre of gravity, chord c_ref.
usage: python3 analyze_rans.py   (writes rans_summary.csv and RANS_SUMMARY.md)"""
import sys, os, json, glob, warnings
B = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(B, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "revision_runs/results_revision/scripts")); sys.path.insert(0, ROOT); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import spearmanr, kendalltau
from cfd_run import vlm_ref
from cfd_geom import KEYS

DES = ["top_turbo", "top_AL", "top_adapt10", "top_local10", "top_local5"]
sel = pd.read_csv(os.path.join(ROOT, "revision_runs/results_v3/cfd/cfd_selection.csv")).set_index("name")
eul = pd.read_csv(os.path.join(ROOT, "revision_runs/results_v3/cfd_calibration/cfd_points.csv"))
eul = eul[eul.src == "results_v3"].set_index("design")

def coeffs(case):
    f = glob.glob(os.path.join(case, "postProcessing/forceCoeffs1/*/coefficient*.dat"))
    if not f: return None
    d = np.loadtxt(sorted(f)[-1], comments="#"); w = d[-100:]
    return dict(it=int(d[-1, 0]), Cd=w[:, 1].mean(), Cl=w[:, 4].mean(), Cm=w[:, 7].mean(), Cl_std=w[:, 4].std(), Cd_std=w[:, 1].std())

rows = []
for n in DES:
    r = json.load(open(os.path.join(B, "cases", n, "ref.json")))
    p = vlm_ref(np.array([r["design"][k] for k in KEYS]))
    cases = {}
    for c in glob.glob(os.path.join(B, "cases", n, "a*_L7")):
        if "SOLVED" not in open(os.path.join(c, "run.log")).read(): continue
        a = int(os.path.basename(c).split("_")[0][1:]) / 100; k = coeffs(c)
        if k: cases[round(a - r["alpha0"])] = dict(alpha=a, **k)
    row = dict(design=n, range_pipeline_km=sel.loc[n, "range"] * 1.2706, LD_pipeline=p["L_D"], CL_pipeline=p["CL"], CD_pipeline=p["CD"],
               SM_lattice=p["SM"], SM_euler_7mm=eul.loc[n, "SM_euler"] if n in eul.index else np.nan, n_angles=len(cases))
    if 0 in cases:
        c0 = cases[0]; row.update(CL_rans_a0=c0["Cl"], CD_rans_a0=c0["Cd"], LD_rans_a0=c0["Cl"] / c0["Cd"], iters_a0=c0["it"], Cl_std_a0=c0["Cl_std"])
        if 2 in cases:
            c2 = cases[2]; t = (p["CL"] - c0["Cl"]) / (c2["Cl"] - c0["Cl"])
            cd = c0["Cd"] + t * (c2["Cd"] - c0["Cd"]); row.update(CD_rans_matched=cd, LD_rans_matched=p["CL"] / cd, alpha_rans_matched=c0["alpha"] + 2 * t,
                SM_rans=-(c2["Cm"] - c0["Cm"]) / (c2["Cl"] - c0["Cl"]))
        ld = row.get("LD_rans_matched", row["LD_rans_a0"])
        row.update(LD_rans_used=ld, LD_ratio=ld / p["L_D"], range_rans_km=row["range_pipeline_km"] * ld / p["L_D"])
    rows.append(row)
d = pd.DataFrame(rows); d.to_csv(os.path.join(B, "rans_summary.csv"), index=False)
ok = d.dropna(subset=["range_rans_km"])
rho = spearmanr(ok.range_pipeline_km, ok.range_rans_km).correlation if len(ok) > 2 else np.nan
tau = kendalltau(ok.range_pipeline_km, ok.range_rans_km).correlation if len(ok) > 2 else np.nan
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
cols = ["design", "n_angles", "range_pipeline_km", "range_rans_km", "LD_pipeline", "LD_rans_used", "LD_ratio", "CL_pipeline", "CL_rans_a0", "CD_rans_a0", "SM_lattice", "SM_euler_7mm", "SM_rans"]
t = d[[c for c in cols if c in d]].round(4); txt = "| " + " | ".join(t.columns) + " |\n|" + "---|" * len(t.columns) + "\n" + "\n".join("| " + " | ".join(str(x) for x in r) + " |" for r in t.values)
md = f"# RANS check of the range ranking\n\n{txt}\n\nRanking agreement over {len(ok)} designs: Spearman rho = {rho:.3f}, Kendall tau = {tau:.3f}.\n"
open(os.path.join(B, "RANS_SUMMARY.md"), "w").write(md); print(md)
