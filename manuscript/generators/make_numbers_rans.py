"""Macros and the RANS table for the Euler mesh study and the RANS ranking check (runs of 30 Nov to 1 Dec 2026).
Reads revision_runs/cfd_overnight/{euler_study/*/result.csv, rans_summary.csv, sepcheck/separation_summary.csv, cases/*/a*_L7*/postProcessing} and the 3.5 mm
recalibration; writes numbers_rans.tex and tables/tab_rans.tex. No number is typed by hand.
usage: python3 make_numbers_rans.py  (run analyze_rans.py first)"""
import os, glob, math
import numpy as np, pandas as pd
from scipy.stats import spearmanr

R = "/Volumes/ExternalOS/Users/muditatrey/Documents/Codes/drone/revision_runs"
O = os.path.join(R, "cfd_overnight"); HERE = os.path.dirname(os.path.abspath(__file__))
M = {}
def m(k, v, fmt="{:.3f}"): M[k] = fmt.format(v) if not isinstance(v, str) else v

# ---------------- Euler mesh study ----------------
rows = []
for f in glob.glob(f"{O}/euler_study/*/result.csv") + [f"{R}/results_v3/cfd/top_turbo_h7/result.csv", f"{R}/results_v3/cfd/top_AL_h5/result.csv"]:
    rows.append(pd.read_csv(f))
e = pd.concat(rows, ignore_index=True); e["c"] = (e.alpha - e.VLM_AoA) < 1
def sm(des, h):
    g = e[(e.design == des) & (e.h_wall_mm == h)]; c, p = g[g.c].iloc[0], g[~g.c].iloc[0]
    return -(p.CMy - c.CMy) / (p.CL - c.CL), c.CL, int(c.nodes)
names = {"top_turbo": "Turbo", "top_AL": "AL"}
cl_by = {}
for des, tag in names.items():
    cl_by[des] = []
    vlm = float(e[e.design == des].VLM_SM.iloc[0]); m(f"NmsVlm{tag}", vlm)
    for h, ht in ((10, "Ten"), (7, "Seven"), (5, "Five"), (3.5, "Fine")):
        s, cl, nn = sm(des, h); cl_by[des].append(cl)
        m(f"Nms{tag}SM{ht}", s); m(f"Nms{tag}Off{ht}", s - vlm); m(f"Nms{tag}Nodes{ht}", nn / 1e3, "{:.0f}")
    s7, s5, s35 = sm(des, 7)[0], sm(des, 5)[0], sm(des, 3.5)[0]
    m(f"Nms{tag}Drop", s7 - s35)
    e21, e32, r = s5 - s7, s35 - s5, 7 / 5
    if e21 * e32 > 0 and abs(e21) > abs(e32):
        p = math.log(e21 / e32) / math.log(r); ext = s35 + (s35 - s5) / (r ** p - 1)
        m(f"Nms{tag}Order", p, "{:.1f}"); m(f"Nms{tag}Ext", ext); m(f"Nms{tag}OffExt", ext - vlm)
m("NmsCLspread", max(max(abs(x - np.mean(v)) for x in v) / np.mean(v) * 100 for v in cl_by.values()), "{:.1f}")   # largest deviation of one level from that design's mean over the four levels, percent

# ---------------- RANS ----------------
d = pd.read_csv(f"{O}/rans_summary.csv")
assert (d.n_angles == 2).all(), "every design needs both angles"
m("NrN", len(d), "{:d}")
rho = spearmanr(d.range_pipeline_km, d.range_rans_km).correlation; m("NrRho", rho, "{:.2f}")
same = list(d.sort_values("range_pipeline_km").design) == list(d.sort_values("range_rans_km").design)
M["NrSameOrder"] = "identical" if same else "different"
m("NrLdLo", (1 - d.LD_ratio.max()) * 100, "{:.0f}"); m("NrLdHi", (1 - d.LD_ratio.min()) * 100, "{:.0f}")
off = d.SM_rans - d.SM_lattice
m("NrOffMean", off.mean()); m("NrOffLo", off.min()); m("NrOffHi", off.max())
m("NrCapEquiv", 0.25 - off.mean()); m("NmsCapEquivExt", 0.25 - float(M["NmsTurboOffExt"]))
m("NrSpreadPipe", d.range_pipeline_km.max() - d.range_pipeline_km.min(), "{:.0f}")
m("NrSpreadRans", d.range_rans_km.max() - d.range_rans_km.min(), "{:.0f}")
D = d.set_index("design")
m("NrGapTAPipe", D.loc["top_turbo", "range_pipeline_km"] - D.loc["top_AL", "range_pipeline_km"], "{:.1f}")
m("NrGapTARans", D.loc["top_turbo", "range_rans_km"] - D.loc["top_AL", "range_rans_km"], "{:.1f}")
m("NrGapAAPipe", D.loc["top_AL", "range_pipeline_km"] - D.loc["top_adapt10", "range_pipeline_km"], "{:.1f}")
m("NrGapAARans", D.loc["top_AL", "range_rans_km"] - D.loc["top_adapt10", "range_rans_km"], "{:.1f}")

def coeff(case):
    f = sorted(glob.glob(f"{case}/postProcessing/forceCoeffs1/*/coefficient*.dat"))[-1]
    a = np.loadtxt(f, comments="#")[-100:]; return a[:, 1].mean(), a[:, 4].mean(), a[:, 4].std()
def cells(case):
    t = [l for l in open(f"{case}/log.snappyHexMesh") if l.startswith("Layer mesh")][-1]
    return int(t.split("cells:")[1].split()[0])
def cover(case):
    t = [l for l in open(f"{case}/log.snappyHexMesh") if l.startswith("wing ")][-1].split()
    return float(t[3]), float(t[5])
cs, cv, clstd = [], [], []
for n in D.index:
    for c in glob.glob(f"{O}/cases/{n}/a*_L7"):
        if "SOLVED" in open(f"{c}/run.log").read():
            cs.append(cells(c)); cv.append(cover(c)[1]); clstd.append(coeff(c)[2])
m("NrCellsLo", min(cs) / 1e6, "{:.1f}"); m("NrCellsHi", max(cs) / 1e6, "{:.1f}")
sep = pd.read_csv(f"{O}/sepcheck/separation_summary.csv"); sep = sep[sep.case.str.endswith("_L7")]   # separation check, production RANS meshes
assert len(sep) == 2 * len(d), len(sep)
m("NrSepMax", sep.rev_pct.max(), "{:.2f}"); m("NrSepTEShare", math.floor(sep.rev_te_share_pct.min()), "{:d}")   # largest reversed-shear area, %; smallest share of it aft of 90% chord, rounded down so that "or more" holds, %
m("NrCovLo", min(cv), "{:.0f}"); m("NrCovHi", max(cv), "{:.0f}"); m("NrClStdMax", max(clstd), "{:.4f}")
for n, tag in (("top_turbo", "Turbo"), ("top_AL", "AL")):
    a = D.loc[n]; c7 = glob.glob(f"{O}/cases/{n}/a*_L7")[0] if False else None
    base = sorted(glob.glob(f"{O}/cases/{n}/a*_L7h20"))[0]; coarse = base.replace("_L7h20", "_L7")
    cd1, cl1, _ = coeff(coarse); cd2, cl2, _ = coeff(base)
    m(f"Nrm{tag}dCL", (cl2 / cl1 - 1) * 100, "{:.1f}"); m(f"Nrm{tag}dCD", (cd2 / cd1 - 1) * 100, "{:.1f}")
    m(f"Nrm{tag}Cells", cells(base) / 1e6, "{:.1f}")
m("NrmdCLlo", min(float(M["NrmTurbodCL"]), float(M["NrmALdCL"])), "{:.0f}"); m("NrmdCLhi", max(float(M["NrmTurbodCL"]), float(M["NrmALdCL"])), "{:.0f}")
m("NrmdCDmax", max(abs(float(M["NrmTurbodCD"])), abs(float(M["NrmALdCD"]))), "{:.1f}")

with open(os.path.join(HERE, "numbers_rans.tex"), "w") as f:
    f.write("% generated by make_numbers_rans.py; do not edit\n")
    for k, v in M.items(): f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

e35 = pd.read_csv(f"{R}/recal_h35/cfd_calibration/cfd_points.csv").set_index("design").SM_euler   # Euler at 3.5 mm (recalibration)
lab = {"top_turbo": "TuRBO", "top_AL": "AL", "top_adapt10": "adapt10", "top_local10": "local10", "top_local5": "local5"}
t = ["\\begin{tabular}{@{}lrrrrrrr@{}}", "\\toprule",
     "Best design of & \\multicolumn{2}{c}{Range (km)} & \\multicolumn{2}{c}{$L/D$ at cruise $C_L$} & \\multicolumn{3}{c}{Static margin} \\\\",
     "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(l){6-8}",
     " & lattice & RANS-based & lattice & RANS & lattice & Euler & RANS \\\\", "\\midrule"]
for n, r in d.sort_values("range_pipeline_km", ascending=False).iterrows():
    t.append(f"{lab[r.design]} & {r.range_pipeline_km:.1f} & {r.range_rans_km:.1f} & {r.LD_pipeline:.2f} & {r.LD_rans_used:.2f} & {r.SM_lattice:.3f} & {e35[r.design]:.3f} & {r.SM_rans:.3f} \\\\")
t += ["\\bottomrule", "\\end{tabular}"]
os.makedirs(os.path.join(HERE, "tables"), exist_ok=True)
open(os.path.join(HERE, "tables/tab_rans.tex"), "w").write("\n".join(t) + "\n")
print("\n".join(f"{k} = {v}" for k, v in M.items()))
