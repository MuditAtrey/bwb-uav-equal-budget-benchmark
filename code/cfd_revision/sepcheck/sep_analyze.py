"""Separation check of the RANS cases: share of the wetted wing area with reversed streamwise wall shear.
Reads postProcessing/wingSurf/<t>/wing.vtk (wallShearStress sampled on the wing patch, legacy ASCII VTK) of each case.
OpenFOAM's wallShearStress is the stress the wall exerts on the fluid, so attached flow has tau . e_inf < 0 and reversed flow > 0.
Faces whose normal is within 25 deg of the flow direction (blunt trailing-edge base, propeller-facing faces) are excluded,
and faces with |tau| below 2% of the median magnitude are counted as neutral (stagnation and attachment lines).
Location: local chord fraction from the x extent of the surface in spanwise strips of 10 mm.
usage: python sep_analyze.py CASEDIR [CASEDIR ...]  (prints one row per case and writes separation_summary.csv next to this script)"""
import sys, os, glob, re
import numpy as np

def read_vtk(f):
    t = open(f).read().split()
    i = t.index("POINTS"); n = int(t[i + 1]); P = np.array(t[i + 3:i + 3 + 3 * n], float).reshape(n, 3)
    i = t.index("POLYGONS"); m = int(t[i + 1]); k = i + 3; faces = []
    for _ in range(m):
        c = int(t[k]); faces.append([int(x) for x in t[k + 1:k + 1 + c]]); k += 1 + c
    i = t.index("wallShearStress")          # FIELD format: wallShearStress 3 <nfaces> float, then values
    assert int(t[i + 1]) == 3 and int(t[i + 2]) == m
    start = i + 4
    T = np.array(t[start:start + 3 * m], float).reshape(m, 3)
    return P, faces, T

def geom(P, faces):
    A, N, Cc = [], [], []
    for fc in faces:
        p = P[fc]; c = p.mean(0); s = np.zeros(3)
        for a in range(len(fc)): s += np.cross(p[a] - c, p[(a + 1) % len(fc)] - c)
        ar = np.linalg.norm(s) / 2; A.append(ar); N.append(s / (2 * ar) if ar > 0 else s); Cc.append(c)
    return np.array(A), np.array(N), np.array(Cc)

rows = []
for case in sys.argv[1:]:
    f = sorted(glob.glob(f"{case}/postProcessing/wingSurf/*/wing.vtk"))[-1]
    alpha = int(os.path.basename(case.rstrip("/")).split("_")[0][1:]) / 100
    a = np.radians(alpha); e = np.array([np.cos(a), 0, np.sin(a)])
    P, faces, T = read_vtk(f); A, N, C = geom(P, faces)
    ts = T @ e; mag = np.linalg.norm(T, axis=1)
    use = np.abs(N @ e) < np.cos(np.radians(25))
    neutral = mag < 0.02 * np.median(mag[use])
    rev = use & ~neutral & (ts > 0)
    # local chord fraction in 10 mm spanwise strips
    xc = np.zeros(len(A)); yb = np.round(C[:, 1] / 0.01)
    for s in np.unique(yb):
        k = yb == s; x0, x1 = C[k, 0].min(), C[k, 0].max(); xc[k] = (C[k, 0] - x0) / max(x1 - x0, 1e-9)
    upper = N[:, 2] < 0     # patch normals point into the wing: upper surface has n_z < 0
    Aw = A[use].sum()
    # convention checks: attached share (tau . e < 0) must dominate; upper-surface faces (n_z < 0) must sit above lower ones in each strip
    att = 100 * A[use & ~neutral & (ts < 0)].sum() / Aw
    zup = np.median(C[upper & (np.abs(C[:, 1]) < 0.15), 2]) > np.median(C[~upper & (np.abs(C[:, 1]) < 0.15), 2])
    r = dict(case=case.split("cases/")[-1], alpha=alpha, rev_pct=100 * A[rev].sum() / Aw,
             rev_upper_aft_pct=100 * A[rev & upper & (xc > 0.5)].sum() / Aw,
             rev_le_pct=100 * A[rev & (xc < 0.1)].sum() / Aw, rev_te_share_pct=100 * A[rev & (xc > 0.9)].sum() / A[rev].sum() if rev.any() else float("nan"), attached_pct=att, upper_ok=bool(zup), nfaces=len(A))
    ys = C[rev, 1]
    r["rev_span"] = f"{ys.min():.2f}..{ys.max():.2f} m" if rev.any() else "none"
    print(" ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))
    rows.append(r)
import csv
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "separation_summary.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
