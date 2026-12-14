"""Watertight STL of the wing + winglet (same lofted solid as the Euler meshes, cfd_mesh.build) and reference values for a RANS case.
usage: DESIGNS_JSON=... python3 rans_geom.py NAME OUTDIR
Writes OUTDIR/wing.stl (metres, closed solid that extends 30 mm below y=0 so snappyHexMesh cuts it cleanly at the symmetry plane)
and OUTDIR/ref.json (cruise AoA, speed, half reference area, reference chord, moment centre, lattice CL/CD/SM)."""
import sys, os, json, warnings
ROOT = "/Volumes/ExternalOS/Users/muditatrey/Documents/Codes/drone"
RS = os.path.join(ROOT, "revision_runs/results_revision/scripts")
sys.path.insert(0, RS); sys.path.insert(0, ROOT); warnings.filterwarnings("ignore")
import numpy as np, gmsh
from cfd_geom import sections, KEYS
from cfd_mesh import af_resample
from cfd_run import vlm_ref

name, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
des = json.load(open(os.environ["DESIGNS_JSON"]))[name]
v = np.array([float(des[k]) for k in KEYS])
ref = vlm_ref(v)
ap, w, S = sections(v)

gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0); gmsh.model.add("wing"); O = gmsh.model.occ
wires = []
for i, xs in enumerate(w.xsecs):
    if i == 0:
        xg, yg, zg = w._compute_frame_of_WingXSec(0)
        pts = af_resample(S[0], w, xg, zg, np.array(xs.xyz_le, float), float(xs.chord), n=120) - np.array([0, 0.03, 0])
        pt = [O.addPoint(*p) for p in pts]; sp = O.addSpline(pt); ln = O.addLine(pt[-1], pt[0]); wires.append(O.addWire([sp, ln]))
    xg, yg, zg = w._compute_frame_of_WingXSec(i)
    pts = af_resample(S[i], w, xg, zg, np.array(xs.xyz_le, float), float(xs.chord), n=120)
    pt = [O.addPoint(*p) for p in pts]; sp = O.addSpline(pt); ln = O.addLine(pt[-1], pt[0]); wires.append(O.addWire([sp, ln]))
O.addThruSections(wires, makeSolid=True, makeRuled=True); O.synchronize()
gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 40); gmsh.option.setNumber("Mesh.MeshSizeMax", 0.004)
gmsh.option.setNumber("Mesh.MeshSizeMin", 0.0002); gmsh.option.setNumber("Mesh.Algorithm", 6)
gmsh.model.mesh.generate(2)
gmsh.option.setNumber("Mesh.Binary", 0); gmsh.write(os.path.join(out, "wing.stl"))
bb = gmsh.model.getBoundingBox(-1, -1); gmsh.finalize()

r = {"name": name, "alpha0": float(ref["AoA_cruise"]), "V": float(ref["V_cruise_actual"]),
     "sref_half": float(ap.s_ref) / 2, "cref": float(ap.c_ref), "xref": float(ref["x_cg"]),
     "VLM_CL": float(ref["CL"]), "VLM_CD": float(ref["CD_vlm"]), "VLM_SM": float(ref["SM"]),
     "VLM_LD": float(ref.get("LD", float("nan"))) if isinstance(ref.get("LD", None), (int, float, np.floating)) else None,
     "bbox": [float(x) for x in bb], "design": {k: float(des[k]) for k in KEYS}}
json.dump(r, open(os.path.join(out, "ref.json"), "w"), indent=1)
print(json.dumps({k: r[k] for k in ("alpha0", "V", "sref_half", "cref", "xref", "VLM_CL", "bbox")}))
