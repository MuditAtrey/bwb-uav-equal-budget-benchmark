"""Trust-region random control for TuRBO (2026-12-06). Identical to turbo_arm_v4.py (same pool, evaluator, budget of 287,
batches of 6, washout repair fix(), trust-region side L starting at 0.4, doubled after 3 successes, halved after 5 failures,
restart when L < 0.01, centre on the best feasible design, same perturbation mask) except that no surrogate is used:
the trust region is isotropic (no GP length-scale weights) and the nb points of each batch are drawn uniformly at random
from the 2,000 masked Sobol candidates instead of by Thompson sampling. R(TR-random) is the matched surrogate-free control
for the single-incumbent adaptive trust region, so R(TuRBO) - R(TR-random) is TuRBO's net surrogate gain.
usage: NPROC=.. TBUDGET=.. python3 tr_random_arm.py OUTDIR SEED_LO SEED_HI"""
import os, sys, time, warnings; warnings.filterwarnings("ignore")
ROOT = os.environ.get("DRONE_ROOT", "/tmp/work"); sys.path.insert(0, ROOT)
import json
import numpy as np, pandas as pd, multiprocessing as mp
from sklearn.ensemble import RandomForestClassifier
from scipy.stats import qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
OUT = sys.argv[1]; SEEDS = range(int(sys.argv[2]), int(sys.argv[3]))
N_EXTRA, E_SCALE, BATCH = int(os.environ.get("N_EXTRA", "287")), 160.0 / 208.25, 6   # B15: N_EXTRA env for the longer-budget runs (default unchanged)
KEYS = ["sweep_inner", "sweep_outer", "y_blend", "c_root", "c_blend", "taper", "theta0", "theta1", "theta2",
        "tip_twist", "winglet_sweep_deg", "winglet_twist_deg", "battery_mass", "cruise_speed_ms"]
from flying_wing_optimizer.config import BOUNDS
from flying_wing_optimizer.main import evaluate_design_vector
nm = ["sweep_inner", "sweep_outer", "y_blend", "c_root", "c_blend", "taper_ratio", "theta0", "theta1", "theta2", "tip_twist",
      "winglet_sweep", "winglet_twist", "battery_mass", "cruise_speed_ms"]
LOW = np.array([getattr(BOUNDS, n)[0] for n in nm]); HIGH = np.array([getattr(BOUNDS, n)[1] for n in nm]); D = 14
_ov = os.environ.get("BOUNDS_OVERRIDE")
if _ov:
    for _k, (_lo, _hi) in json.loads(_ov).items():
        LOW[nm.index(_k)] = _lo; HIGH[nm.index(_k)] = _hi
TURBO_FEAS = os.environ.get("TURBO_FEAS", "0") == "1"
ARM = os.environ.get("ARM_TAG", "tr_random")

def fix(x):
    x = x.copy(); x[6:10] = np.sort(x[6:10])[::-1]; return x

def work(a):
    vec, k, seed = a
    try:
        r = evaluate_design_vector(list(vec), 970000 + k, f"trrand_{seed}")
        return dict(arm=ARM, seed=seed, k=k, is_valid=bool(r["is_valid"]), range_km=float(r["range_calm_km"]) * E_SCALE,
                    L_D=float(r["L_D"]), SM=float(r["SM"]), Cm=float(r["Cm_trim"]), **{n: float(vec[i]) for i, n in enumerate(KEYS)})
    except Exception:
        return dict(arm=ARM, seed=seed, k=k, is_valid=False, range_km=0.0, L_D=0.0, SM=0.0, Cm=0.0, **{n: float(vec[i]) for i, n in enumerate(KEYS)})

def propose(Xn, y, ok, center, L, rng, nb, clf=None):
    """Surrogate-free: isotropic trust region, masked Sobol candidates, nb drawn uniformly at random."""
    lo = np.clip(center - L / 2, 0, 1); hi = np.clip(center + L / 2, 0, 1)
    sob = qmc.Sobol(D, scramble=True, seed=int(rng.integers(1e9))).random(2000)
    pert = lo + (hi - lo) * sob
    prob = min(20.0 / D, 1.0); mask = rng.random((2000, D)) <= prob
    mask[np.where(mask.sum(1) == 0)[0], rng.integers(0, D, (mask.sum(1) == 0).sum())] = True
    cand = np.where(mask, pert, center)
    return cand[rng.choice(len(cand), nb, replace=False)]

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); t0 = time.time(); TB = float(os.environ.get("TBUDGET", "140"))
    db = pd.read_csv(ROOT + "/flying_wing_optimizer/results/database.csv"); db["is_valid"] = db["is_valid"].astype(bool)
    p1 = db[db.evaluation_type.str.startswith("Phase1")]
    _pn = int(os.environ.get("POOL_N", "0"))   # B12: random subsample of the Phase 1 pool (no-op when unset)
    if _pn: p1 = p1.sample(n=_pn, random_state=7000 + SEEDS[0])
    _pf = os.environ.get("POOL_FILE")   # B14: independent pool file, '{seed}' is replaced by the run seed (no-op when unset)
    if _pf: p1 = pd.read_csv(_pf.format(seed=SEEDS[0])); p1["is_valid"] = p1.is_valid.astype(bool)
    PX = (p1[KEYS].values - LOW) / (HIGH - LOW); Pok = p1.is_valid.values; Py = np.where(Pok, p1.range_calm_km.values, 0.0)
    with mp.Pool(int(os.environ.get("NPROC", "2"))) as pool:
        for seed in SEEDS:
            fn = f"{OUT}/trrand_seed{seed}.csv"; st = f"{OUT}/trrand_seed{seed}.state.npy"
            new = pd.read_csv(fn) if os.path.exists(fn) else pd.DataFrame()
            L, succ, fail = (np.load(st).tolist() if os.path.exists(st) else [0.4, 0, 0])
            rng = np.random.default_rng(40_000 + seed + len(new))
            while len(new) < N_EXTRA:
                if time.time() - t0 > TB:
                    np.save(st, np.array([L, succ, fail])); print("time budget reached; rerun to continue", flush=True); sys.exit(0)
                if len(new):
                    NX = (new[KEYS].values - LOW) / (HIGH - LOW); Nok = new.is_valid.values.astype(bool); Ny = np.where(Nok, new.range_km.values, 0.0)   # v4: same basis as the pool (database basis); v3 divided by E_SCALE, which put new designs on the 208.25 Wh/kg basis
                    Xn = np.vstack([PX, NX]); ok = np.r_[Pok, Nok]; y = np.r_[Py, Ny]
                else:
                    Xn, ok, y = PX, Pok, Py
                best_before = y[ok].max(); center = Xn[np.argmax(np.where(ok, y, -np.inf))]
                nb = min(BATCH, N_EXTRA - len(new))
                clf = RandomForestClassifier(n_estimators=100, random_state=42 + seed, n_jobs=1).fit(Xn, ok) if TURBO_FEAS else None
                C = propose(Xn, y, ok, center, L, rng, nb, clf)
                batch = [fix(LOW + c * (HIGH - LOW)) for c in C]
                rows = list(pool.imap(work, [(x, len(new) + i, seed) for i, x in enumerate(batch)]))
                new = pd.concat([new, pd.DataFrame(rows)], ignore_index=True); new.to_csv(fn, index=False)
                bv = new[new.is_valid].range_km.max() if new.is_valid.any() else -1
                if bv > best_before + 1e-3 * abs(best_before): succ, fail = succ + 1, 0
                else: succ, fail = 0, fail + 1
                if succ >= 3: L, succ = min(2 * L, 1.6), 0
                if fail >= 5: L, fail = L / 2, 0
                if L < 0.01: L, succ, fail = 0.4, 0, 0
                np.save(st, np.array([L, succ, fail]))
            print(f"seed {seed} done: best {new[new.is_valid].range_km.max():.1f} valid {new.is_valid.mean():.2f}", flush=True)
