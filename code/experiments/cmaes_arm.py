"""Surrogate-free CMA-ES arm (2026-12-06). Same pool, evaluator, budget of 287, washout repair fix() and energy basis as
turbo_arm_v4.py and tr_random_arm.py. (mu/mu_w, lambda)-CMA-ES (Hansen 2016, The CMA evolution strategy: a tutorial) in the
normalized box [0, 1]^14 with lambda = 6 (one batch of 6 per generation, as every other arm), mu = 3, default recombination
weights and learning rates, mean initialized at the best feasible pool design and sigma0 = 0.1 (the adapt10 perturbation scale).
Candidates are clipped to the box and twist-sorted before evaluation; the repaired points are injected into the update with
the Mahalanobis length of their step capped (Hansen 2011, injecting solutions into CMA-ES). Failed analyses (infeasible designs)
are resampled, as pycma does for undefined f-values: the distribution is updated only once lambda feasible points have been
evaluated, and every evaluation, feasible or not, counts against the budget. Guard: sigma is halved after ten batches without a
complete generation. A first version that ranked infeasible designs last and recombined them collapsed in seed 3 (2% feasible)
and was replaced by this one before any result was used. Restart from the best design so far with sigma0 when sigma * sqrt(max diag C) < 1e-3. No surrogate.
usage: NPROC=.. python3 cmaes_arm.py OUTDIR SEED_LO SEED_HI"""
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
ARM = os.environ.get("ARM_TAG", "cmaes")

def fix(x):
    x = x.copy(); x[6:10] = np.sort(x[6:10])[::-1]; return x

def work(a):
    vec, k, seed = a
    try:
        r = evaluate_design_vector(list(vec), 980000 + k, f"cmaes_{seed}")
        return dict(arm=ARM, seed=seed, k=k, is_valid=bool(r["is_valid"]), range_km=float(r["range_calm_km"]) * E_SCALE,
                    L_D=float(r["L_D"]), SM=float(r["SM"]), Cm=float(r["Cm_trim"]), **{n: float(vec[i]) for i, n in enumerate(KEYS)})
    except Exception:
        return dict(arm=ARM, seed=seed, k=k, is_valid=False, range_km=0.0, L_D=0.0, SM=0.0, Cm=0.0, **{n: float(vec[i]) for i, n in enumerate(KEYS)})


class CMA:
    def __init__(s, m, sigma):
        n = len(m); s.n, s.m, s.sigma = n, m.astype(float).copy(), sigma
        s.lam = BATCH; s.mu = s.lam // 2
        w = np.log(s.mu + 0.5) - np.log(np.arange(1, s.mu + 1)); s.w = w / w.sum(); s.mueff = 1 / (s.w ** 2).sum()
        s.cc = (4 + s.mueff / n) / (n + 4 + 2 * s.mueff / n); s.cs = (s.mueff + 2) / (n + s.mueff + 5)
        s.c1 = 2 / ((n + 1.3) ** 2 + s.mueff); s.cmu = min(1 - s.c1, 2 * (s.mueff - 2 + 1 / s.mueff) / ((n + 2) ** 2 + s.mueff))
        s.damps = 1 + 2 * max(0, np.sqrt((s.mueff - 1) / (n + 1)) - 1) + s.cs; s.chiN = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        s.pc = np.zeros(n); s.ps = np.zeros(n); s.C = np.eye(n); s.B = np.eye(n); s.Dd = np.ones(n); s.invsqrtC = np.eye(n); s.gen = 0
    def ask(s, rng):
        z = rng.standard_normal((s.lam, s.n)); return s.m + s.sigma * (z * s.Dd) @ s.B.T
    def tell(s, X, order):
        """X: evaluated (repaired) points; order: indices best first."""
        n = s.n; Y = (X - s.m) / s.sigma
        cap = np.sqrt(n) + 2 * n / (n + 2)                       # cap the Mahalanobis length of injected steps
        nrm = np.linalg.norm(Y @ s.invsqrtC.T, axis=1); Y = Y * np.minimum(1.0, cap / np.maximum(nrm, 1e-12))[:, None]
        Ysel = Y[order[:s.mu]]; yw = s.w @ Ysel; old = s.m.copy(); s.m = s.m + s.sigma * yw; s.gen += 1
        s.ps = (1 - s.cs) * s.ps + np.sqrt(s.cs * (2 - s.cs) * s.mueff) * (s.invsqrtC @ yw)
        hs = np.linalg.norm(s.ps) / np.sqrt(1 - (1 - s.cs) ** (2 * s.gen)) / s.chiN < 1.4 + 2 / (n + 1)
        s.pc = (1 - s.cc) * s.pc + hs * np.sqrt(s.cc * (2 - s.cc) * s.mueff) * yw
        s.C = ((1 - s.c1 - s.cmu) * s.C + s.c1 * (np.outer(s.pc, s.pc) + (1 - hs) * s.cc * (2 - s.cc) * s.C)
               + s.cmu * (Ysel.T * s.w) @ Ysel)
        s.sigma *= np.exp((s.cs / s.damps) * (np.linalg.norm(s.ps) / s.chiN - 1)); s.sigma = min(s.sigma, 1.0)
        s.C = np.triu(s.C) + np.triu(s.C, 1).T; ev, s.B = np.linalg.eigh(s.C); s.Dd = np.sqrt(np.maximum(ev, 1e-20))
        s.invsqrtC = s.B @ np.diag(1 / s.Dd) @ s.B.T

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    SIG0 = float(os.environ.get("SIGMA0", "0.1"))
    db = pd.read_csv(ROOT + "/flying_wing_optimizer/results/database.csv"); db["is_valid"] = db["is_valid"].astype(bool)
    p1 = db[db.evaluation_type.str.startswith("Phase1")]
    _pf = os.environ.get("POOL_FILE")   # independent pool file, '{seed}' is replaced by the run seed (no-op when unset)
    if _pf: p1 = pd.read_csv(_pf.format(seed=SEEDS[0])); p1["is_valid"] = p1.is_valid.astype(bool)
    PX = (p1[KEYS].values - LOW) / (HIGH - LOW); Pok = p1.is_valid.values; Py = np.where(Pok, p1.range_calm_km.values, 0.0)
    x0 = PX[np.argmax(np.where(Pok, Py, -np.inf))]
    with mp.Pool(int(os.environ.get("NPROC", "2"))) as pool:
        for seed in SEEDS:
            fn = f"{OUT}/cmaes_seed{seed}.csv"
            if os.path.exists(fn) and len(pd.read_csv(fn)) >= N_EXTRA: print(f"seed {seed} exists", flush=True); continue
            rng = np.random.default_rng(50_000 + seed); es = CMA(x0, SIG0); new = pd.DataFrame(); restarts = guards = 0
            best_x, best_y = x0.copy(), Py[Pok].max()
            gX, gf, stall = [], [], 0          # feasible points collected for the current generation
            while len(new) < N_EXTRA:
                nb = min(BATCH, N_EXTRA - len(new))
                Xp = np.array([fix(LOW + np.clip(x, 0, 1) * (HIGH - LOW)) for x in es.ask(rng)[:nb]])   # clipped and twist-sorted in physical units, as every arm
                Xr = (Xp - LOW) / (HIGH - LOW)                                                             # repaired points, normalized
                rows = list(pool.imap(work, [(Xp[i], len(new) + i, seed) for i in range(nb)]))
                new = pd.concat([new, pd.DataFrame(rows)], ignore_index=True); new.to_csv(fn, index=False)
                for i, r in enumerate(rows):
                    if r["is_valid"]:
                        gX.append(Xr[i]); gf.append(r["range_km"])
                        if r["range_km"] > best_y: best_y, best_x = r["range_km"], Xr[i].copy()   # range_km is on the pool (database) basis
                if len(gX) >= es.lam:      # failed analyses are resampled (pycma convention): update only on lambda feasible points
                    X = np.array(gX[:es.lam]); f = np.array(gf[:es.lam]); es.tell(X, np.argsort(-f)); gX, gf, stall = [], [], 0
                    if es.sigma * np.sqrt(es.C.diagonal().max()) < 1e-3:
                        es = CMA(best_x, SIG0); restarts += 1
                else:
                    stall += 1
                    if stall >= 10: es.sigma *= 0.5; stall = 0; guards += 1   # guard: ten batches without a full generation
            v = new[new.is_valid]
            print(f"seed {seed} done: best {v.range_km.max():.1f} valid {new.is_valid.mean():.2f} gens {es.gen} restarts {restarts} guards {guards} sigma {es.sigma:.3f}", flush=True)
