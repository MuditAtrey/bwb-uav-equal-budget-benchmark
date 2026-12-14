# What Does the Surrogate Contribute? A Matched-Control Decomposition of Surrogate-Assisted Search

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22893592.svg)](https://doi.org/10.5281/zenodo.22893592)
![Python](https://img.shields.io/badge/python-3.14-blue)
![Code licence: MIT](https://img.shields.io/badge/code-MIT-green)
![Data licence: CC BY 4.0](https://img.shields.io/badge/data%20%26%20text-CC%20BY%204.0-lightgrey)

Code, complete run histories and manuscript sources for the preprint

> **M. Atrey**, *What Does the Surrogate Contribute? A Matched-Control Decomposition of Surrogate-Assisted Search in Stability-Constrained UAV Design*, preprint, 2026. [doi:10.5281/zenodo.22893592](https://doi.org/10.5281/zenodo.22893592) · [PDF](docs/preprint.pdf) · [Online Resource 1](docs/supplement.pdf)

Surrogate-assisted optimization is usually credited with all the improvement it achieves over its initial sample, which mixes the surrogate's contribution with those of local search, batch structure and seeds. This study splits that gain with surrogate-free controls matched on evaluation budget, seed schedule, batch size and proposal structure. Ten strategies, with and without a surrogate, get the **same 287 evaluations from the same 9,800-design pool** of a 14-variable stability-constrained electric tailless blended-wing-body UAV, each over 10 to 20 seeds, and the evaluator and its stability constraint are audited against Euler and RANS CFD.

<p align="center"><img src="docs/images/fig_protocol.png" width="760" alt="Matched-control decomposition and external baseline"></p>

## Main results

| Strategy | Runs | Best feasible range after 287 evaluations (km) |
|---|---:|---:|
| Trust-region Bayesian optimization (TuRBO) | 20 | **396.8 ± 4.4** |
| CMA-ES, no surrogate (external baseline) | 20 | 394.1 ± 5.1 |
| Neural-ensemble active learning with washout repair (AL-R) | 20 | 391.5 ± 6.6 |
| TuRBO's trust region with random proposals, no surrogate (TR-random) | 20 | 388.5 ± 4.9 |
| Adaptive local search, no surrogate (adapt10) | 20 | 386.1 ± 6.3 |
| Neural-ensemble active learning as originally published (AL) | 11 | 385.0 ± 10.4 |
| Static local search, no surrogate (local10) | 10 | 365.2 ± 4.7 |
| Best design of the 9,800-design pool | | 352.9 |

- **Most of the gain needs no surrogate.** A surrogate-free adaptive local search recovers 76% of TuRBO's gain over the pool. Measured against its own trust region run without the model (TR-random), TuRBO's Gaussian process adds 8.2 km (19% of the gain, Holm-corrected *p* < 0.001).
- **A strong surrogate-free optimizer nearly matches TuRBO.** CMA-ES started from the best pool design reaches 94% of TuRBO's gain and is not significantly behind it (2.7 km, Welch *p* = 0.082); it leads at 50 and 100 evaluations. From weaker independent 1,000-design pools it trails TuRBO by 7.0 km.
- **The published active-learning loop is no better than its control.** It spends 17% of its budget on designs that a washout constraint excludes by construction; repaired, it beats adapt10 by 5.4 km (Holm-corrected *p* = 0.045).
- **The feasibility classifier is essential for one method and useless for the other.** Without it the active-learning loop found no feasible design in 20 runs; added to TuRBO it raised the feasible fraction but not the range.
- **The low-order stability constraint is biased, not the ranking.** SU2 Euler CFD on 3.5 mm meshes for 20 designs shows the vortex-lattice static margin is low by a nearly constant 0.020 on average (fit R² = 0.997; 12 held-out designs, RMS error 0.003), which moves the effective upper limit from 0.25 to 0.233. OpenFOAM RANS on five designs gives the same direction of bias. The ranking of the strategies is unchanged.
- **Bounds and pool size matter more than expected.** Relaxing the battery-mass bound by 0.2 kg adds 21.0 km in this evaluator, more than twice TuRBO's net surrogate gain; from only 288 pool designs every TuRBO and adapt10 run still beats the best of all 9,800.

<p align="center"><img src="docs/images/fig_equal_budget.png" width="820" alt="Equal-budget benchmark: convergence and distribution over seeds"></p>

<table>
<tr>
<td width="50%"><img src="docs/images/fig_pool_size.png" alt="Result against initial pool size"></td>
<td width="50%"><img src="docs/images/fig_sm_calibration.png" alt="Euler calibration of the static margin"></td>
</tr>
<tr>
<td><sub>Best range against the size of the initial pool.</sub></td>
<td><sub>Lattice static margin against Euler CFD (3.5 mm meshes), and the effect of the calibrated band on every strategy.</sub></td>
</tr>
</table>

<p align="center"><img src="docs/images/fig_champions.png" width="820" alt="Best design of every run"><br><sub>Best design of every run: battery mass and cruise speed sit at their bounds; the planform is not unique.</sub></p>

## Repository layout

```
code/
  flying_wing_optimizer/     evaluator: planform loft, vortex-lattice aerodynamics, mass and mission model
  experiments/               strategy runners (TuRBO, TR-random, CMA-ES, active learning, local searches, pools) and analysis
    launchers/               shell scripts that ran each batch of experiments
  experiments_first_revision/  earlier experiment and analysis scripts
  cfd_revision/              set-up, run and analysis scripts of the Euler recalibration, mesh study and RANS cases
data/
  original_campaign/database.csv   10,087 evaluations of the original campaign, full design vectors
  results_revision/          first-revision runs (replications, controls, clamp and bound studies, grid, CFD)
  results_v3/                benchmark and audit runs of the current manuscript, one CSV per run
  cfd_recal_h35/             Euler calibration of the static margin (20 fitted, 12 held-out designs) and re-ranking of every run
  cfd_euler_mesh_study/      Euler solutions of two designs at four surface cell sizes
manuscript/                  LaTeX sources of the paper and Online Resource 1, tables, figures; generators/ holds the scripts
docs/                        preprint, Online Resource 1, figure images and the detailed data README
```

The preprint, Online Resource 1, manuscript sources, scripts and run data in this repository match Zenodo version 4 (14 December 2026, doi:10.5281/zenodo.25186170). The Euler calibration and mesh study are in `data/cfd_recal_h35` and `data/cfd_euler_mesh_study`; the RANS cases (`data/cfd_rans`, about 230 MB) and the SU2 solution files (about 400 MB) are in the Zenodo record only.

`docs/DATA_README.md` describes every data folder. Folders without the suffix `_fix` or `_v2` hold first implementations or superseded layouts and are kept for transparency, as the manuscript explains.

## Reproducing the results

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Re-evaluate a design.** From `code/`, `flying_wing_optimizer.main.evaluate_design_vector(x, eval_id, tag)` evaluates a 14-variable design vector with the full pipeline.

**Energy basis.** The evaluator computes range with a usable energy density of 208.25 Wh/kg, a value set before the battery-pack derivation of the paper. Multiply its ranges by 203.3/208.25, and the stored database and run-history ranges (160 Wh/kg basis) by 203.3/160, to obtain the ranges reported in the paper. With that conversion, re-evaluating the best design of the original campaign reproduces the stored value within five parts per million.

**Regenerate every number, table and figure.** The generator scripts in `manuscript/generators/` read the run files; set the paths at the top of each script to this repository, then run, in order:

```
make_numbers.py  make_paper_figures.py  make_fig_planform.py  make_fig_architecture.py  make_fig_trim.py
make_numbers_v4.py  make_numbers_pool.py  make_figures_v5.py  make_numbers_long.py  make_figures_bench.py
make_numbers_rans.py  make_numbers_recal.py  make_smo_figures.py
```

copy the resulting `numbers*.tex` and figures into `manuscript/`, and compile `main.tex` and `ESM_1.tex` with BibTeX (the author used Tectonic). The tables in `manuscript/tables/` are the generated tables with layout edits for the journal template.

**Rerun an experiment.** The runners in `code/experiments/` take an output folder and a seed range. From `code/experiments/`:

```bash
DRONE_ROOT=$(cd .. && pwd) NPROC=2 TBUDGET=100000 python3 turbo_arm_v4.py OUTDIR 0 1
```

`DRONE_ROOT` points to `code/` (the runners read the pool from `code/flying_wing_optimizer/results/database.csv`, a link to `data/original_campaign/database.csv`). `TBUDGET` is a wall-clock limit in seconds; a run stopped by it resumes from its CSV when started again. The launchers in `code/experiments/launchers/` show the exact settings of every batch; TR-random and CMA-ES were started with the command in each script's docstring. A 287-evaluation run takes from about fifteen minutes (local search) to about an hour (TuRBO) on a laptop. A rerun of TuRBO seed 0 reproduces the first evaluations of `data/results_v3/turbo_fix/turbo_seed0.csv` exactly.

The SU2 Euler solution files (about 400 MB) are not in this repository; they are in the Zenodo record.

## Citation

```bibtex
@misc{atrey2026surrogate,
  author    = {Atrey, Mudit},
  title     = {What Does the Surrogate Contribute? {A} Matched-Control Decomposition of Surrogate-Assisted
               Search in Stability-Constrained {UAV} Design},
  year      = {2026},
  publisher = {Zenodo},
  note      = {Preprint},
  doi       = {10.5281/zenodo.22893592}
}
```

## Licence

Code: [MIT](LICENSE). Data, figures and manuscript text: [CC BY 4.0](LICENSE-DATA.md).
