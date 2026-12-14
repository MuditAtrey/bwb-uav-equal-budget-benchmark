# Euler mesh study (fix 7), 30 Nov 2026

SM = -(CMy(a0+2)-CMy(a0))/(CL(a0+2)-CL(a0)), same formula as cfd_calibration/cfd_points.csv.

| design | h (mm) | nodes | CL cruise | SM Euler | iters (a0 / a0+2) | final log10 rms rho | build |
|---|---|---|---|---|---|---|---|
| top_turbo | 10 | 83299 | 0.2668 | 0.2038 | 342 / 364 | -8.00 / -8.15 | native build (30 Nov) |
| top_turbo | 7 | 117946 | 0.2736 | 0.1937 | 799 / 799 | -7.05 / -6.75 | Rosetta build (Nov) |
| top_turbo | 5 | 198298 | 0.2669 | 0.1843 | 331 / 448 | -8.00 / -8.00 | native build (30 Nov) |
| top_turbo | 3.5 | 413109 | 0.2710 | 0.1797 | 245 / 339 | -8.05 / -8.05 | native build (30 Nov) |
| top_AL | 10 | 85500 | 0.2586 | 0.2394 | 354 / 1499 | -8.05 / -6.73 | native build (30 Nov) |
| top_AL | 7 | 120822 | 0.2676 | 0.2284 | 338 / 1499 | -8.16 / -6.71 | native build (30 Nov) |
| top_AL | 5 | 203467 | 0.2623 | 0.2234 | 323 / 277 | -8.04 / -8.09 | Rosetta build (Nov) |
| top_AL | 3.5 | 425291 | 0.2663 | 0.2158 | 266 / 392 | -8.07 / -8.06 | native build (30 Nov) |

- top_turbo: last three levels 7/5/3.5 mm, observed order 2.16, Richardson-extrapolated SM 0.1755 (finest 0.1797, 7 mm 0.1937)
- top_AL: the increments over 10/7/5/3.5 mm are -0.0110, -0.0050, -0.0076, so the sequence is not in the asymptotic range and no extrapolation is made (the formula gives a negative order).

## Reading
- CL at the cruise angle varies by about +-1.5% between levels with no trend.
- The Euler static margin falls steadily with refinement: from 7 to 3.5 mm by 0.014 (top_turbo) and 0.013 (top_AL).
- Lattice SM: top_turbo 0.1587, top_AL 0.1995. Euler minus lattice at 7 mm: 0.035 and 0.029; at 3.5 mm: 0.021 and 0.016; extrapolated (top_turbo only): 0.017.
- So roughly half of the 0.035 offset reported in the paper is mesh error at 7 mm. The paper's statement that a 5 mm mesh changes the margin by -1.5%, "far below the offset", is not supported once a third and fourth level are added.
- The native build reproduces the Rosetta build on the 7 mm top_AL case within 1.7% in CL and 0.0002 in CMy (mesh regenerated, 62 nodes different).
