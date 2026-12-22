# Safe MAPPO for heterogeneous Volt/VAR control — complete code (V17)

Everything needed is in this one folder: all code at the top level, plus three subfolders:

- `data/`: the official IEEE 34/123 OpenDSS feeder models, the EPRI Ckt24 load shapes, and the measured PV days.
- `manuscript/`: the markdown source of the paper (not included in this public repository; only the optional paper-rebuild scripts need it).
- `runs/`: all raw results (JSON), trained checkpoints (.pt), saved voltage trajectories (.npy) and figures behind Tables 6–10 and Figs. 1–6.

The voltage trajectories of the IEEE 123-node baselines are not stored, to keep the archive small. `run_baselines.py ieee123 test runs/ieee123` regenerates them in about an hour; no table or figure uses them.

## Requirements
- Python 3.13, `torch` 2.14 (CPU), `numpy`, `scipy`, and `matplotlib`.
- `opendssdirect.py` 0.9.4.
- To rebuild the manuscript: `pandoc` and LibreOffice.

```
pip install torch numpy scipy matplotlib opendssdirect.py
```

## Files
| File | Purpose |
|---|---|
| `profiles.py` | Load shapes, PV model, train/validation/test split |
| `feeders.py` | Feeder and device specifications (Table 2) |
| `backends.py` | OpenDSS (unbalanced, per phase) and DistFlow back ends |
| `vvcenv.py` | Constrained Dec-POMDP environment, device projection, voltage screen |
| `mappo.py` | Safe MAPPO, ablations, single-agent PPO, PID dual update |
| `baselines.py` | No control, conventional VVC (native and matched information), CPIR |
| `sens_table.py` | Offline local sensitivity regression (decentralized screen) |
| `run_train.py` | Train one variant/seed and evaluate it on the test days |
| `run_baselines.py`, `run_matched.py` | Evaluate the baselines |
| `reeval.py` | Re-evaluate saved checkpoints |
| `analysis.py`, `post_analysis.py`, `extra.py` | Statistics and per-phase / screen / IEEE 123 analyses |
| `figs.py`, `fig_arch.py` | Figures |
| `crosscheck_nr.py`, `diagnose_ieee34.py` | Newton–Raphson cross-check (Table 3), IEEE 34 diagnosis (Table 5) |
| `network.py`, `devices.py`, `feeder_data.py`, `env.py`, `test_env.py` | V12 Milestone-1 code: DistFlow solver and synthetic 13-bus feeder (see `README_legacy_V12.md`) |
| `meta.py`, `fill.py`, `build_manuscript.py`, `postproc.py`, `make_ref.py` | Fill every number in the paper from `runs/results.json` and build the DOCX |
| `verify_repro.py` | Check a results archive (re-run the analysis, re-evaluate checkpoints) |
| `jobs_main.txt`, `jobs_extra.txt`, `jobs_v14.txt` | The exact command list behind every run in the paper |

## Reproduce
Run all commands from this folder:
```
python test_env.py                  # unit checks of the environment
python crosscheck_nr.py             # Table 3
python diagnose_ieee34.py           # Table 5
python sens_table.py ieee34         # local sensitivity table
# then every line of jobs_main.txt, jobs_extra.txt and jobs_v14.txt (each line is one run)
python reeval.py runs/main && python reeval.py runs/ieee123 ieee123
python post_analysis.py && python extra.py && python analysis.py && python figs.py && python fig_arch.py
python meta.py && python build_manuscript.py     # optional: rebuild the paper
```
A single run, for example `python run_train.py --variant full --seed 0 --iters 1000 --out runs/main`, takes about 13 minutes on one CPU core.

## V16 additions (OPF benchmark and model-error study, Section VI-I)
| File | Purpose |
|---|---|
| `opf.py` | Multi-period, receding-horizon MILP OPF (perfect / matched / model-error variants) |
| `run_opf.py` | Evaluate one OPF variant on a slice of the 40 test days (`jobs_v16_opf.txt`) |
| `data/ieee34_pert_cmds.txt`, `feeders.py` (`ieee34_pert`) | Perturbed model: every line length scaled by U(0.8, 1.2), seed 20261220 |
| `jobs_v16_train.sh` | Safe MAPPO retrained on the perturbed model (seeds 0-4) |
| `eval_pert.py` | Evaluate those policies on the true plant with the perturbed-model sensitivity table |
| `analysis_v16.py` | Table 11 numbers and statistics -> `runs/v16/results_v16.json` |
| `resume_v16.sh` | Re-run only missing OPF slices |
Order: `bash jobs_v16_train.sh`; `python sens_table.py ieee34_pert`; `python eval_pert.py`; every line of `jobs_v16_opf.txt`; `python analysis_v16.py`.

## V17 additions (stress tests, Section VI-J)
| File | Purpose |
|---|---|
| `data/ieee34_hetload_cmds.txt`, `feeders.py` (`ieee34_hetload`) | Uneven-load plant: each load scaled by U(0.5, 1.5), renormalized per phase group, seed 20261221 |
| `opf.py` modes `limited_obs`, `comm_iid`, `comm_outage` | OPF without load metering (substation + device measurements); 20% i.i.d. link loss; one 4-h outage per day (devices hold set points) |
| `run_opf.py` | `PLANT=ieee34_hetload` selects the plant |
| `run_het_baselines.py` | Conventional VVC (field and matched) and Safe MAPPO (10 seeds) on the uneven-load plant |
| `jobs_v17.txt`, `resume_v17.sh` | All V17 jobs; the script runs only missing ones |
| `analysis_v17.py`, `outage_window_v17.py` | Table 13 numbers, tests, and outage-window violation rates -> `runs/v17/results_v17.json` |
