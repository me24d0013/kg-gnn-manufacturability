# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project status

Early-stage doctoral research codebase (DfAM Lab, Mechanical Engineering). Flat modules in `src/` (pytest puts `src` on the path via `pyproject.toml`), tests in `tests/`:
- `metrics.py`, `parts.py`: O1 geometry metrics g_oh, g_thin, g_cav (§3.3) and the hand-made test parts.
- `umi.py`: the O1 UMI pipeline on synthetic data (§3.5–3.9). It covers min-max normalisation, CRITIC and AHP weights (the editable matrix is `config/ahp_pairwise.csv`), weighted sum and weighted geometric aggregation, eq. 1.2 calibration nested in k-fold CV, and Sobol indices.
- `ontology.py`, `check_exercise3.py`: the O2 mini ontology (ch. 4) built with owlready2. It has 8 core classes, 3 materials, 5 features, 5 defects and 5 design rules with `source`/`confidence` annotations (the sources are illustrative placeholders). It adds 2 SWRL rules (critical overhang → Dross, thin wall → Warpage) and 10 parts with negative controls. Pellet runs the consistency check and the SWRL rules, the result is saved to `out/ontology/lpbf_mini.owl`, and the CQs are answered with rdflib SPARQL into `out/tables/exercise3_cq*.csv`.

- `part_graphs.py`: the O3 part graphs (§5.2.1). It builds 300 CadQuery parts in 50 design families × 6 variants, covering the ledge, thin_wall, hole, channel and fillet types. For each part it makes a face adjacency graph, computes the Exercise 1 metrics (kept in `data.metrics`, not in `x`) and a hidden outcome drawn from the parameters only. Running `python src/part_graphs.py --workers 14` takes about 5 min. It writes `out/data/part_graphs/` (the PyG `.pt` file, `meta.json` and STEP files) and `out/tables/part_graphs_params.csv`.
- `train_gnn.py`: O3 graph-level GNN regressors of the outcome score (§5.3–5.5). It trains GCN, GAT and R-GCN encoders (the R-GCN uses edge convexity as relation types) with 2–4 layers and mean or sum readout, in 5-fold design-family-wise CV. Layers and readout are picked on an inner family-wise validation split. It compares GNN without UMI, GNN with UMI and UMI alone, with the UMI calibrated nested inside the training folds. `--rank-weight` adds the eq. 5.7 pairwise loss. `python src/train_gnn.py --workers 5` takes about 18 min. It writes `out/tables/train_gnn_results.csv` and `out/fig/train_gnn_results.png`. `check_exercise5.py` (about 10 min) runs the leakage, depth and reproducibility checks and writes `out/tables/exercise5_checks.csv`.
- `explain_uq.py`: uncertainty and explanations for the best GNN of `train_gnn_results.csv` (§5.8, §5.10, §6.4), on the same outer folds.
  - Each outer training fold is split family-wise into training (20 families), early stopping and conformal calibration (10 families each).
  - A deep ensemble of 5 models gives split conformal 90 % intervals (eq. 5.8, score |y − ŷ|). Test parts in the same fold whose intervals overlap are marked as not reliably distinguishable.
  - GNNExplainer runs on 20 test parts. Its top-k faces are scored with Fid± (eq. 5.10, induced subgraphs) and with IoU against the known-bad faces from the hidden-truth terms.
  - The baselines are a rule checker (overhang flag, inward-ray thickness < t_min, enclosed-cavity faces) and random faces.
  - Run `python src/explain_uq.py --workers 5` (about 6 min). It writes `out/tables/explain_uq_{intervals,pairs,explanations,summary}.csv` and `out/fig/explain_uq_{intervals,explanations}.png`. The model fitting of one fold is `explain_uq.fit_fold`.
  - `check_exercise6.py` (about 1 min) covers the check items and the stretch:
    - conformal coverage against the target, with the sampling spread that split conformal has under exchangeability
    - the thin-wall case F011_V4: retrains its fold, reproduces the saved prediction and mask, compares faces, and plots `out/fig/explain_uq_thin_wall_case.png`
    - the text on Fid± and attention
    - the ontology redesign (IncreaseWallThickness to 1.2 × the largest t_min): regenerates the CAD and re-predicts.

    It writes `out/tables/exercise6_checks.csv`.

The project's specification lives in `docs/DfAM_KG_Study_Guide.pdf`: *Knowledge Graph-Based Manufacturability Assessment for Early-Stage Design Decision Support in Laser Powder Bed Fusion (LPBF)*. Treat it as the source of truth for terminology and method. Its research objectives map naturally onto code modules:

- **O1: Manufacturability index.** Geometry metrics (overhang area fraction, support volume ratio, thin-feature fraction, enclosed-cavity indicator, cross-section variation / heat accumulation, shape complexity) and process metrics are normalised, weighted with MCDM (AHP, entropy/CRITIC, or data-driven calibration), aggregated, calibrated with uncertainty, and checked with global sensitivity analysis.
- **O2: LPBF manufacturability ontology.** Description-logic ontology scoped by competency questions, reusing existing ontologies, with LLM-assisted extraction followed by formalisation and evaluation.
- **O3: Hybrid KG + GNN model.** Face-adjacency graphs from B-rep models are lifted into a heterogeneous knowledge graph, and relational/heterogeneous message passing learns on it. It uses rule-consistency regularisation, learning-to-rank, small-data strategies, uncertainty quantification, and post-hoc explanations turned into redesign suggestions.
- **O4: Validation and benchmarking.** Standard benchmark artefacts plus design variants, with accuracy metrics, baselines/ablations, and statistical tests.

**Critical pitfall (study guide §5.5 and §7): circularity / target leakage between the O1 index (UMI) and the GNN.** If labels are UMI values, the GNN only learns to reproduce a formula. If the UMI is a node attribute and labels are build outcomes, accuracy can come from the UMI alone. The guide's remedies are:

- Use build outcomes as the only evaluation target. Here these are the synthetic hidden-truth outcomes, never UMI values.
- Calibrate UMI weights inside the training folds (nested).
- Report models both with and without the UMI as input.
- Treat UMI labels for unbuilt designs as weak supervision only.
- Include a strong tabular baseline.

## Strict project rules

- Follow the notation of the study guide (3 Dec 2026): alternative a = (Omega, b, p, c), UMI eq. 1.1, overhang fraction eq. 3.2, GNN training eq. 1.3.
- Units: mm, degrees. Build direction b = +z unless stated. Critical overhang angle 45 deg.
- All data are synthetic with a known hidden truth; save the generator seed with every dataset.
- Never use the same builds to calibrate the UMI and to test the GNN (study guide §5.5): calibrate inside the training folds only.
- Every script runs from the command line; figures go to `out/fig/`, tables to `out/tables/`.
- Write a pytest test for every function that computes a number.

## Environment

- Windows, Python 3.13, local virtualenv at `.venv/` (no requirements file yet; run `.venv/Scripts/python.exe -m pip freeze` to see versions).
- Run Python as `.venv/Scripts/python.exe ...` (Git Bash) or `.\.venv\Scripts\python.exe ...` (PowerShell).
- Installed stack, matching the objectives:
  - CAD/geometry: `cadquery` (OCP/OpenCascade B-rep), `trimesh`, `ezdxf`, `vtk`/`trame`
  - KG/ontology: `rdflib`, `owlready2`, `networkx`
  - Learning: `torch`, `torch_geometric`, `scikit-learn`. torch 2.16 removed `torch.jit.script`, and torch_geometric 2.8.1 still calls it at import time. Always import PyG through `src/pyg_compat.py`, which installs a pass-through.
  - Index/sensitivity: `SALib`, `scipy`, `nlopt`, `casadi`, `numba`, `pandas`
  - Reasoner: owlready2's Pellet needs Java >= 25 (HermiT lacks SWRL built-ins; owlready2 0.51 bundles Jena jars built for Java 25, so Java 21 fails with UnsupportedClassVersionError). Install it with `winget install --id EclipseAdoptium.Temurin.25.JRE -e --accept-source-agreements --accept-package-agreements`. `ontology.find_java()` locates it, and the reasoner tests skip without it.
  - Tests: `pytest` (run all with `.venv/Scripts/python.exe -m pytest`; run one with `... -m pytest path/to/test_file.py::test_name`)
