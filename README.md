# Nanopore wall-charge observability

Reproducibility data and code for **Detecting and attributing axial wall charge in solid-state nanopores** by Javad Alizargar. The study uses numerical simulations to test when terminal ionic current can detect a pattern of wall charge and distinguish it from a competing mechanism at the same simulated acquisition cost.

## Release contents

- [Frozen protocols](protocol/) define the transport conditions, candidate schedules, reference assumptions and simulation settings.
- `results/step01` through `results/step06` contain the forward calculations, four frozen simulation banks, schedule comparisons, inference and validation results. The laboratory eligibility record in Step 6 identifies third-party references rather than redistributing their recordings.
- [Figures, tables and numeric evidence](results/step07/README.md) provide the nine plates, figure captions, source values, and four tables.
- [`scripts/`](scripts/) and [`tests/`](tests/) reproduce the analyses, render the figures and verify the computations. The [manifest](results/step08/reproduction/release_manifest.json) records the frozen files and their SHA-256 checksums. [Citation metadata](CITATION.cff) identifies release `v1.0.0`.

## Verify or replay the release

The tested environment uses Python 3.10.6 with the pinned numerical packages. Run these commands from the repository root.

```text
python -m venv .venv
```

Activate the environment using `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on POSIX systems.

```text
python -m pip install -r results/step08/reproduction/requirements.txt
python scripts/reproduce_step08.py verify
python scripts/reproduce_step08.py rerender ../nanopore-rerender
python scripts/reproduce_step08.py replay ../nanopore-replay
```

Verification checks file hashes, runs the unit tests and checks the source hashes recorded in the figure and table evidence. `rerender` rebuilds all nine plates and four tables and checks their numeric evidence and table text. `replay` repeats the locked held-out and paired inference on the frozen transport arrays. The output folders must be new paths outside this checkout. All three commands run without credentials.

Run `python scripts/stage8_scientific_audit.py` in a working copy to recompute the calibration ranks, Gaussian comparisons and species-reference checks. To regenerate the independent axial forward bank in a working copy, use `python -B -X utf8 scripts/stage6_reduced_transport.py --workers 6` before running the Step 6 validation scripts.

## Axisymmetric forward solver

Recomputing the original axisymmetric solves requires the separate [CPC v0.007 solver](https://github.com/Javad-Alizargar/nanopore-da-pinn/tree/59e74a7459aa4c1f1900411361f3d0a32e235b67), commit `59e74a7459aa4c1f1900411361f3d0a32e235b67`, archived as [10.5281/zenodo.23393007](https://doi.org/10.5281/zenodo.23393007). That upstream solver has its own [license](https://github.com/Javad-Alizargar/nanopore-da-pinn/blob/59e74a7459aa4c1f1900411361f3d0a32e235b67/LICENSE).

```text
git clone --depth 1 --branch v0.007 https://github.com/Javad-Alizargar/nanopore-da-pinn.git ../cpc-reference
python -B -X utf8 scripts/forward_preflight.py --repo ../cpc-reference --jobs 6
python -B -X utf8 scripts/check_fixed_mode.py --repo ../cpc-reference
```

The forward drivers require the pinned checkout and verify its commit and configuration. The released arrays are sufficient for the locked replay and the figure and table rendering without the upstream clone.

## Licenses

The original analysis and reproduction code is available under the [MIT license](LICENSE).
The original simulation data, figure and table evidence, and generated figures
and tables are available under [CC BY 4.0](LICENSE-DATA.md). The CPC solver
linked above is distributed under its upstream license.
