# A Predictive-Difficulty-Based Stratification of Classification Datasets for Evaluating Decision Tree Induction Strategies

This repository accompanies a study of relative predictive difficulty in a fixed classification benchmark pool. A score combines min–max-normalized predictive error (weight 0.70) and within-cross-validation variability (0.30). Seventeen eligible datasets are ranked and divided into six Easy, six Intermediate and five Hard datasets. These are protocol-dependent strata, not intrinsic dataset properties.

## Quick start: numerical reconstruction without training

Use a separate Python environment. The recorded analysis runtime is Python 3.12.16; the original unified evaluations used Python 3.12.14. The package pins below were verified against the available runtime, but a fresh package installation has not been tested.

```sh
python -m venv .venv
# Activate .venv using your platform's activation command.
python -m pip install -r experiments/reproduction/requirements-numerical.txt
python experiments/reproduction/reproduce.py --output reproduction-output --figures
python experiments/reproduction/verify.py --output reproduction-output
python experiments/reproduction/verify_splits.py
```

The reconstruction derives ranks, scores, stability counts, correlations and exact permutation tests from stored full-precision inputs. It does not train classifiers, run solvers or generate predictions. Choose a new output directory for each run; existing directories are rejected. `verify.py` compares the calculations with independently stored authoritative exports. `verify_splits.py` checks all 85 saved split archives and compares the 255 historical/unified seed-42 ordered partitions.

## Characterizations

| Reference | Definition | Intended use |
|---|---|---|
| H | Historical seed-42 characterization | Historical evidence and explicitly identified retained analyses |
| U | Unified seed-42 characterization from four DT/LR configurations | **Canonical numerical reference and default dataset selection** |
| F | Five-seed aggregate: 7, 21, 42, 84, 123 | Complementary sensitivity analysis |

F averages configuration-level means and within-seed sample SDs before normalization and scoring. It is not an average of ranks, a label vote or a pooled 75-fold SD. H and U have identical ranks and strata but differ numerically. U and F exchange Parkinsons and Sonar at the Intermediate–Hard boundary.

## Repository guide

| Location | Purpose |
|---|---|
| `experiments/reproduction/` | Portable numerical entry points, environment metadata, input documentation and manuscript artifact map |
| `experiments/analysis/` | Verified full-precision summaries, reference outputs and approved figures; legacy directory names are retained for path compatibility |
| `experiments/protocol/` | Original dataset loaders, model adapters, execution and analysis source |
| `experiments/configs/` | Dataset identities, configurations and schemas |
| `experiments/splits/` | Saved benchmark train/validation index arrays and metadata |
| `data/README.md` | Exact dataset identities and acquisition limitations |

Start with [REPRODUCIBILITY.md](REPRODUCIBILITY.md). The [manuscript artifact map](experiments/reproduction/manuscript_artifacts.csv) distinguishes genuine numerical reconstruction from archived outputs and unresolved dependencies. The [publication file manifest](experiments/reproduction/publication_files.csv) identifies the intended public subset; other local research files are not required by the quick start.

## Three levels of reproducibility

1. **Numerical reconstruction:** U/F/H score calculations, weight/seed sensitivity, endpoints, chance correction, seed-42 cross-model statistics, five-seed cross-model sensitivity, regularization means and solver statistics can be reconstructed from the supplied compact inputs. Approved figure assets are preserved; validation plots are written separately.
2. **Experimental re-execution:** original runner/adapters and saved benchmark partitions are retained. Exact curated datasets, frozen execution identities and external runtimes are additional requirements. A clean checkout alone does not support all experimental runs. The 20,400 unified fits, MAGIC study and depth-two solver experiment are expensive and are not executed by the quick start.
3. **Historical provenance:** archived summaries and recovered environment metadata support historical numerical interpretation. A complete historical dependency lock was not recovered, and the historical runtime has not been independently recreated.

## Data, environments and solvers

The primary pool excludes Abalone, Arrhythmia and Bridges because their minimum class count is below five. Preserve the five-class Cleveland Heart Disease task and the six-class nominal Wine Quality Red task. Exact curated-file acquisition and redistribution permissions remain unresolved; raw data are not bundled. See [dataset instructions](data/README.md).

[Historical metadata](experiments/reproduction/environments/historical_metadata.json), [unified evaluation metadata](experiments/reproduction/environments/unified_evaluation.json) and [analysis validation metadata](experiments/reproduction/environments/analysis_validation.json) describe distinct environments. The full recorded Python package specification is [experiments/requirements.txt](experiments/requirements.txt). MurTree requires C++14/Zig 0.13.0; Quant-BnB requires Julia 1.10.10. Neither is needed for numerical reconstruction. See [solver setup](experiments/EXTERNAL_SOLVERS.md).

## Limitations, citation and licensing

The isolated local publication-candidate workflow was tested with the existing analysis runtime, not a newly installed environment or an independent remote clone. Some historical figures remain archival rather than reproducible from the compact package. Full dataset acquisition and fresh-machine solver setup require additional work; details are in the artifact map.

Cite the manuscript by its title above; no final DOI or publication status is asserted here. No project-wide license has been assigned by this preparation. The authors must settle the code license and permissions for retained third-party materials before release. External solver source and raw datasets are not redistributed. Files prepared locally are not claimed to be publicly uploaded.
