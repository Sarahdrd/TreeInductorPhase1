# Reproducibility

## Numerical workflow and inputs

Run the commands in the root README from the repository root. `reproduce.py` resolves inputs relative to its own repository location and creates a new output directory. It reads saved results only. `verify.py` independently compares the computed quantities to archived exports at rtol 2e-12 and atol 2e-14. No expected final correlation or p-value is used as a calculation input.

The [input dictionary](experiments/reproduction/input_dictionary.csv) identifies input fields and scientific roles. The [artifact map](experiments/reproduction/manuscript_artifacts.csv) gives source, seed set, grouping, environment, command, output and limitations for every local manuscript table/figure. Numbering follows scientific content and labels; the authors' Overleaf manuscript may have different numbers.

Core sources are configuration/seed means and sample SDs for four DT/LR baselines; 1,530 seed-42 cross-model fold scores; full-precision paired solver/CART dataset means; paired regularization seed means; historical summaries; and empirical dummy summaries. Inputs are reused at their existing paths. Small historical derivatives under `experiments/reproduction/inputs` extract scientifically necessary evidence from local archives that are not redistributed wholesale.

### Interpretation of outputs

- `U.csv`, `F.csv`, `H.csv`: independently scored profiles, ranks and 6/6/5 labels. Min–max normalization is performed separately for each profile. Exact ties use descending mean F1, ascending variability and dataset identifier.
- `weight_rankings.csv`, `stability_counts.csv`: U and F weight counts each compare with their own nominal label on {.51,.60,.70,.80,.90}. Endpoints are excluded. Seed counts compare with U and include seed 42; alternative-seed correlation summaries exclude it.
- `cross_model_correlations.csv`: family-specific composite difficulty ranks versus U; SciPy two-sided asymptotic Spearman p-values, unadjusted. DT and LR each average their two configurations' means and within-seed SDs. `five_seed_cross_model.csv` compares five-seed summaries against F and is a different protocol.
- `chance_corrected.csv`: error `(1-F1)/(1-stratified_dummy_F1)` after dataset aggregation; unchanged variability component; no clipping.
- `solver_descriptive.csv`, `solver_permutations.csv`, `solver_leave_one_out.csv`: equal-dataset summaries; Non-Easy-minus-Easy statistic; all 12,376 six-versus-eleven assignments; tolerance 1e-12; exact proportions without Monte Carlo correction. MurTree certification applies to its constrained representation; Quant-BnB results are feasible but uncertified.
- `regularization_dataset.csv`, `regularization_strata.csv`: paired mean effects reconstructed from seed summaries, grouped by U. The older stored `stratum_regularization_effects.csv` uses F membership despite its generic canonical-column name. It is verified separately as F and must not be substituted for the U manuscript table.

The workflow reconstructs means and across-dataset dispersion from compact summaries. Fold-level medians/quantiles cannot generally be recovered from means alone; where not supplied, they remain archival. Complete experimental integrity verification additionally needs original records, predictions, source snapshots and fitted-artifact hashes.

## Environment evidence

Original unified evaluation: Python 3.12.14, NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1, scikit-learn 1.9.0, and wittgenstein 0.3.5 for RIPPER. The earlier pre-recovery environment snapshot lacks RIPPER; the RIPPER-ready snapshot is authoritative for these evaluations. Current numerical validation: Python 3.12.16 with the recorded scientific packages. These are different Python runtimes.

`experiments/requirements.txt` retains the full recorded direct dependency pins. `requirements-numerical.txt` contains only the direct imports for the numerical/plot workflow. Optional execution, notebook and split-with-data checks need the full requirements. The existing validation interpreter has no `pip` module, so `python -m pip check` could not run. No package installation, availability test or fresh-environment reconstruction is claimed. Do not substitute newer versions silently. On a fresh interpreter, provision pip using that interpreter's supported setup before the README installation command; package-source availability must be checked by the authors.

Historical H records Python 3.11.5, NumPy 1.23.5, pandas 2.3.3, SciPy 1.15.3 and sklearn 1.3.0, plus the recovered versions in `historical_metadata.json`. This is incomplete metadata, not a verified executable lock. No transitive versions were invented and the historical runtime was not recreated.

## Dataset identity and saved splits

See `experiments/configs/dataset_manifest.json` for all 20 datasets, required filenames, byte hashes, parsed fingerprints, targets, ID columns, dimensions and eligibility. `data/README.md` describes the acquisition gap. Loader `experiments/protocol/datasets.py` treats configured tokens as missing, removes rows with missing targets, drops only configured identifiers and LabelEncodes string target values. It preserves remaining CSV order and resets the index. Training-fold imputation/encoding are separate steps.

Saved archives are `experiments/splits/saved_cv_indices/revision2-five-seed-v1/<dataset>/seed_<seed>.npz`, with JSON companions. Each has `train_00`…`train_14` and `valid_00`…`valid_14`: zero-based integer indices for three repetitions of five folds. JSON binds dataset fingerprint, file hash, seed and ordered split IDs. Random-seed equality alone does not establish pairing.

```sh
python experiments/reproduction/verify_splits.py
# Only after exact curated data have been obtained and full dependencies installed:
python experiments/reproduction/verify_splits.py --with-data
```

The first checks structural coverage, split hashes and all 255 historical/unified ordered seed-42 pairs, without data. The second first checks original CSV bytes, parsed values/dtypes/order, dimensions, targets and class counts, then checks class coverage using the saved indices. Neither regenerates or replaces partitions. Benchmark splits are reused by cross-model, regularization and solver/CART comparisons; MAGIC subsampling has separate, non-bundled sampling/split archives.

## Experimental execution: conditional, expensive, not part of quick start

Original baseline entry point: `python -m experiments.protocol.runner --help`. The runner is dry-run by default, with `--experiment-id`, `--official`, dataset/model/seed/repeat/fold selections, `--resume`, `--execute`, and explicit full-run authorization. Estimator seeds remain 42; partition seeds are listed above. Model definitions, preprocessing and resolved parameters are retained under protocol/configs.

An actual archive-context inspection command is `python -m experiments.protocol.runner --dry-run --experiment-id numerical-review --datasets iris --models decision_tree_default --seeds 42 --repeats 1 --folds 1`. This is conditional documentation, not a successful clean-checkout execution claim: the original runner compares frozen source, environment and executable identities. Public environment metadata intentionally omits machine-specific executable paths, and the original frozen environment files are not in the publication candidate. Exact inputs and execution metadata must be restored, or a separately versioned new-run configuration must be implemented and validated. Do not alter archived identities to bypass guards. `prepare.py` is historical preparation code, not a safe quick-start substitute: it can generate splits and depends on original archives.

For depth-two solvers, `python -m experiments.protocol.block8_full --help` identifies the archived controller. Actual dry-run/validation requires the original solver configuration, runtimes/builds and datasets. See EXTERNAL_SOLVERS.md. No complete fresh-machine bootstrap is claimed. Numerical solver statistics require none of these dependencies.

## Figures and historical notebooks

`--figures` generates seed trajectories, cross-model ranks, heatmap and group summaries, canonical-U regularization dataset effects, MAGIC summaries and historical tree profiles. These are validation figures in the new output directory; approved assets in `experiments/analysis` are preserved. Numerical equivalence is checked through their source rank vectors, all 68 family means, group means/SDs, per-seed ranks and regularization dataset effects. PDF byte hashes need not match because rendering/metadata differ. The seed figure uses canonical colors and discrete seed positions.

The three research notebooks are historical provenance, not the supported current reproduction entry point. Their early cells train models, their paths include unavailable archives, and some embedded outputs describe earlier characterizations. Do not use Run All for numerical reproduction. They remain locally unchanged; source audit and public notebook roles are documented in `notebook_roles.csv`. Their publication is optional and requires separate output/path review. No redundant notebook was added.

Historical descriptor associations can be reconstructed from archived H/descriptor inputs. Historical DT-only/regularized panel rankings are supplied as archived numerical evidence; full reruns need the historical runtime and data. Historical default-tree dataset mean performance, structure and leaf metrics are reconstructed from 255 saved fold summaries. MAGIC components and size means are reconstructed from saved configuration/CV-seed summaries using the study's frozen normalization reference; full experimental re-execution still requires separate subsamples/splits and raw inputs. Validation plots of both are generated; approved artwork layout is not asserted identical. The methodology diagram is inline TikZ in the author-controlled manuscript, which is outside this candidate. Consult the artifact map rather than inferring full reproduction from a figure's presence.

## Publication status and limitations

The package was tested as a temporary local isolated publication candidate using only manifest-listed files and the existing Python interpreter. It was not independently cloned from remote GitHub, and no files were staged, committed or uploaded. Author review is still required for licensing, exact dataset acquisition/permissions, unresolved historical figure dependencies and fresh environment/solver installation. Follow the local GitHub-readiness report for the explicit inclusion and untracking recommendations; ignore rules do not remove already-tracked files.
