# Implementation Report: Selection Hyper-Heuristics

## Implementation and experimental settings

Ten-dimensional Rastrigin on [-5.12, 5.12], population 30, five Dirichlet(1,1,1) configurations, ten repetitions per configuration and approach: 100 runs. Each run uses exactly 6,000 evaluations (30 initialization + 199 × 30 candidates).

Both approaches share synchronous updates, clipping, strict greedy acceptance, identical operators, and paired initial populations. Only selection granularity differs. Iteration-based selection draws once per generation; individual-based selection draws once per individual. Fitness values are cached, with one new evaluation per candidate.

DE/rand/1/bin uses F=0.5 and CR=0.9. CS uses Mantegna flights (exponent 1.5, step coefficient 0.01), scaled by target minus population best, with domain-width fallback at the best point. Original CS nest abandonment and random nest replacement are omitted. FA chooses one uniformly random fitter peer, uses beta0=1, gamma=1/10.24² and randomization 0.02 times domain width; without a fitter peer it only randomizes. Original FA's sequential multi-peer moves are replaced by one candidate. These CS/FA operators are individual-level adaptations, not complete standalone algorithms.

## Reproducibility

Executed master seed: `12869165528262798341`. Set MASTER_SEED to this integer and Run All. Default None creates a new seed and configurations. SeedSequence separates configuration, initialization, selection and operator streams; each pair has its own recorded run and initialization seeds. CSV histories use JSON arrays, sampled every 30 evaluations. Treat seed columns as integer/string when importing into software that rounds large integers.

Versions: Python 3.12.16, NumPy 2.5.3, Pandas 3.0.5, Matplotlib 3.11.1.

## Generated configurations

| configuration_id | p_DE | p_CS | p_FA |
| --- | --- | --- | --- |
| HH1 | 0.286892 | 0.468424 | 0.244684 |
| HH2 | 0.207892 | 0.650663 | 0.141445 |
| HH3 | 0.067763 | 0.823293 | 0.108944 |
| HH4 | 0.190394 | 0.602391 | 0.207215 |
| HH5 | 0.297810 | 0.026622 | 0.675567 |

## Numerical results

Ranked by mean over ten runs; standard deviations use ddof=1.

| configuration_id | approach | mean | std | median | best | worst | p_DE | p_CS | p_FA |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HH1 | Iteration-based | 7.090693 | 2.764725 | 7.060832 | 3.046563 | 10.989595 | 0.286892 | 0.468424 | 0.244684 |
| HH1 | Individual-based | 7.735748 | 3.762977 | 7.164294 | 3.049065 | 13.974003 | 0.286892 | 0.468424 | 0.244684 |
| HH2 | Iteration-based | 7.849732 | 2.672620 | 7.836139 | 2.768957 | 11.446371 | 0.207892 | 0.650663 | 0.141445 |
| HH4 | Iteration-based | 7.886807 | 3.810035 | 7.061117 | 4.058770 | 16.420607 | 0.190394 | 0.602391 | 0.207215 |
| HH5 | Iteration-based | 8.177374 | 3.814173 | 7.485497 | 2.002850 | 13.008858 | 0.297810 | 0.026622 | 0.675567 |
| HH4 | Individual-based | 8.401588 | 4.408105 | 6.110882 | 5.013681 | 18.990286 | 0.190394 | 0.602391 | 0.207215 |
| HH5 | Individual-based | 9.264781 | 4.814083 | 7.967236 | 2.994093 | 19.929259 | 0.297810 | 0.026622 | 0.675567 |
| HH2 | Individual-based | 9.533102 | 3.777918 | 8.145316 | 6.351198 | 17.453197 | 0.207892 | 0.650663 | 0.141445 |
| HH3 | Individual-based | 10.318749 | 3.102754 | 9.587779 | 7.504472 | 17.875612 | 0.067763 | 0.823293 | 0.108944 |
| HH3 | Iteration-based | 14.621187 | 3.342636 | 14.641833 | 7.612791 | 18.924282 | 0.067763 | 0.823293 | 0.108944 |

## Aggregate comparison

| approach | mean | std | median | best | worst |
| --- | --- | --- | --- | --- | --- |
| Individual-based | 9.050794 | 3.954765 | 8.104584 | 2.994093 | 19.929259 |
| Iteration-based | 9.125159 | 4.236036 | 8.212551 | 2.002850 | 18.924282 |

## Winning configurations

| configuration_id | approach | mean | std | median | best | worst | p_DE | p_CS | p_FA |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HH1 | Iteration-based | 7.090693 | 2.764725 | 7.060832 | 3.046563 | 10.989595 | 0.286892 | 0.468424 | 0.244684 |
| HH1 | Individual-based | 7.735748 | 3.762977 | 7.164294 | 3.049065 | 13.974003 | 0.286892 | 0.468424 | 0.244684 |

Best overall: **HH1 (Iteration-based)**, mean 7.090693, probabilities (DE, CS, FA) = (0.2868921234711222, 0.46842411011864, 0.2446837664102377).

Lowest aggregate mean: **Individual-based**, 9.050794, compared with 9.125159 for Iteration-based. The observed mean gap is 0.074365 objective units.

## Validation

- PASS: Five distinct probability distributions
- PASS: Nonnegative probabilities sum to one
- PASS: Exactly 100 runs, ten per configuration/approach
- PASS: Every candidate checked for bounds and finiteness
- PASS: Every run uses exactly 6000 evaluations
- PASS: Convergence histories are non-increasing
- PASS: Identical paired initial populations
- PASS: Independent pair seeds
- PASS: Finite complete results and histories
- PASS: Histories match budgets and final fitness
- PASS: Application counts and frequencies consistent
- PASS: Exactly four nonempty PNG outputs

## Findings and limitations

The rankings describe this completed experiment only. A best individual run does not determine the winning HH. Fixed operator settings, one benchmark, five sampled configurations and ten repetitions limit generalization. No tuning, baseline experiments or formal hypothesis tests were performed. Results do not establish universal superiority or guarantee reaching the global minimum. The four figures show pooled mean convergence, pooled final-fitness boxplots, configuration means with standard deviations, and sampled probabilities.

## Deliverables

Hyper_Heuristic_Comparison.ipynb; results/run_results.csv; results/summary_results.csv; results/hh_configurations.csv; and the four 300-DPI PNG files in results/figures. This report is regenerated from the actual notebook execution.

## References

- Storn, R., and Price, K. (1997). Differential Evolution – A Simple and Efficient Heuristic for Global Optimization over Continuous Spaces. Journal of Global Optimization 11, 341–359. https://doi.org/10.1023/A:1008202821328

- Yang, X.-S., and Deb, S. (2009). Cuckoo Search via Lévy Flights. NaBIC 2009, 210–214. https://doi.org/10.1109/NABIC.2009.5393690 ; author manuscript: https://arxiv.org/abs/1003.1594

- Yang, X.-S. (2009). Firefly Algorithms for Multimodal Optimization. SAGA 2009, LNCS 5792, 169–178. https://doi.org/10.1007/978-3-642-04944-6_14 ; author manuscript: https://arxiv.org/abs/1003.1466
