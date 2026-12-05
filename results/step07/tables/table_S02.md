# Table S2. Conditional decisions and reference-transfer stress

## A · Step 3 rank perturbation at 43.50 s

Independent 5 fA. The primary and secondary relative rank cutoffs are 10⁻⁸ and 10⁻¹¹, respectively. The test rejects only when its score is strictly above the calibrated threshold. The null upper bound must be ≤5% and the power lower bound ≥80% at both signs, every offset and all larger tested levels. That is a two-sided nonzero rejection criterion. None means no tested level passed.

| Schedule | Primary residual dimension | Secondary residual dimension | Smallest passing tested &#124;A&#124; primary (µC/m²) | Smallest passing tested &#124;A&#124; secondary (µC/m²) |
| --- | --- | --- | --- | --- |
| single magnitude pair | 0 | 0 | None | None |
| single magnitude zero | 1 | 0 | 21.43 | None |
| two magnitudes zero | 2 | 1 | 21.43 | None |
| conventional full signed | 3 | 2 | 21.43 | None |
| full signed independent calibration | 4 | 4 | 21.43 | 21.43 |

[benchmark_summary.json](../../step03/benchmark_summary.json), [rank_sensitivity_summary.json](../../step03/rank_sensitivity_summary.json)

## B · Simulation threshold bookkeeping

Each calibration cell uses 4,096 draws. Steps 3–4 use finite per-condition null families. Step 5 and the transfer-set union allocate tolerance jointly across the stated arm, level and nuisance families.

| Analysis | Null or score cells | Order statistic | Evaluation scope |
| --- | --- | --- | --- |
| Step 3 | 27 | 3932 | Per tested arm and noise scenario |
| Step 4 | 27 | 3932 | Per selected arm and noise scenario |
| Step 5 | 3780 | 3948 | Joint finite tolerance budget |
| Transfer-set union | 1512 | 3946 | Joint finite tolerance across transfer branches |

[benchmark_summary.json](../../step03/benchmark_summary.json), [design_summary.json](../../step04/design_summary.json), [inference_summary.json](../../step05/inference_summary.json), [transfer_union_summary.json](../../step05/transfer_union_summary.json)

## C · Step 4 control gain errors

Selected paid schedule at independent 5 fA terminal and 2 fA reference SD. Gain is a dimensionless multiplier of the competing rectification signal in the reference mean. Original fit and cutoff are frozen. None means no tested level passed.

| Gain | Maximum null point rate | Maximum null upper bound | Pass tested amplitude at zero leakage (µC/m²) |
| --- | --- | --- | --- |
| 0.5 | 19.43% | 20.48% | None |
| 0.75 | 7.35% | 8.05% | None |
| 1.0 | 3.69% | 4.21% | 10.71 |
| 1.25 | 7.59% | 8.31% | None |
| 1.5 | 20.73% | 21.80% | None |

[control_transfer_summary.json](../../step04/control_transfer_summary.json)

## D · Step 4 wall leakage errors

Unit gain at the same assumed clocks and noise. Leakage is the fraction of the local parity-even wall signal added to the reference mean. None means no tested level passed.

| Leakage | Worst lower power bound at largest level | Passing amplitude (µC/m²) |
| --- | --- | --- |
| 0.0 | 99.85% | 10.71 |
| 0.1 | 99.77% | 21.43 |
| 0.25 | 99.30% | 21.43 |
| 0.5 | 84.71% | 21.43 |
| 1.0 | 2.43% | None |

[control_transfer_summary.json](../../step04/control_transfer_summary.json)

## E · Step 5 union versus fixed reference

Four declared gain and leakage combinations, with shared raw draws. Both methods omit the primary absolute-fit fallback.

| Fresh truth at 5 fA | Fixed min. coverage | Union min. coverage | Fixed mean labels | Union mean labels |
| --- | --- | --- | --- | --- |
| fine grid nominal | 96.34% | 97.80% | 2.16 | 3.24 |
| fine grid off geometry | 96.14% | 98.05% | 2.22 | 3.34 |
| offgrid gain error | 92.53% | 97.66% | 2.22 | 3.32 |
| offgrid wall leakage | 81.74% | 97.75% | 2.47 | 3.84 |
| offgrid combined transfer | 64.01% | 97.66% | 2.45 | 3.84 |

[transfer_union_summary.json](../../step05/transfer_union_summary.json)

## F · Fresh and cross-model coverage gates

Each group must have an exact one-sided 95% lower bound of at least 95% for true-label coverage in every analyzed cell. Truth and assay settings are those of Steps 5 and 6.

| Set rule | Fresh CPC passing groups | Axial passing groups | Groups per model |
| --- | --- | --- | --- |
| calibrated | 37 | 38 | 40 |
| chi_square | 16 | 16 | 40 |
| alias_admitting | 38 | 38 | 40 |

[inference_summary.json](../../step05/inference_summary.json), [validation_summary.json](../../step06/validation_summary.json)
