# Table 1. Main outcomes under the declared simulation conditions

## A · Physical contrast at +50 mV

Nominal radius, opposite axial wall fractions ±0.60, matched mean charge.

| Salt (mM) | Fine CPC mirror (fA) | Axial mirror (fA) | Difference relative to fine CPC |
| --- | --- | --- | --- |
| 10 | 18.362 | 18.368 | 0.03% |
| 100 | 28.764 | 28.783 | 0.07% |
| 1000 | 32.425 | 32.487 | 0.19% |

[forward_truth.json](../../step05/forward_truth.json), [reduced_transport.json](../../step06/reduced_transport.json)

## B · Schedule allocation at 153.50 s

Dimensionless whitened separation under the fitted competing rectification family at independent 5 fA.

| Schedule | Terminal readings | Salts | Reference readings | Minimum design distance |
| --- | --- | --- | --- | --- |
| Selected + reference | 123 | 1 | 1 | 2.6850 |
| Selected terminal | 75 | 2 | 0 | 0.7243 |
| 100 mM full + reference | 84 | 1 | 1 | 2.4777 |
| Three-salt full sweep | 21 | 3 | 0 | 0.3871 |

[candidate_schedules.json](../../step04/candidate_schedules.json), [selected_schedules.json](../../step04/selected_schedules.json)

## C · Smallest tested passing coefficient

Matched generator, independent terminal noise, 5% size gate and 80% power gate. None means no tested level passed.

| Schedule | 1 fA (µC/m²) | 5 fA (µC/m²) | 20 fA (µC/m²) |
| --- | --- | --- | --- |
| Selected + reference | 10.71 | 10.71 | 21.43 |
| Selected terminal | 10.71 | None | None |
| 100 mM full + reference | 10.71 | 21.43 | None |
| Three-salt full sweep | 21.43 | None | None |

[design_summary.json](../../step04/design_summary.json)

## D · Coverage and resolution at 5 fA

Off-grid geometry, ideal reference transfer where applicable. Coverage entries are minimum cellwise one-sided 95% lower bounds.

| Schedule | Fine CPC minimum | Axial minimum | Axial mean set size |
| --- | --- | --- | --- |
| Selected + reference | 95.79% | 95.74% | 2.24 |
| Selected terminal | 95.63% | 95.47% | 5.37 |
| 100 mM full + reference | 95.47% | 95.79% | 2.39 |
| Three-salt full sweep | 95.42% | 95.42% | 6.24 |
| 100 mM pair, rank 0 | 99.85% | 99.85% | 7.00 |

[inference_summary.json](../../step05/inference_summary.json), [validation_summary.json](../../step06/validation_summary.json)

## E · Paired alias under selected paid schedule

Each sign has 4,096 shared draws with 5 fA terminal SD at the off-grid geometry and zero electrode offset. The calibrated and chi-square rules give identical zero-exclusion counts. Excluding zero is a false positive under this specific zero-contrast alias. Endpoint attribution additionally requires retaining the paired wall label. An unresolved set retains zero with a nonzero value, retains both nonzero signs, or receives an absolute-fit flag.

| Signed coefficient (µC/m²) | Zero exclusion, calibrated and chi-square | Guarded zero and endpoint retained | Guarded unresolved |
| --- | --- | --- | --- |
| 21.43 | 4,096/4,096 (100.00%) | 4,088/4,096 (99.80%) | 4,088/4,096 (99.80%) |
| -21.43 | 4,096/4,096 (100.00%) | 4,084/4,096 (99.71%) | 4,084/4,096 (99.71%) |

[inference_summary.json](../../step05/inference_summary.json)

## F · Known-pair full-current limits

Most favorable simple Gaussian pairs per solver at 5% size and zero electrode offset across five schedules, two geometries and both endpoint signs. The maximizing geometries are both nominal. Each comparator keeps the uniform mean wall charge and copies the wall's even-current shift at zero axial contrast. The maximizing signs describe two different simple pairs. This paired-counterpart limit applies to a different null family from the matched generator in C.

| Solver | Best schedule | Signed coefficient (µC/m²) | Whitened distance at 5 fA | Known-pair power, 5% size, 5 fA SD | Max SD for 80% power (fA) |
| --- | --- | --- | --- | --- | --- |
| Fine axisymmetric CPC | Three-salt full sweep | -21.43 | 0.007539363 | 5.08% | 0.01516 |
| Independent axial PNP | ±50 mV pair | 21.43 | 0.01010752 | 5.11% | 0.02032 |

[validation_summary.json](../../step06/validation_summary.json)
