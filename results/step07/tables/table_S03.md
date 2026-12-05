# Table S3. Identifiability, computation and external qualification

## A · Species proxy contrast at the selected slot

Known Gaussian power at 5% size is $\Phi(\Phi^{-1}(0.05)+\sqrt{d_G^2+(g_c/s_c)^2})$, where $g_c$ is the cation gap and $s_c=5$ fA is the proxy SD. The distance $d_G$ uses all signed terminal readings at 5 fA SD and zero electrode offset. The pair shares a geometry, and the zero-contrast member copies the wall member's even-current shift with fraction $\eta$ assigned to cations. Each row minimizes power over both geometries and endpoint signs. The proxy replaces the six-second reference at 100 mM and +50 mV.

| Partition | Geometry | Signed coefficient (µC/m²) | Gap magnitude (fA) | Distance from signed readings (dimensionless) | Min. combined oracle power |
| --- | --- | --- | --- | --- | --- |
| $\eta=0$ | Off-grid | -21.43 | 6.59424 | 0.009238507 | 37.22% |
| $\eta=0.5$ | Off-grid | 21.43 | 0.116664 | 0.009238507 | 5.26% |
| $\eta=1$ | Off-grid | 21.43 | 6.83259 | 0.009238507 | 39.04% |
| Least-separating split | Off-grid | -21.43 | 0 | 0.009238507 | 5.10% |

[validation_summary.json](../../step06/validation_summary.json)

## B · Matched noise transport replay

Both solvers use the same 2,048 Gaussian innovations and fixed cutoffs within each paired cell under ideal reference transfer.

| Quantity | Value |
| --- | --- |
| Paired cells | 1,680 |
| Shared draws | 3,440,640 |
| Modeled evaluations | 6,881,280 |
| Maximum change in observed coverage | 0.195 percentage points |
| Maximum nonmatching coverage decisions per cell | 4 |
| Maximum whitened mean difference | 0.02687 |

[paired_transport_summary.json](../../step06/paired_transport_summary.json)

## C · Inference calculation time per batch

Median of seven warm local timings. Arrays are loaded before timing.

| Schedule | Setup (ms) | Profile losses (ms) | Sets and flags (ms) | Batch |
| --- | --- | --- | --- | --- |
| 100 mM pair, rank 0 | 0.889 | 2.349 | 0.158 | 2048 |
| Three-salt full sweep | 0.546 | 3.771 | 0.160 | 2048 |
| 100 mM full + reference | 0.944 | 3.858 | 0.159 | 2048 |
| Selected terminal | 0.874 | 4.094 | 0.160 | 2048 |
| Selected + reference | 1.295 | 3.798 | 0.164 | 2048 |

[validation_summary.json](../../step06/validation_summary.json)

## D · Numerical workflow size

Counts distinguish decision evaluations and common-draw comparisons.

| Run | Calibration draws | Evaluation count or shared draws | Counting note |
| --- | --- | --- | --- |
| Step 3 primary | 4976640 | 8847360 | Independent role streams |
| Step 4 held-out tests | 3981312 | 24772608 | Null and alternative evaluations |
| Step 4 equal-law pairs | Frozen | 294912 | Shared draws for both generators |
| Step 5 held-out sets | 15482880 | 8601600 | Set scores, transfer errors reuse off-grid innovations |
| Step 5 equal-law pairs | Frozen | 327680 | Shared draws for both generators |
| Step 6 | Frozen | 3440640 | Independent reduced-model stream |
| Step 6 paired replay | Frozen | 6881280 | Two modeled means per shared draw, 3,440,640 draws |

[benchmark_summary.json](../../step03/benchmark_summary.json), [design_summary.json](../../step04/design_summary.json), [inference_summary.json](../../step05/inference_summary.json), [validation_summary.json](../../step06/validation_summary.json), [paired_transport_summary.json](../../step06/paired_transport_summary.json)

## E · Public source eligibility

The full criterion also requires geometry, timed signed plateau repeats and a known wall-charge pattern. The source log records each condition.

| Public candidate | Qualified | Reference information |
| --- | --- | --- |
| AutoNanopore example ABF | No | No separate competitor or species-current reference calibration in those files. |
| Ionique signed current/command fixture | No | Recorded Vc is the command channel with units mV, not an independent electrode, rectification or species-current reference. |
| SiN Nanopore Translocation Signal (B-Net) | No | No separately calibrated interference or species-current reference reported. |
| Exploratory feature analysis of baseline ionic currents in MoS2 nanopores | No | Voltage-matched within-pore control does not supply an independent gain/leakage or species-current measurement. |
| In situ generation of subnanometer MoS2 pores source data | No | Chemical selectivity across different salts is an additional observation in that experiment. No calibrated target competitor or species-current transfer for the target cylinder is provided. |
| Quartz nanopipette polymer-electrolyte I–V and ABFs | No | The independent apparatus and PEG controls do not calibrate gain/leakage of a rectification- or species-specific reference in the target assay. |
| Precipitate-assisted nanopore currents metadata | No | No separate reference calibration series in the public inventory. |
| Rectifying artificial nanochannels with interconvertible permeability states | No | Dye fluorescence is a different channel and was used in transport controls; it is not calibrated for K+ partial current or the target concurrent reference transfer. |
| Streaming-current SiN surface-potential measurements | No | A physically separate pressure control exists for the article. Its gain and leakage relative to the two target mechanisms, species selectivity, acquisition cost and noise are unvalidated. |
| Charged membrane access conductance COMSOL files | No | No physical reference acquisition. This source independently simulates access behavior for a different geometry. |
| Electrostatic gating of ionic conductance in layered nanopores | No | A separate gate electrode changes the electrical state; gate setting is not a calibrated independent partial-current or competitor readback. |

[laboratory_holdout.json](../../step06/laboratory_holdout.json)

## F · Interpretation boundaries

Each row states the conditioning needed for its result.

| Analysis | Evidence | Required condition |
| --- | --- | --- |
| Matched coverage | Finite bank and fresh simulated means | Known covariance and stated reference transfer |
| Transfer union | Four fixed gain/leakage hypotheses | Applicability of a declared transfer branch |
| Even-current alias | Identical full retained joint laws for the specified paired observations | Admit the matched counterfeit |
| Signed oracle | Known mean difference and covariance | 5% size at that paired null |
| Public-source eligibility | 0 eligible public candidates | Wall truth and reference calibration on the same device |

[transfer_union_summary.json](../../step05/transfer_union_summary.json), [validation_summary.json](../../step06/validation_summary.json), [laboratory_holdout.json](../../step06/laboratory_holdout.json)
