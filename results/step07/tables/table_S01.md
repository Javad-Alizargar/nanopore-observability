# Table S1. Physical and numerical verification

## A · Wall charge units and Gauss recovery

The dimensionless wall input is q = σR/(εVₜ). Liquid-outward normal, prescribed wall flux, and zero solid-side displacement in the model.

| Radius (nm) | Prescribed charge (µC/m²) | Wall q (dimensionless) | Relative Gauss error |
| --- | --- | --- | --- |
| 3.0 | -35.7154 | -0.00600 | 6.98e-12 |
| 3.0 | 35.7154 | 0.00600 | 6.98e-12 |
| 5.0 | -35.7154 | -0.01000 | 3.71e-12 |
| 5.0 | 35.7154 | 0.01000 | 3.71e-12 |
| 8.0 | -35.7154 | -0.01600 | 6.62e-13 |
| 8.0 | 35.7154 | 0.01600 | 6.62e-13 |

[wall_units.json](../../step02/wall_units.json)

## B · Endpoint mesh triage

The wall fractions are ±0.60. The ratio divides the absolute endpoint contrast by its own largest checked recent refinement or tolerance change. The gate requires a ratio of at least 10 plus retained sign. The signed fixed-even value at 1,000 mM remains below the resolution criterion. The 1,000 mM +50 mV odd endpoint used the recorded 2.5×10⁻¹¹ fallback.

| Salt and bias | Wall pair | Grid | Endpoint (fA) | Max. change (fA) | Ratio | Sign retained | 10× gate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 100 mM, +50 mV | odd | 81 × 241 | 57.726 | 0.0655161 | 881 | Yes | Pass |
| 100 mM, +50 mV | fixed_even | 81 × 241 | 0.0060158 | 5.65074e-05 | 106 | Yes | Pass |
| 1000 mM, +50 mV | odd | 121 × 361 | 65.2253 | 0.204971 | 318 | Yes | Pass |
| 1000 mM, +50 mV | fixed_even | 121 × 361 | -0.00011221 | 1.95537e-05 | 5.74 | Yes | Numerically unresolved |
| 1000 mM, +25 mV | odd | 81 × 241 | 16.3012 | 0.0510605 | 319 | Yes | Pass |

[contrast_refinement.json](../../step02/contrast_refinement.json)

## C · Terminal circuit interpolation checks

Absolute error is the magnitude of the interpolated minus direct terminal pair contrast at the same salt and command. Both use the same Hall access geometry and conductivity. Evaluations count the PNP solves for both terminal roots in a row.

| Salt (mM) | Command (mV) | Direct pair (fA) | Abs. interpolation error (fA) | PNP evaluations |
| --- | --- | --- | --- | --- |
| 10.0 | 17.0 | 2.15232 | 9.736e-05 | 10 |
| 10.0 | 37.0 | 10.1251 | 0.0001542 | 10 |
| 10.0 | 50.0 | 18.35713 | 0.0001334 | 10 |
| 100.0 | 17.0 | 3.328891 | 2.109e-05 | 9 |
| 100.0 | 37.0 | 15.75382 | 3.446e-05 | 10 |
| 100.0 | 50.0 | 28.73981 | 3.079e-05 | 10 |
| 1000.0 | 17.0 | 3.740547 | 2.677e-06 | 10 |
| 1000.0 | 37.0 | 17.71713 | 4.441e-06 | 10 |
| 1000.0 | 50.0 | 32.35047 | 3.919e-06 | 10 |

[terminal_forward.json](../../step02/terminal_forward.json)

## D · Fresh truth and reduced model counts

Fresh CPC pore-voltage knots are distinct from terminal-root checks, and reflected values are excluded.

| Output | Cases | PNP evaluations | Summarized mesh |
| --- | --- | --- | --- |
| Fresh CPC knots | 168 | 168 | 61 × 181 |
| Fresh CPC direct terminal checks | 42 | 65 | 61 × 181 |
| Independent axial targets | 2646 | 7638 | 61, 121, 241 axial cells |
| Added CPC uniform direct roots | 12 | 16 | 61 × 181 |

[forward_truth.json](../../step05/forward_truth.json), [reduced_transport.json](../../step06/reduced_transport.json), [odd_numerical_check.json](../../step06/odd_numerical_check.json)

## E · Targeted error checks

The quantities test different numerical operations and apply to the checked points.

| Quantity | Maximum | Units |
| --- | --- | --- |
| Fine CPC direct current difference | 0.000616041 | fA |
| Fine CPC direct mirror difference | 0.00120879 | fA |
| Fresh uniform direct odd check | 2.8349e-06 | fA |
| Reduced axial odd refinement | 3.6738e-06 | fA |
| Reduced signed species reflection | 1.5134e-09 | fA |
| Reduced terminal voltage balance | 2.86576e-15 | V |

[forward_truth.json](../../step05/forward_truth.json), [reduced_transport.json](../../step06/reduced_transport.json), [odd_numerical_check.json](../../step06/odd_numerical_check.json)

## F · Salt dependence of model signatures

Absolute 50 mV command and a nominal 5 nm pore. Both signals are divided by their own signed 100 mM response, so the ratios indicate change relative to that response.

| Salt (mM) | Wall normalized response | Modeled rectifier |
| --- | --- | --- |
| 10 | 0.63874 | 0.49880 |
| 100 | 1.00000 | 1.00000 |
| 1000 | 1.12563 | 1.49633 |

[mechanisms.json](../../step04/mechanisms.json)
