# Figure captions

The main figures describe simulation or numerical evidence under the stated assay conditions. The figures identify the 43.50 s nuisance benchmark and the separate 153.50 s acquisition comparison.

## Figure 1 · Wall-charge patterns and their pore-current signatures

Connect equal-mean wall patterns to field and current contrasts and check the numerical resolution of those contrasts.

**A** · Step 1 active wall nodes on the 41 × 121 grid, averaged with equal weight along the constant-radius cylinder. At 5 nm, the signed input gives $\sigma=q\epsilon_{\mathrm{liq}}V_T/R$. The pilot even mode was centered on this grid.

**B** · The full 41 × 121 finite-volume field plots the normalized mobile (cation minus anion) concentration for pilot even− minus pilot even+. The dashed line marks the lower radial boundary of the shell used in the field norm. Audit data contain exact sampled pixels and extrema; the complete plotted grid is in the hashed source.

**C** · All five wall profiles at each salt use direct 41 × 121 steady PNP solves with identical baths and fixed applied pore bias. Electromigration is included. Instrument offsets and time-varying drift are absent. The symlog scale preserves current sign and zero. Circles mark the uniform profile.

**D** · For fixed left-to-right current orientation, the odd wall mirror pair gives $\Delta I_{\mathrm{mirror}}(V)=I_+(V)-I_-(V)$ and $\Delta I_{\mathrm{mirror}}(V)=2I_{+,\mathrm{even}}(V)$, where $I_{+,\mathrm{even}}(V)=[I_+(V)+I_+(-V)]/2$. The signs label the wall modulation. The pilot even-wall contrast reverses sign with bias. The vertical symmetric-log scale is linear within ±0.035 fA and logarithmic in magnitude beyond that transition. Colors follow panel C. Open squares mark ±50 mV cases with unstable sign or contrast below ten times the largest recorded numerical shift.

**E** · For positive Step 1 biases at 41 × 121, compare equal-mean wall pairs. The field difference in cation minus anion concentration uses annular-volume weights clipped to $r/R\ge0.8$ at active axial sites, relative to the plus-profile field norm. The current axis is $|I_+-I_-|$ in fA. Marker area increases with bias. Open squares mark +50 mV cases that failed the tenfold numerical screen in panel D.

**F** · Absolute signed mirror or fixed-even profile-pair contrasts at +50 mV pore bias and fraction magnitude 0.60. All plotted meshes request the same tolerance. Open markers indicate negative contrast. The 1,000 mM fixed-even endpoint failed the observed refinement screen.

[PNG](figures/figure_01.png) · [SVG](figures/figure_01.svg) · [Panel data](evidence/figure_01.json)

## Figure 2 · Terminal current, offset sensitivity and nuisance alignment

Trace how voltage division, terminal offsets and the retained nuisance rank change wall-current information.

**A** · Uniform wall at 100 mM and 5 nm radius, with zero offsets. Positive current is left to right. The gray diagonal is the imposed command. The circuit uses $V_{\mathrm{cmd}}=V_p+IR_a$ and $R_a=(2R\kappa)^{-1}$ for the two equal Hall resistances in series. The access drop has the sign of $I$.

**B** · Compute I(f=+0.60)−I(f=−0.60) in fA at the same +50 mV terminal command, fixed physical wall mean and 5 nm radius. Markers show simulated contrasts for selected dimensionless multipliers m of the ideal symmetric two-sided Hall resistance m/(2Rκ). The vertical line is the ideal 1× reference.

**C** · Nine mirror-pair comparisons use 18 terminal roots, two for the signed f=±0.60 pair at each salt and command. The commands are 17, 37 and 50 mV at 5 nm radius and nominal Hall load. The interpolation and holdouts share salt, wall mode, 41 × 121 mesh, solver tolerance and zero offsets. Relative error divides absolute contrast error by the direct magnitude.

**D** · At ±50 mV compare the magnitude of half the $f=\pm0.60$ terminal mirror contrast with the magnitude of the change in $[I(+50)+I(-50)]/2$ for the uniform wall. The illustrative +0.1 mV offset adds to each nominal command. Both use 5 nm radius and nominal two-sided access.

**E** · The plotted ratio divides the squared norm of the projected local odd-wall derivative by its unprojected squared norm under identity weighting. At relative SVD cutoff 10⁻⁸, nuisance rank is 2 for radius and access, 5 after adding salt-specific current intercepts, and 6 with the electrode offsets. The ±50 mV-only pair remains at rank 5 when electrode offsets are added. Its nearly zero response reflects alignment with the current intercepts.

**F** · Held-out simulations of the 43.50 s Step 3 design use matched truth at 100 mM, independent 5 fA noise and the tested |A|=21.43 µC/m² endpoint. For each rank setting take the minimum one-sided 95% detection lower bound over two signs and three offsets. Power requires this value ≥80% (dotted line) and size requires the worst null upper bound ≤5%. The 10⁻¹¹ rank threshold retains the weak electrode direction with an unconstrained coefficient.

[PNG](figures/figure_02.png) · [SVG](figures/figure_02.svg) · [Panel data](evidence/figure_02.json)

## Figure 3 · Clock-matched schedules and calibrated detection

Compare the finite library and held-out detection decisions under the common 153.50 s acquisition cap.

**A** · Every arm is charged 153.5 s from 100 mM prefill. The plotted distance is the worst whitened distance between either sign at |fraction|=0.30 and the uniform-wall zero-contrast bank across radius/access combinations, after the specified nuisance fits. The outlines mark category winners by modeled selection score. Held-out evaluation covers the nine separately identified baseline and winner rows. The schedule ID and cost ledger for every candidate is in candidate_schedules.json and exact distances are in selected_schedules.json.

**B** · Each schedule uses the same assumed 153.50 s acquisition budget and includes active acquisition and explicit idle. Other terminal time includes salt-block setup calibration, bias settling, inter-read overhead and shared setup. Paid references are separate observations, with six seconds for the rectification reference in these selected examples. The component schedules and charged seconds describe simulated planning, and reference availability requires separate evidence.

**C** · Held-out simulation results. Independent 5 fA terminal noise and nominal fitted rectification family. For each tested absolute physical wall coefficient, the point is the minimum of 12 one-sided 95% Clopper–Pearson detection lower bounds over both signs, three offsets, and two rectification scales. Positions are dodged horizontally by 0.30 µC/m² per protocol. The 80% power gate also requires a passing null gate and power passage at all larger tested coefficients to report a detection limit. All 5 matched null gates passed within the tested family. The smallest passing tested coefficients were 10.71 and 21.43 µC/m² for the selected and full rectification-control protocols, respectively. No tested coefficient passed for the other three protocols.

**D** · Values are the largest one-sided 95% Clopper–Pearson upper null-rejection bound over six held-out cells per arm and truth. An asterisk marks an exact bound above 0.05 before rounding. The zero-rank controls cannot reject. Null bound arrays are ordered first by offset (−0.075, 0, +0.075 mV), then by rectification scale (−5.5, +5.5 fA). Dagger marks the four interference variants that share the same terminal response and modeled reference loading as the fitted family at the selected paid design's 100 mM, −50/0/+50 mV support. The confidence level applies separately to each arm–truth entry.

**E** · A Gaussian simple-pair oracle diagnostic at 5% size translates the modeled minimum whitened distance at |fraction|=0.30 to Φ[Φ⁻¹(0.05)+distance]. It varies the SD of a hypothetical paid 100 mM reference with unit loading on the fitted interference and zero wall loading, keeping acquisition cost and 5 fA terminal SD fixed. It is neither compound held-out power nor a measured control specification. The two full-sweep curves nearly coincide.

**F** · At each covariance and truth scenario, a tested absolute coefficient qualifies only if every held-out null upper bound is at most 5%, and that and every larger tested coefficient have at least 80% lower power in every sign, offset and interference-scale cell. The finite simulation grid supplies no continuous threshold. S labels failed null-size gate, and P labels a passing null gate without an eligible power threshold.

[PNG](figures/figure_03.png) · [SVG](figures/figure_03.svg) · [Panel data](evidence/figure_03.json)

## Figure 4 · Signed confidence sets and reference uncertainty

Report signed amplitude sets, coverage, and the change in resolution when reference transfer is uncertain.

**A** · For each tested signed coefficient, the calibrated threshold is the maximum over 27 nuisance cells of the 3,948th smallest of 4,096 simulated profile drops per cell. The shared tolerance budget spans 3,780 prescribed calibration cells. Retain a coefficient if its drop is at or below its threshold. The dashed χ²(1) 95% cutoff is a comparator. Points are horizontally dodged within each tested level.

**B** · Points show the minimum cellwise exact one-sided 95% coverage lower bound over seven signed amplitudes, three electrode offsets and two interference scales, using fresh fine-grid finite-volume truth. The truth and fit share the continuum transport assumptions and solver implementation. The dashed 95% coverage target is a reference, and markers describe per-cell bounds rather than simultaneous validation coverage. Filled markers are calibrated and open markers use the χ²(1) reference cutoff. Rank zero attains coverage by retaining the whole grid. For a given arm and noise scenario, the fitted projection was built from the frozen fitting bank and held fixed across the nominal and off-grid truths. The off-grid geometry changes only the simulated observations, without rebuilding the nominal projection.

**C** · Calibrated sets at fresh off-grid transport truth. For each tested |A| (µC/m²), count the retained discrete labels and average over both physical signs, three offsets and two interference scales. The mean count measures cardinality. The vertical coordinate is the minimum correct-sign rate over those 12 cells, with all draws in each cell in the denominator. A set retaining zero or both signs gives no directional declaration. Rank zero retains all seven labels and gives no directional claim.

**D** · Separate synthetic gain and leakage challenges at fresh off-grid geometry. Dimensionless gain 0.75 multiplies rectification amplitude with zero wall leakage. Dimensionless leakage 0.25 transfers that fraction of the signed wall even-current contrast to the reference with gain one. The fit stays ideal. Exact one-sided 95% coverage lower bounds are pointwise before minimization across 42 cells (seven signed levels, three offsets and two scales).

**E** · Exploratory fresh off-grid simulation. Within each arm and truth cell, both rules use the same simulated raw observations. The hash-verified runner generates one raw draw and applies branch-specific projections, and the first branch is the ideal-only set. Filled markers union the four separately calibrated gain/leakage branches. Matched records verify 42 paired cells with 2,048 draws each per arm and truth. Both methods omit the absolute-fit override. Coverage evidence applies to this finite transfer menu.

**F** · Calibrated sets at the largest positive physical coefficient in the fresh off-grid geometry for the selected paid design. Each bar pools 12,288 draws from three offsets and two interference strengths, and only one-sign nonzero sets support a directional declaration. At independent 20 fA, five draws (0.04%) trigger an absolute misfit flag and return the full grid as a separate outcome. At 5 fA with ρ=0.3, two draws (0.02%) retain zero and nonzero labels.

[PNG](figures/figure_04.png) · [SVG](figures/figure_04.svg) · [Panel data](evidence/figure_04.json)

## Figure 5 · Independent transport and numerical validation

Check transport model agreement, numerical scale and frozen-calibration transfer to an independently implemented axial solver.

**A** · Nominal geometry at zero axial amplitude in both solvers. Convert fA to pA. The signed axis is linear within ±1 pA. These curves share the physical inputs and lumped access term. Agreement at the total-current scale does not test the smaller axial signature.

**B** · At nominal geometry subtract uniform-wall current in each solver and average the changes at ±50 mV. All seven physically signed amplitudes are retained, with A = σ₀f and negative σ₀. The fine 2D CPC mesh is 61 radial × 181 axial finite-volume nodes. The reduced 1D model uses 241 axial cells and cross-section averaging, representing wall charge σ by volume charge 2σ/R. Lines connect sampled amplitudes.

**C** · Each point is the absolute difference of total terminal current between models at equal signed amplitude, salt, nonzero command and geometry. Salt series are shifted by ±0.42 µC/m² for legibility. Dotted lines are assumed Step 6 plateau-mean noise levels, not numerical tolerances or hardware measurements.

**D** · At nominal and off-grid geometry and ±50 mV, odd wall responses from direct fine-2D terminal solutions are compared with the interpolated odd difference, using both endpoint signs. The independent axial series compares the two finest grids at 10, 25 and 50 mV across both geometries, both endpoint signs and all salts. These are observed differences.

**E** · Each square is the minimum cellwise exact one-sided 95% lower bound over 84 independent-model cases per arm and covariance scenario. Each truth case uses 2,048 draws and the archived Step 5 cutoffs. Asterisk denotes a value below the 95% gate. This is not a simultaneous confidence rectangle or laboratory coverage.

**F** · Fine and reduced solvers share the 2,048 standard Gaussian innovations in each of 1,680 cells. Each point is 100×(reduced-only minus fine-only coverage count)/2,048. Overlapping points are retained in the evidence. The projected center separation is measured at the identical shifted electrode state.

[PNG](figures/figure_05.png) · [SVG](figures/figure_05.svg) · [Panel data](evidence/figure_05.json)

## Figure 6 · Observational equivalence and measurement limits

Quantify when parity, raw signed current and an extra paid measurement leave attribution unresolved.

**A** · At zero electrode offset and the nominal positive physical wall coefficient (+21.43 µC/m²), the zero-contrast counterpart adds exactly the even part of the wall-minus-uniform response. The even residual is zero at every command by construction. Curves show the odd residual available only in the full signed vector. The constructed pair assigns identical reference means and covariance. Horizontal spacing follows numerical command voltage.

**B** · Each row pools both signed endpoint amplitudes and the two fresh 2D geometries at 5 fA independent noise and zero electrode offset. For each tested zero–endpoint pair, the parity-even and blind-reference channels share the same simulated joint law and coupled draws. Endpoint-only retention vanishes after admitting this alias. Attribution remains unresolved when both labels survive. Some draws retain zero alone or neither of these two labels, and other amplitudes may remain.

**C** · At each solver and independent terminal-noise level, separately maximize the size-5% known-pair oracle power over 20 cases at zero electrode offset (five schedules, two geometries, both endpoint signs). All five schedules share a 153.50 s charged acquisition budget. GLS removes one unconstrained linear odd conductance direction per salt. The even-only counterpart is exactly at 5% for these pairs.

**D** · The nominal added readout is the change in cation electrical current at +50 mV and 100 mM, with zero electrode offset. A counterfeit can place fraction η of its prescribed total even current into that channel. For all four cases the least-separating η* lies inside [0,1] and cancels the signed cation difference exactly.

**E** · Each point is the lowest size-5% known-pair oracle power across both orientations and geometries. The assumed 6 s cation reading replaces the paid reference slot on the 153.5 s schedule at zero electrode offset. The terminal SD is 5 fA IID. The least-favorable split is chosen separately for each pair.

**F** · Varying η recombines the stored zero-electrode-offset simulated means in a deterministic sensitivity scan. The grid has no probability weights. For each η and assumed independent readout standard deviation (SD), evaluate $\Phi\bigl(\Phi^{-1}(0.05)+\sqrt{d_G^2+[(G_c-\eta G_e)/s_c]^2}\bigr)$ and take the minimum across the four pairs. Here $d_G$ is the signed-terminal distance, $G_c$ and $G_e$ are the cation and total even-current shifts, and $s_c$ is the proxy SD. The narrow shaded interval contains their individual exact cation nulls.

[PNG](figures/figure_06.png) · [SVG](figures/figure_06.svg) · [Panel data](evidence/figure_06.json)

## Supplementary Figure S1 · Numerical verification of the signed forward model

Expose solver, Gauss law, symmetry, refinement and stopping-tolerance checks underlying the physical panels.

**A** · The interface normal points from liquid into solid. With zero normal displacement flux on the solid side, $q=\sigma R/(\epsilon_{\mathrm{liq}}V_T)$. Charge recovered by the finite-volume Gauss identity has the prescribed sign for all six cases.

**B** · For nonzero-bias, 41 × 121 direct Step 1 cases plot [max_axial I−min_axial I]/max_axial |I|. Positive current is left to right. With I in amperes the full acceptance rule is max_axial I−min_axial I ≤ max(10⁻⁹ max_axial |I|, 5×10⁻²¹ A). The dotted line shows the relative term.

**C** · On the 41 × 121 grid, pair each positive-bias solution with its spatially reflected wall and reversed voltage. The current residual is |I(V,σ)+I(−V,σ_reflected)| with the same left-to-right orientation in both terms. Logarithmic axes omit exact zero residuals.

**D** · Four new PNP solves use the stock overlap condition of 1,000 mM, +50 mV, 41 × 121, f=±0.60 for each fixed odd/even mode, and tolerance 1e−10. Plot |ΔI_split−ΔI_stock| for each contrast and the largest |I_split−I_stock| among its two profiles. This is an observed solver overlap check.

**E** · At +50 mV pore bias, refine the same analyte-free fixed wall family from 41 × 121 nodes to 81 × 121 radially, 41 × 241 axially, or 81 × 241 jointly. Doubling subdivisions halves the step in each refined direction. The plotted percent divides the absolute change in signed pair contrast by the magnitude of its 41 × 121 baseline.

**F** · The standard requested tolerance is 1e−10 and the tighter request is 2.5e−12 (dotted line). The plotted diagnostic is the infinity norm of the dimensionless preconditioned potential fixed-point correction. The open marker identifies the finest odd solve that accepted the 2.5e−11 fallback. Pair-current changes are in the panel data.

[PNG](figures/figure_S01.png) · [SVG](figures/figure_S01.svg) · [Panel data](evidence/figure_S01.json)

## Supplementary Figure S2 · Projection, covariance and control-transfer sensitivity

Document the earlier nuisance-rank, noise and paid-reference transfer sensitivity tests.

**A** · Step 3 acquisition budget is 43.5 s charged. For each independent noise setting, markers show the smaller-to-larger singular-value ratio of the whitened, column-normalized offset basis. The ±50 mV-only pair has just one available singular value and no plotted ratio. Horizontal lines mark the primary 10⁻⁸ and secondary 10⁻¹¹ relative cutoffs. The spectrum explains the rank change behind the held-out power comparison in Figure 2F. The source data record both residual dimensions.

**B** · Step 3 uses a 43.5 s one-salt benchmark. At the largest tested absolute coefficient, markers give the minimum exact one-sided 95% detection lower bound across both signs and three electrode offsets. All 12 conditions passed the null gate. The largest exact one-sided 95% null upper bound was 4.39%. Per-condition checks are in the S2B evidence and Step 3 benchmark summary. Connecting segments guide comparisons at the tested noise settings.

**C** · Matched nominal geometry, frozen Step 4 ideal-transfer fits and cutoffs. Each null cell used 4,096 held-out synthetic trials. At zero wall contrast the same trials are reused across leakage levels. The six offset–interference cells remain separate. Each plotted value is their largest exact one-sided 95% upper rejection bound. The 5% gate uses exact bounds. Markers are shifted ±0.0125 gain units for visibility.

**D** · Tiles show the minimum one-sided 95% lower detection bound in percent at the largest tested |A| = 21.43 µC/m², over both signs, three offsets, and two interference scales. Each sign–offset–interference combination used 2,048 simulated replicates per arm and gain–leakage setting. A detection decision also requires the size gate. The same-clock data use the frozen ideal Step 4 fit at independent 5 fA terminal noise and 2 fA reference noise. Gain and leakage are dimensionless synthetic transfer coefficients.

**E** · Numbers are the smallest tested |A| (µC/m²) passing both exact gates at fixed nominal geometry; all larger tested levels must also pass. S marks a maximum null upper bound above 5%; P marks no tested coefficient meeting the 80% power lower-bound gate after passing size. The same-clock data use the frozen ideal Step 4 fit at independent 5 fA terminal noise and 2 fA reference noise. Gain and leakage are dimensionless synthetic transfer coefficients.

**F** · At interference scale +5.5 fA, gain g and leakage k shift the expected control current by (g−1) times the interference scale plus k times the modeled signed wall response at 100 mM and ±50 mV. This is a transfer-model mean difference shared by the paired acquisition schedules under nominal truth. The band shows ±2 fA assumed single-control SD for scale; it is not a confidence band or a device measurement.

[PNG](figures/figure_S02.png) · [SVG](figures/figure_S02.svg) · [Panel data](evidence/figure_S02.json)

## Supplementary Figure S3 · Numerical precision, uncertainty, and runtime

Preserve independent-model implementation detail, residual behavior and computational reproducibility.

**A** · Seven timed repetitions after warmup on the recorded local software platform. Dots are medians and whiskers span observed minima and maxima. Profile and set operations cover 2,048 simulated observations. These timings exclude forward solves and instrument acquisitions.

**B** · Three nested axial-resolution calculations share the physical inputs and terminal operator. Compare consecutive absolute changes in the odd wall-mode current at each geometry, amplitude, salt and voltage. A smaller finer-grid change supports local stabilization without implying a certified bound.

**C** · Circles divide each largest absolute dimensionless Poisson residual by 3×10⁻⁹. Hollow squares divide each absolute terminal voltage-balance residual in volts by 3×10⁻¹⁵ V. Dots and whiskers show median and 5th–95th percentiles over 294 terminal targets per grid and salt, including exact zeros. The symmetric-log axis is linear below 10⁻⁵ of tolerance and places zeros at zero. These are solver diagnostics.

**D** · Subtract the zero-junction-shift current and the local linear response from each explicitly shifted terminal solution at ±0.075 mV. Then average the two bias polarities. Each point is one model, geometry, signed amplitude, salt, bias magnitude, and signed electrode offset. Horizontal displacements within a salt group separate solvers and bias magnitudes in categorical display coordinates. The local derivative comes from the same solver.

**E** · Average number of retained signed grid levels in the locked calibrated confidence sets for each independent-model schedule/noise cell, averaging both geometries. The absolute-fit fallback retains all seven levels; the 100 mM ±50 mV pair is the rank-zero control and retains all seven levels, leaving charge unresolved. The plotted quantity is the count of discrete values.

**F** · For every independent-model calibrated cell, compare its absolute-fit flag rate with the increase in coverage from returning the full grid. Coverage increases by at most the flag rate (dotted identity). Marker size scales with the square root of the number of cells sharing the same two counts.

[PNG](figures/figure_S03.png) · [SVG](figures/figure_S03.svg) · [Panel data](evidence/figure_S03.json)
