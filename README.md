# Straight-grate iron ore pellet induration models

This repository accompanies the review *Multiscale modeling and industrial applications of straight-grate iron ore pellet induration: A review*. Its three Python scripts provide numerical examples that researchers can run and adapt independently at the pellet, bed, and furnace scales.

| Scale | Script | Example shown |
| --- | --- | --- |
| Single pellet | [single_pellet_axisymmetric_ns_centered.py](./single_pellet_axisymmetric_ns_centered.py) | Moisture removal during drying, magnetite oxidation, and gas flow around the pellet |
| Pellet bed | [pilot_bed_fdm_literature.py](./pilot_bed_fdm_literature.py) | Transient gas–solid heat transfer in a bed of fired pellets |
| Straight-grate furnace | [straight_grate_pseudo_2d_fdm.py](./straight_grate_pseudo_2d_fdm.py) | Pseudo-two-dimensional simulation and comparison with plant outlet temperatures |

## Getting started

Use Python 3.10 or later. From the repository directory, install the dependencies for the examples below.

```bash
python -m pip install numpy scipy matplotlib
```

Run a script with `--help` to list its options.

## Single-pellet drying

The pellet model uses an axisymmetric finite-volume discretization for transient heat and moisture transport. In the optional rectangular gas domain, a Q2/Q1 finite-element solver provides the external velocity and pressure fields. The same script also includes a magnetite oxidation mode.

```bash
python single_pellet_axisymmetric_ns_centered.py --mode drying --drying-case B --output results/single_pellet_B
python single_pellet_axisymmetric_ns_centered.py --mode drying --drying-case B --external-domain --front-times-s 570 1590 3400 --output results/single_pellet_B_external
```

### Drying curves for Case B

![Six-panel comparison of single-pellet mass, temperature and drying rate for Case B](./figs/paper_Fig05_B.webp)

*The comparison with Tsukerman et al. (2007) covers pellet mass, surface, center and mid-radius temperatures, and drying rate as a function of time and remaining moisture. The present calculation (green dash-dotted line) follows the measured mass-loss and heating trends, with differences near the peak drying rate.*

### External gas flow

![Gas speed, near-pellet streamlines, and gauge pressure in the axisymmetric gas domain](./figs/external_velocity_field.webp)

*Gas speed and streamlines show upward flow past the pellet and a recirculating region on its downstream side. The third panel shows the gauge-pressure field.*

### Moisture distributions

![External vapor, pore vapor, and relative liquid-water content at 570, 1590 and 3400 seconds](./figs/coupled_species_fields.webp)

*The rows show external water-vapor mole fraction, water-vapor concentration in the pellet pores, and normalized liquid-water content, W/W₀. From 570 to 3400 s, the low-moisture outer layer thickens as liquid water remains concentrated in the pellet core.*

### Animation of single-pellet drying

The animation illustrates the transient distributions of water vapor in the external gas domain, water-vapor concentration in the pellet pores, and normalized liquid-water content (W/W₀). It shows the coupled transport of moisture within the pellet and its release into the surrounding gas, together with the progressive depletion of liquid water from the outer region toward the core.

![Animated moisture fields during single-pellet drying](./figs/drying_fields_1x3.gif)


The drying runs save CSV histories and NPZ field data. The external-domain option also produces the flow and species plots.

## Single-pellet magnetite oxidation

The magnetite oxidation mode of the single-pellet model illustrates the coupling between external oxygen transport, oxygen diffusion within the pellet pores, and the oxidation of magnetite (Fe₃O₄) to hematite (Fe₂O₃).

### Animation of magnetite oxidation

The three panels show the oxygen mole fraction in the external gas domain, the oxygen mole fraction within the pellet pores, and the local magnetite conversion X, respectively. The animation illustrates the temporal evolution of the oxygen fields and the spatial progression of oxidation within the pellet.

![Animated oxygen fields and magnetite conversion during single-pellet oxidation](./figs/oxidation_fields_1x3.gif)


## Pellet-bed heat transfer

This axisymmetric finite-difference model solves separate gas and solid energy equations. The example uses the 300 °C inlet stage for fired pellets from Fjällborg et al. (2026), with the Wakao–Funazkri gas–solid heat-transfer correlation and a temperature-dependent solid heat capacity.

```bash
python pilot_bed_fdm_literature.py --case fjallborg --fjallborg-htc wakao --fjallborg-cp fdm --end-time 1800 --no-field-plots --output results/pellet_bed_heat_transfer
```

![Measured and predicted solid temperatures at 90%, 50%, and 10% of the bed height during the 300 °C inlet stage](./figs/temperature_comparison.webp)

*The solid begins heating earlier at 90% of the bed height than at 50% and 10%. The calculation reproduces this ordering and predicts a later temperature rise at the two deeper positions. The predicted and measured temperatures approach similar values near the end of the plotted interval.*

The script saves temperature histories, comparison data and error metrics as CSV files, and field snapshots as an NPZ archive.

## Pseudo-two-dimensional straight-grate furnace

The moving-slice finite-difference model maps the time history through the bed depth onto the axial position along the furnace. The example covers updraft drying (UDD), downdraft drying (DDD), preheating (PH), firing (FZ), after-firing (AF), and the three cooling zones.

```bash
python straight_grate_pseudo_2d_fdm.py --workers 4 --output-dir results/straight_grate
```

![Prescribed gas-inlet temperature and predicted gas-outlet temperature compared with plant thermocouples along the straight grate](./figs/04_site_TE_vs_FDM.webp)

*The dashed curve is the prescribed gas-inlet temperature profile, and the orange curve is the predicted gas-outlet profile. Independent outlet comparisons use the UDD upper-hood points, windboxes WB3–WB14, and cooling-zone upper-hood points UH16–UH22. UH15 contributes to the AF inlet boundary condition and is shown as a separate coupled check.*

The calculation follows the overall rise in outlet gas temperature through the hot zones and the decline through the cooling zones. Differences remain at some windboxes and cooling-zone hood points. The run saves the simulated fields in `complete_result.npz` and the pointwise temperature comparison in `04_site_TE_vs_FDM.csv`.

## References for the comparisons

- Fjällborg Ö, Andersson C, Marjavaara D, Sandeep Kumar TK, Dahlin A. 2026. Experimental and numerical evaluation of convective heat transfer correlations in a packed bed of iron ore pellets. *International Journal of Heat and Mass Transfer*. 257:128217. [DOI](https://doi.org/10.1016/j.ijheatmasstransfer.2025.128217)
- Tsukerman T, Duchesne C, Hodouin D. 2007. On the drying rates of individual iron oxide pellets. *International Journal of Mineral Processing*. 83(3–4):99–115. [DOI](https://doi.org/10.1016/j.minpro.2007.06.004)

The script headers list the references for the numerical models, constitutive relations and additional cases.
