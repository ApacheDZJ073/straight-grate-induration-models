# Straight-grate iron ore pellet induration models

This repository provides numerical examples accompanying the review *Multiscale modeling and industrial applications of straight-grate iron ore pellet induration: A review*. The examples cover three spatial scales, from transport and reaction within individual pellets to gas–solid heat transfer in packed beds and industrial-scale straight-grate induration. Each Python script can be run independently and adapted for further research.

## Model overview

| Scale | Python script | Modeling examples |
| --- | --- | --- |
| Single pellet | [single_pellet_axisymmetric_ns_centered.py](./single_pellet_axisymmetric_ns_centered.py) | Drying, magnetite oxidation, and external gas flow |
| Pellet bed | [pilot_bed_fdm_literature.py](./pilot_bed_fdm_literature.py) | Transient gas–solid heat transfer and evolution of thermal and reaction fields |
| Straight-grate furnace | [straight_grate_pseudo_2d_fdm.py](./straight_grate_pseudo_2d_fdm.py) | Pseudo-two-dimensional modeling and comparison with industrial gas-outlet temperature measurements |

## Getting started

Use Python 3.10 or later. Install the dependencies from the repository directory:

```bash
python -m pip install numpy scipy matplotlib
```

Each script provides a `--help` option listing its available model configurations and command-line arguments. Example commands and representative simulation results are presented below.

## 1. Single-pellet modeling

The single-pellet model employs an axisymmetric finite-volume discretization to describe transient transport within an iron ore pellet. An optional rectangular gas domain, solved using a Q2/Q1 finite-element formulation, provides the external velocity and pressure fields. The script includes separate modes for pellet drying and magnetite oxidation.

### 1.1. Single-pellet drying

The drying model describes transient heat and moisture transport within the pellet and moisture release into the surrounding gas. Case B from Tsukerman et al. (2007) is used for comparison with experimental measurements.

```bash
python single_pellet_axisymmetric_ns_centered.py --mode drying --drying-case B --output results/single_pellet_B
python single_pellet_axisymmetric_ns_centered.py --mode drying --drying-case B --external-domain --front-times-s 570 1590 3400 --output results/single_pellet_B_external
```

#### Comparison with experimental measurements

![Comparison of single-pellet mass, temperature, and drying rate for Case B](./figs/paper_Fig05_B.webp)

*Comparison of the calculated and measured pellet mass, surface temperature, center temperature, mid-radius temperature, and drying rate. The calculations reproduce the overall mass-loss and heating trends, although discrepancies remain near the peak drying rate.*

#### External gas flow

![Gas velocity magnitude, streamlines, and gauge pressure around the pellet](./figs/external_velocity_field.webp)

*Calculated velocity and pressure fields in the external gas domain. The streamlines illustrate upward flow around the pellet and recirculation in its downstream region.*

#### Spatial distributions of moisture

![External water-vapor mole fraction, pore water-vapor concentration, and normalized liquid-water content at selected times](./figs/coupled_species_fields.webp)

*Calculated moisture fields at 570, 1590, and 3400 s. The rows show the water-vapor mole fraction in the external gas, the water-vapor concentration within the pellet pores, and the normalized liquid-water content (W/W₀). As drying proceeds, the low-moisture region extends toward the pellet interior.*

#### Transient evolution of moisture fields

![Animation of moisture transport during single-pellet drying](./figs/drying_fields_1x3.gif)

*Evolution of the external and internal water-vapor fields and the normalized liquid-water content during drying, illustrating moisture transport within the pellet and its release into the surrounding gas.*

The drying simulations generate CSV histories and NPZ field data. The external-domain configuration also produces gas-flow and species-distribution plots.

### 1.2. Single-pellet magnetite oxidation

The oxidation model describes the coupling between oxygen transport in the external gas, oxygen diffusion within the pellet pores, and the oxidation of magnetite (Fe₃O₄) to hematite (Fe₂O₃).

#### Transient evolution of oxygen and conversion fields

![Animation of oxygen transport and magnetite conversion during single-pellet oxidation](./figs/oxidation_fields_1x3.gif)

*Evolution of the oxygen mole fraction in the external gas, the oxygen mole fraction within the pellet pores, and the local magnetite conversion. The animation illustrates the spatial and temporal development of the oxidation process.*

## 2. Pellet-bed modeling

The axisymmetric finite-difference model resolves transient gas–solid heat transfer in a packed bed of iron ore pellets. The results below include a heat-transfer benchmark using fired pellets and additional animations illustrating thermal-field evolution and reaction progress in a pellet bed.

### 2.1. Gas–solid heat-transfer benchmark

The benchmark reproduces the 300 °C inlet stage reported by Fjällborg et al. (2026), using the Wakao–Funazkri gas–solid heat-transfer correlation and a temperature-dependent solid heat capacity. Separate energy equations are solved for the gas and solid phases.

```bash
python pilot_bed_fdm_literature.py --case fjallborg --fjallborg-htc wakao --fjallborg-cp fdm --end-time 1800 --no-field-plots --output results/pellet_bed_heat_transfer
```

![Comparison of measured and calculated solid temperatures at three relative bed heights](./figs/temperature_comparison.webp)

*Comparison of the measured and calculated solid temperatures at 90%, 50%, and 10% of the bed height. The model reproduces the sequential temperature rise at different bed depths, with delayed heating at the deeper positions. The calculated and measured temperatures approach similar values toward the end of the plotted interval.*

The benchmark generates temperature histories, comparison data, and error metrics in CSV format, together with field snapshots in NPZ format.

### 2.2. Transient evolution of temperature fields

![Animation of gas and solid temperature fields in the pellet bed](./figs/pilot_bed_temperature.gif)

*Evolution of the gas and solid temperature fields in the axisymmetric pellet-bed domain, illustrating transient heat transfer and the spatial development of temperature gradients.*

### 2.3. Transient evolution of solid-phase variables

![Animation of liquid-water inventory, magnetite conversion, and carbonate conversion in the pellet bed](./figs/pilot_bed_reactions.gif)

*Evolution of four solid-phase variables: liquid-water inventory, magnetite conversion, CaCO₃ conversion, and MgCO₃ conversion. The animation illustrates the spatial and temporal development of drying, magnetite oxidation, and carbonate decomposition.*

The animations in Sections 2.2 and 2.3 illustrate additional pellet-bed simulations and are distinct from the fired-pellet heat-transfer benchmark in Section 2.1.

## 3. Pseudo-two-dimensional straight-grate furnace modeling

The moving-slice finite-difference model reconstructs the pseudo-two-dimensional fields by mapping the transient solution through the bed depth onto the axial position along the furnace. The model covers updraft drying (UDD), downdraft drying (DDD), preheating (PH), firing (FZ), after-firing (AF), and the three cooling zones.

```bash
python straight_grate_pseudo_2d_fdm.py --workers 4 --output-dir results/straight_grate
```

### 3.1. Comparison with industrial measurements

![Prescribed gas-inlet temperatures and calculated gas-outlet temperatures compared with industrial measurements along the straight grate](./figs/04_site_TE_vs_FDM.webp)

*Comparison of the prescribed gas-inlet temperature profile, calculated gas-outlet temperatures, and industrial thermocouple measurements. The independent outlet comparisons include the UDD upper-hood points, windboxes WB3–WB14, and cooling-zone upper-hood points UH16–UH22. UH15 contributes to the AF inlet boundary condition and is therefore presented separately as a coupled check.*

The model reproduces the overall increase in gas-outlet temperature through the hot zones and the subsequent decrease through the cooling zones. Discrepancies remain at some windbox and cooling-zone upper-hood measurement locations.

The simulation generates the calculated fields in `complete_result.npz` and the pointwise temperature comparison in `04_site_TE_vs_FDM.csv`.

## References for the experimental comparisons

- Fjällborg Ö, Andersson C, Marjavaara D, Sandeep Kumar TK, Dahlin A. 2026. Experimental and numerical evaluation of convective heat transfer correlations in a packed bed of iron ore pellets. *International Journal of Heat and Mass Transfer*. 257:128217. [DOI](https://doi.org/10.1016/j.ijheatmasstransfer.2025.128217)
- Tsukerman T, Duchesne C, Hodouin D. 2007. On the drying rates of individual iron oxide pellets. *International Journal of Mineral Processing*. 83(3–4):99–115. [DOI](https://doi.org/10.1016/j.minpro.2007.06.004)

Further references for the numerical formulations, constitutive relations, and additional simulation cases are provided in the corresponding script headers.
