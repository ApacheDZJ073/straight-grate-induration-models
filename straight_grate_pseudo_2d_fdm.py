"""Pseudo-two-dimensional moving-slice model of straight-grate induration

The finite difference solver follows a moving bed slice and reconstructs
fields along the furnace length and bed height. It couples gas, pellet-bed,
hearth-layer, and grate heat transfer with species transport and reaction.
The single-case and dataset modes can use multiple worker processes.

References

- Ergun S. 1952. Fluid flow through packed columns. Chemical Engineering
  Progress. 48(2):89–94.
- Fjällborg Ö, Andersson C, Marjavaara D, Sandeep Kumar TK, Dahlin A. 2026.
  Experimental and numerical evaluation of convective heat transfer correlations
  in a packed bed of iron ore pellets. International Journal of Heat and Mass
  Transfer. 257:128217. https://doi.org/10.1016/j.ijheatmasstransfer.2025.128217.
- Gunn DJ. 1978. Transfer of heat or mass to particles in fixed and
  fluidised beds. International Journal of Heat and Mass Transfer.
  21(4):467–476. https://doi.org/10.1016/0017-9310(78)90080-7.
- Ranz WE, Marshall WR Jr. 1952. Evaporation from drops. Chemical Engineering
  Progress. 48(3):141–146 and 48(4):173–180.
- Tan S, Peng J, Shi H. 2016. Modeling and simulation of iron ore pellet
  drying and induration process with accurate bed void fraction calculation.
  Drying Technology. 34(6):651–664. https://doi.org/10.1080/07373937.2015.1070357.
- Thurlby JA, Batterham RJ, Turner RE. 1979. Development and validation
  of a mathematical model for the moving grate induration of iron ore pellets.
  International Journal of Mineral Processing. 6(1):43–64.
  https://doi.org/10.1016/0301-7516(79)90031-0.
- Thurlby JA. 1988. A dynamic mathematical model of the complete grate/kiln
  iron-ore pellet induration process. Metallurgical Transactions B.
  19(1):103–112. https://doi.org/10.1007/BF02666496.
- Wakao N, Kaguei S, Funazkri T. 1979. Effect of fluid dispersion coefficients
  on particle-to-fluid heat transfer coefficients in packed beds. Chemical
  Engineering Science. 34(3):325–336. https://doi.org/10.1016/0009-2509(79)85064-2.
- Wang C. 2019. Master's thesis (in Chinese). The supplied model notes
  identify the author and year and credit this thesis for the porous
  steel grate representation.

Fjällborg et al. provide the comparison basis for the packed-bed
heat-transfer options, including the Rowe–Claxton correlation. The Thurlby
references document the grate properties and the oxidation kinetics
associated with the Thurlby option. The script contains the inputs and
comparison measurements for the supplied industrial case.

Commands

Use Python 3.10 or later.

    python -m pip install numpy matplotlib
    python straight_grate_pseudo_2d_fdm.py --help
    python straight_grate_pseudo_2d_fdm.py --workers 4
    python straight_grate_pseudo_2d_fdm.py --workers 1 --no-plots
    python straight_grate_pseudo_2d_fdm.py --plots-only
    python straight_grate_pseudo_2d_fdm.py --dataset --help
    python straight_grate_pseudo_2d_fdm.py --dataset --smoke --workers 3 --output-dir fdm_smoke_test

SciPy is optional and accelerates the banded linear solves when available.
Use --output-dir PATH to choose a result directory. Relative paths are
resolved from the script directory. The default single-case directory is
fdm_corrected_results. --plots-only uses the saved complete_result.npz in
that directory. Use a separate directory for --smoke, which refreshes the
test outputs. --all-reactions-off disables chemical reactions, and
--no-oxidation-heat suppresses the magnetite oxidation heat source.

Outputs

- complete_result.npz contains the furnace-length and bed-height grids,
  gas and solid temperatures, pressure, flow and species fields, and
  reaction and balance diagnostics.
- run_configuration.json records the inputs. The CSV diagnostics report
  coupled-step balances, heat sources at selected bed positions, and
  integrated heat budgets by process zone.
- The full plotting workflow produces field plots, bed-height profiles,
  and comparisons with the embedded plant temperatures, pressure drops
  and outlet humidity. --no-plots skips these plots and retains the
  coupled-step balance figure and numerical diagnostics.
- Dataset mode writes sampled case conditions, simulation arrays and
  point-sample NPZ shards, together with a shard manifest and normalization
  metadata in the selected dataset directory.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from typing import Dict, Iterable, Optional, Tuple

import matplotlib as mpl
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np


def trapezoidal_integral(values, dx):
    trapezoid_fn = getattr(np, "trapezoid", None)
    if trapezoid_fn is not None:
        return trapezoid_fn(values, dx=dx)
    return np.trapz(values, dx=dx)



FONT_TITLE = 22
FONT_AXIS_LABEL = 18
FONT_TICK = 15
FONT_LEGEND = 14
FONT_ZONE = 14
FONT_COLORBAR_LABEL = 18
FONT_COLORBAR_TICK = 15

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.weight": "bold",
    "axes.titleweight": "bold",
    "axes.labelweight": "bold",
    "axes.titlesize": FONT_TITLE,
    "axes.labelsize": FONT_AXIS_LABEL,
    "xtick.labelsize": FONT_TICK,
    "ytick.labelsize": FONT_TICK,
    "legend.fontsize": FONT_LEGEND,
    "figure.titlesize": FONT_TITLE,
    "figure.titleweight": "bold",
    "mathtext.fontset": "stix",
    "mathtext.default": "bf",
    "axes.unicode_minus": False,
})


def apply_times_new_roman_bold(ax):
    ax.title.set_fontfamily("Times New Roman")
    ax.title.set_fontweight("bold")
    ax.xaxis.label.set_fontfamily("Times New Roman")
    ax.xaxis.label.set_fontweight("bold")
    ax.yaxis.label.set_fontfamily("Times New Roman")
    ax.yaxis.label.set_fontweight("bold")

    for label in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        label.set_fontfamily("Times New Roman")
        label.set_fontweight("bold")
        label.set_fontsize(FONT_TICK)


def apply_colorbar_times_new_roman_bold(colorbar):
    colorbar.ax.yaxis.label.set_fontfamily("Times New Roman")
    colorbar.ax.yaxis.label.set_fontweight("bold")
    colorbar.ax.yaxis.label.set_fontsize(FONT_COLORBAR_LABEL)

    for label in colorbar.ax.get_yticklabels():
        label.set_fontfamily("Times New Roman")
        label.set_fontweight("bold")
        label.set_fontsize(FONT_COLORBAR_TICK)

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_RESULT_DIR = SCRIPT_DIR / "fdm_corrected_results"
DEFAULT_DATASET_DIR = SCRIPT_DIR / "fdm_dataset_results"
OUT_DIR = str(DEFAULT_RESULT_DIR)


def resolve_output_dir(path):
    target = Path(path).expanduser()
    return (target if target.is_absolute() else SCRIPT_DIR / target).resolve()


def ensure_output_dir(path):
    target = resolve_output_dir(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


GRATE_LEN = 125.0

V_MPM_SITE = 3.439040806985671
V0 = V_MPM_SITE / 60.0
T_TOTAL0 = GRATE_LEN / V0

SITE_PROCESS_ZONE_EDGES_M = np.array([0.,11.7,23.7,41.7,72.3,81.,101.7,113.7,125.])
SITE_FLOW_ZONE_EDGES_M = SITE_PROCESS_ZONE_EDGES_M.copy()
SITE_ZONE_EDGES_M = SITE_PROCESS_ZONE_EDGES_M
ZONES = [(name,SITE_FLOW_ZONE_EDGES_M[i]/V0,SITE_FLOW_ZONE_EDGES_M[i+1]/V0,dp,sgn,None,None)
         for i,(name,dp,sgn) in enumerate(zip(
         ('UDD','DDD','PH','FZ','AF','CZ-1','CZ-2','CZ-3'),
         (35.8,-26.8,-29.,-8.2,-8.4,22.7,17.8,19.2),(1,-1,-1,-1,-1,1,1,1)))]
DISPLAY_ZONES = [(z[0],SITE_PROCESS_ZONE_EDGES_M[i],SITE_PROCESS_ZONE_EDGES_M[i+1])
                 for i,z in enumerate(ZONES)]
CZ1_INTERNAL_PRESSURE_BREAK_M = 84.45

H_BED = 0.4244437187457907
HEARTH_LAYER_THICKNESS_M = 0.100
PELLET_BED_HEIGHT_M = H_BED - HEARTH_LAYER_THICKNESS_M
if PELLET_BED_HEIGHT_M <= 0.0:
    raise ValueError("H_BED must exceed HEARTH_LAYER_THICKNESS_M")
V_MPS = V0
V_MPM = V_MPM_SITE
DP_M = 0.012
DP_MM = DP_M * 1000.0
EPS_INIT = 0.4
SPHERICITY = 1

NY = 160
N_TIME = 1500
DT_DEFAULT = 0.5
MAX_COUPLED_ITER = 8
COUPLED_TOL_T = 0.25
COUPLED_TOL_Y = 2.0e-5
COUPLED_TOL_G = 1.0e-3
RELAX_TG = 0.65
RELAX_YG = 0.55

USE_DYNAMIC_POROSITY = False
ENABLE_GAS_AXIAL_DIFFUSION = True
ENABLE_GAS_CONSERVATIVE_COUPLING = True
GAS_ENTHALPY_REFERENCE_K = 273.15
GAS_PRESSURE_REL_TOL = 1.0e-4

ENABLE_SCHOTTE_RADIATION_HTC = False
ENABLE_O2_LOCAL_SUPPLY_LIMIT = False
INCLUDE_CONVECTIVE_MOMENTUM = True

SITE_PROFILE_HEIGHT_FRACTIONS = (0.1, 0.3, 0.5, 0.7, 0.9)
SITE_TEMPERATURE_PROFILE_HEIGHT_FRACTIONS = (0.0,) + SITE_PROFILE_HEIGHT_FRACTIONS
ARTICLE_TS_PROFILE_HEIGHTS_M = tuple(HEARTH_LAYER_THICKNESS_M + frac * PELLET_BED_HEIGHT_M for frac in SITE_TEMPERATURE_PROFILE_HEIGHT_FRACTIONS)

HTC_MODEL_MODIFIED_RANZ_MARSHALL = 1
HTC_MODEL_WAKAO_FUNAZKRI = 2
HTC_MODEL_ROWE_CLAXTON = 3
HTC_MODEL_GUNN = 4
HTC_MODEL_TAVASSOLI = 5
HTC_MODEL_GNIELINSKI = 6

GAS_SOLID_HTC_MODEL = HTC_MODEL_MODIFIED_RANZ_MARSHALL

HEARTH_GAS_SOLID_HTC_MODEL = HTC_MODEL_WAKAO_FUNAZKRI


ENABLE_GRATE_POROUS_MEDIA = True
ENABLE_GRATE_BAR_HEAT_TRANSFER = True
ENABLE_GRATE_PRESSURE_DROP = True

GRATE_THICKNESS_M = 0.04
GRATE_POROSITY = 0.20

GRATE_N_LAYERS = 20
GRATE_INITIAL_T_C = 80.0

GRATE_STEEL_DENSITY_KG_M3 = 7850.0
GRATE_STEEL_K_W_MK = 25.0
GRATE_SOLID_VOLUME_FRACTION = 1.0 - GRATE_POROSITY

GRATE_HEAT_TRANSFER_AREA_PER_PLAN_M2_M2 = 2.0
GRATE_SPECIFIC_SURFACE_AREA_M2_M3 = (
    GRATE_HEAT_TRANSFER_AREA_PER_PLAN_M2_M2 / GRATE_THICKNESS_M
)

GRATE_RESISTANCE_CALIBRATION_EQUIV_BED_M = 0.025
GRATE_RESISTANCE_CALIBRATION_EPS = 0.35
GRATE_RESISTANCE_CALIBRATION_DP_M = 0.016
GRATE_RESISTANCE_CALIBRATION_SPHERICITY = 1.0

_GRATE_EPS_REF = GRATE_RESISTANCE_CALIBRATION_EPS
_GRATE_DP_REF = GRATE_RESISTANCE_CALIBRATION_DP_M
_GRATE_PHI_REF = GRATE_RESISTANCE_CALIBRATION_SPHERICITY
_GRATE_SCALE_REF = (
    GRATE_RESISTANCE_CALIBRATION_EQUIV_BED_M / GRATE_THICKNESS_M
)

GRATE_VISCOUS_RESISTANCE_1_M2 = (
    150.0 * (1.0 - _GRATE_EPS_REF) ** 2
    / (_GRATE_EPS_REF ** 3 * (_GRATE_PHI_REF * _GRATE_DP_REF) ** 2)
    * _GRATE_SCALE_REF
)
GRATE_INERTIAL_RESISTANCE_1_M = (
    3.5 * (1.0 - _GRATE_EPS_REF)
    / (_GRATE_EPS_REF ** 3 * _GRATE_PHI_REF * _GRATE_DP_REF)
    * _GRATE_SCALE_REF
)
GRATE_PERMEABILITY_M2 = 1.0 / GRATE_VISCOUS_RESISTANCE_1_M2


AF_UPPER_HOOD_T_C = 1193.186742146810
AF_UPPER_HOOD_SOURCE_TAG = "RH_101351_TE/RH_101352_TE"
AF_UPPER_HOOD_PLANT_X_M = 77.0

AF_HOOD_PT_101341_PA = -83.563678808467
AF_HOOD_PT_101342_PA = -73.525405694467
AF_HOOD_PRESSURE_PA = 0.5 * (AF_HOOD_PT_101341_PA + AF_HOOD_PT_101342_PA)
AF_HOOD_PRESSURE_SOURCE_TAG = "RH_101341_PT/RH_101342_PT"

SITE_TEMP_C = {
    "UDD": (
        np.asarray([3.3, 9.3], dtype=np.float64),
        np.asarray([281.075004577637, 283.150001525879], dtype=np.float64),
    ),

    "DDD": (
        np.asarray([15.3, 22.0], dtype=np.float64),
        np.asarray([388.112501144409, 418.027777777778], dtype=np.float64),
    ),

    "PH": (
        np.asarray([
            24.30,
            27.86,
            30.26,
            33.26,
            36.76,
            39.26,
        ], dtype=np.float64),
        np.asarray([
            688.852273837003,
            777.503894558200,
            822.128331163194,
            904.806024823870,
            1062.935465494792,
            1155.554321289062,
        ], dtype=np.float64),
    ),

    "FZ": (
        np.asarray([
            42.26,
            45.26,
            48.26,
            51.26,
            54.26,
            57.26,
            60.26,
            63.26,
            66.26,
            69.26,
        ], dtype=np.float64),
        np.asarray([
            1242.518554687500,
            1269.432423909505,
            1264.454223632812,
            1274.011789957682,
            1271.729410807292,
            1275.534873453776,
            1278.169038221572,
            1274.271026611329,
            1272.312546053800,
            1274.373442038511,
        ], dtype=np.float64),
    ),

    "AF": (
        np.asarray([75.3, 79.8], dtype=np.float64),
        np.asarray([AF_UPPER_HOOD_T_C, AF_UPPER_HOOD_T_C], dtype=np.float64),
    ),
}


PH_FZ_INLET_TE_X_M = np.concatenate((SITE_TEMP_C["PH"][0], SITE_TEMP_C["FZ"][0]))
PH_FZ_INLET_TE_C = np.concatenate((SITE_TEMP_C["PH"][1], SITE_TEMP_C["FZ"][1]))
if not np.all(np.diff(PH_FZ_INLET_TE_X_M) > 0):
    raise ValueError("PH/FZ temperature sensor coordinates must increase strictly.")

COOLING_AIR_INLET_T_K = 303.15

SITE_ALL_WINDBOX_T_C = {
    3.3: 281.075004577637,
    9.3: 283.150001525879,
    15.3: 190.800003051758,
    21.3: 129.150001525879,
    27.3: 112.166666666667,
    33.3: 132.912500381470,
    39.3: 190.442856924874,
    45.3: 277.022223578559,
    51.3: 303.174999237061,
    57.3: 325.500000000000,
    63.3: 424.233334859212,
    69.3: 490.409090909091,
    75.3: 557.984211168791,
    79.8: 475.736361416903,
}
SITE_WINDBOX_T_C = {
    x: SITE_ALL_WINDBOX_T_C[x]
    for x in (15.3, 21.3, 27.3, 33.3, 39.3, 45.3,
              51.3, 57.3, 63.3, 69.3, 75.3, 79.8)
}
SITE_WINDBOX_NUMBER_BY_X = {
    3.3: 1, 9.3: 2, 15.3: 3, 21.3: 4, 27.3: 5, 33.3: 6,
    39.3: 7, 45.3: 8, 51.3: 9, 57.3: 10, 63.3: 11, 69.3: 12,
    75.3: 13, 79.8: 14,
}

SITE_HUMIDITY_COMPARISON_BASIS = "mass_percent"

SITE_WINDBOX_HUMIDITY_PERCENT = {
    15.3: 15.28614436255561,
    21.3: 14.16621531758990,
    27.3: 12.21561100006103,
    33.3:  5.810717989758747,
    39.3:  4.313173685318384,
}

SITE_WINDBOX_HUMIDITY_SOURCE_BY_X = {
    15.3: "RH_10103_HU",
    21.3: "RH_10104_HU",
    27.3: "RH_10105_HU",
    33.3: "RH_10106_HU",
    39.3: "RH_10107_HU",
}

SITE_WINDBOX_HUMIDITY_NAME_BY_X = {
    15.3: "3#风箱烟气湿度MIT-10103",
    21.3: "4#风箱烟气湿度MIT-10104",
    27.3: "5#风箱烟气湿度MIT-10105",
    33.3: "6#风箱烟气湿度MIT-10106",
    39.3: "7#风箱烟气湿度MIT-10107",
}

SITE_DP_X_M = np.asarray(
    [2.7, 8.7, 14.7, 20.7, 26.7, 32.7, 38.7, 44.7, 50.7, 56.7,
     62.7, 68.7, 74.7, 79.2, 82.2, 86.7, 92.7, 98.7, 104.7, 110.7,
     116.7, 122.7], dtype=np.float64,
)

SITE_WINDBOX_PRESSURE_PA = np.asarray([
     3923.252903181931,  4041.207489214446,
    -2881.560966886323, -3065.045139245820,
    -3235.568757642779, -3347.644797542639,
    -3392.157669725089, -3247.680739352578,
     -977.597499715871, -1016.742388407389,
     -968.993844657109,  -962.745750159548,
     -939.388241684228,  -923.280966909308,
     2234.333306550980,  2259.039983414767,
     2296.914067761652,  2091.964051127434,
     1896.586846887020,  1814.606957002119,
     1881.303576000950,  1646.791213545306,
], dtype=np.float64)

SITE_HOOD_PRESSURE_PA = np.asarray([
    -201.636993408203, -213.289648892587,
    -340.674297464305, -337.684666074556,
    -302.252724483095, -307.898781085837,
    -281.736949526031, -291.703701150828,
    -230.858912500842, -227.640731285358,
    -196.959098552835, -194.014577931371,
     AF_HOOD_PRESSURE_PA, AF_HOOD_PRESSURE_PA,
     AF_HOOD_PRESSURE_PA, -78.544542251467,
     -62.513130451071,  -43.465405694370,
     -85.264279135342,  -84.275431665881,
    -371.355239341999, -392.359314491009,
], dtype=np.float64)

SITE_DP_MBAR = np.abs(SITE_WINDBOX_PRESSURE_PA - SITE_HOOD_PRESSURE_PA) / 100.0

CZ1_DP_SCALE = 2.00
CZ2_DP_SCALE = 1.50
CZ3_DP_SCALE = 1.50

def site_dp_scale_factor(x_m: float) -> float:
    x = float(x_m)
    if SITE_PROCESS_ZONE_EDGES_M[5] <= x < SITE_PROCESS_ZONE_EDGES_M[6]:
        return float(CZ1_DP_SCALE)
    if SITE_PROCESS_ZONE_EDGES_M[6] <= x < SITE_PROCESS_ZONE_EDGES_M[7]:
        return float(CZ2_DP_SCALE)
    if SITE_PROCESS_ZONE_EDGES_M[7] <= x <= SITE_PROCESS_ZONE_EDGES_M[8]:
        return float(CZ3_DP_SCALE)
    return 1.0


AF_DOWN_PRESSURE_X_M = np.asarray([74.7, 79.2], dtype=np.float64)
AF_DOWN_PRESSURE_INDICES = np.asarray([12, 13], dtype=int)
AF_UP_PRESSURE_X_M = np.asarray([82.2], dtype=np.float64)
AF_UP_PRESSURE_INDICES = np.asarray([14], dtype=int)
FZ_PRESSURE_X_M = np.asarray([44.7, 50.7, 56.7, 62.7, 68.7], dtype=np.float64)
FZ_PRESSURE_INDICES = np.asarray([7, 8, 9, 10, 11], dtype=int)

SITE_UPPER_HOOD_VALIDATION = (
    ("UDD-UH1",  3.5,   3.5,   61.468750000000, "RH_101311_TE/RH_101312_TE"),
    ("UDD-UH2", 10.0,  10.0,   87.441665649414, "RH_101313_TE/RH_101314_TE"),

    ("UH15",    77.0,  82.2, 1193.186742146810, "RH_101351_TE/RH_101352_TE"),

    ("UH16",    87.3,  87.3, 1107.434868583852, "RH_101361_TE/RH_101362_TE"),
    ("UH17",    93.9,  93.9, 1066.741811116536, "RH_101363_TE/RH_101364_TE"),
    ("UH18",    99.3,  99.3,  980.563665536734, "RH_101365_TE/RH_101366_TE"),
    ("UH19",   105.3, 105.3,  685.450403425429, "RH_101391_TE/RH_101392_TE"),
    ("UH20",   111.3, 111.3,  566.314535474020, "RH_101393_TE/RH_101394_TE"),
    ("UH21",   117.3, 117.3,  384.483211367738, "RH_101411_TE/RH_101412_TE"),
    ("UH22",   123.3, 123.3,  267.257336823837, "RH_101413_TE/RH_101414_TE"),
)

SITE_UPPER_OUTLET_T_C = {
    float(plant_x): float(plant_c)
    for _, plant_x, _, plant_c, _ in SITE_UPPER_HOOD_VALIDATION
}
SITE_UPPER_OUTLET_MODEL_X = {
    float(plant_x): float(model_x)
    for _, plant_x, model_x, _, _ in SITE_UPPER_HOOD_VALIDATION
}
SITE_UPPER_OUTLET_LABEL_BY_X = {
    float(plant_x): label
    for label, plant_x, _, _, _ in SITE_UPPER_HOOD_VALIDATION
}
SITE_UPPER_OUTLET_TAG_BY_X = {
    float(plant_x): tag
    for _, plant_x, _, _, tag in SITE_UPPER_HOOD_VALIDATION
}

DEFAULT_INLET_GAS = {
    "H2O": 0.0100,
    "CO2": 0.0000,
    "O2":  0.2320,
}
ZONE_INLET_GAS = {zone[0]: DEFAULT_INLET_GAS.copy() for zone in ZONES}


def _interp_hold(x, xp, fp):
    return float(np.interp(float(x), np.asarray(xp), np.asarray(fp)))


def site_inlet_temperature(zone_name: str, x_m: float) -> float:

    if zone_name in ("PH", "FZ"):
        return _interp_hold(x_m, PH_FZ_INLET_TE_X_M, PH_FZ_INLET_TE_C) + 273.15
    if zone_name in SITE_TEMP_C:
        xp, tp = SITE_TEMP_C[zone_name]
        return _interp_hold(x_m, xp, tp) + 273.15

    if zone_name in ("CZ-1", "CZ-2", "CZ-3"):
        return COOLING_AIR_INLET_T_K

    raise KeyError(f"No site inlet-temperature boundary for zone {zone_name!r}")


def _site_pressure_interp_segmented(x_m, values):
    x=float(x_m); a=np.asarray(values,dtype=float)
    if 41.7<=x<72.3: idx=np.array([7,8,9,10,11])
    elif 72.3<=x<81.: idx=np.array([12,13])
    elif 81.<=x<84.45: return float(a[14])
    elif 84.45<=x<101.7: idx=np.array([15,16,17])
    else: return _interp_hold(x,SITE_DP_X_M,a)
    return float(np.interp(x,SITE_DP_X_M[idx],a[idx]))



def site_bed_dp_mbar(x_m: float) -> float:
    base_dp = _site_pressure_interp_segmented(x_m, SITE_DP_MBAR)
    return float(base_dp) * site_dp_scale_factor(x_m)


def site_windbox_gauge_pressure_pa(x_m: float) -> float:
    return _site_pressure_interp_segmented(x_m, SITE_WINDBOX_PRESSURE_PA)


def site_hood_gauge_pressure_pa(x_m: float) -> float:
    return _site_pressure_interp_segmented(x_m, SITE_HOOD_PRESSURE_PA)


def local_absolute_pressure_from_relative(x_m, p_relative_pa, sgn):
    p_rel = np.asarray(p_relative_pa, dtype=np.float64)
    if int(sgn) > 0:
        p_ref_gauge = site_hood_gauge_pressure_pa(float(x_m))
    else:
        p_ref_gauge = site_windbox_gauge_pressure_pa(float(x_m))
    p_abs = P_OPERATING + float(p_ref_gauge) + p_rel
    return clamp(p_abs, 2.0e4, 3.0e5)


P_OPERATING = 101325.0
R_UNIV = 8.314462618
R_AIR = 287.0
PI = np.pi
SMALL = 1.0e-20

T_INIT = 303.15
HEARTH_INITIAL_T_C = 86.0
T_MIN = 250.0
T_MAX = 2200.0
POROSITY_MIN = 0.02
POROSITY_MAX = 0.95

MU0 = 1.72e-5
TREF = 273.15
SUTH_S = 113.0
SUTH_CC = 386.15

ENABLE_CHEMICAL_REACTIONS = True
ENABLE_DRYING_REACTION = ENABLE_CHEMICAL_REACTIONS and True
ENABLE_CONDENSATION_REACTION = ENABLE_CHEMICAL_REACTIONS and True
ENABLE_CACO3_CALCINATION = ENABLE_CHEMICAL_REACTIONS and True
ENABLE_MGCO3_CALCINATION = True
ENABLE_MAGNETITE_OXIDATION = True

DRYING_RATE_FACTOR = 1.0
CONDENSATION_RATE_FACTOR = 1.0
CACO3_RATE_FACTOR = 1.0
MGCO3_RATE_FACTOR = 1.0
MAGOX_RATE_FACTOR = 1.0

MW_H2O = 0.01801528
MW_AIR = 0.0289652
MW_CO2 = 0.0440095
MW_CACO3 = 0.1000869
MW_CAO = 0.0560774
MW_MGCO3 = 0.0843130
MW_MGO = MW_MGCO3 - MW_CO2
MW_O2 = 0.0319988
MW_N2 = 0.0280134
MW_FE3O4 = 0.231533
MW_FE2O3 = (4.0 * MW_FE3O4 + MW_O2) / 6.0

H_EVAP = 2256900.0
LATENT_TO_SOLID_DRYING = 1.0
LATENT_TO_SOLID_CONDENSATION = 0.5
DELTA_H_CACO3 = 1.78e6
DELTA_H_MGCO3_MOLAR = 117500.0
DELTA_H_MGCO3 = DELTA_H_MGCO3_MOLAR / MW_MGCO3
MAGOX_DELTA_H_PER_MOL_O2 = -4.72e5

RAW_INITIAL_MASS_FRACTION = {
    "Cr2O3": 0.003906,
    "Fe3O4": 0.613331,
    "Fe2O3": 0.242632,
    "Al2O3": 0.002525,
    "SiO2":  0.035312,
    "MgCO3": 0.008029,
    "MgO":   0.000000,
    "H2O_L": 0.095000,
    "inert": 0.000000,
    "CaCO3": 0.003455,
    "CaO":   0.000000,
}

TRUE_DENSITY = {
    "Cr2O3": 5220.0,
    "Fe3O4": 5170.0,
    "Fe2O3": 5240.0,
    "Al2O3": 3965.0,
    "SiO2":  2600.0,
    "MgCO3": 2960.0,
    "MgO":   3580.0,
    "H2O_L": 1000.0,
    "inert": 2260.0,
    "CaCO3": 2710.0,
    "CaO":   3340.0,
}

SOLID_COMPONENTS = tuple(RAW_INITIAL_MASS_FRACTION.keys())
REACTIVE_GAS_SPECIES = ("H2O", "CO2", "O2")

MOIST_DEPLETION_CUTOFF_REL = 1.0e-6
MOIST_DEPLETION_CUTOFF_ABS = 1.0e-8
CACO3_DEPLETION_CUTOFF_REL = 1.0e-6
CACO3_DEPLETION_CUTOFF_ABS = 1.0e-8
MGCO3_DEPLETION_CUTOFF_REL = 1.0e-6
MGCO3_DEPLETION_CUTOFF_ABS = 1.0e-8
MAGOX_DEPLETION_CUTOFF_REL = 1.0e-6
MAGOX_DEPLETION_CUTOFF_ABS = 1.0e-8

LIMESTONE_PRODUCT_LAYER_POROSITY = 0.29
LIMESTONE_PRODUCT_LAYER_EXPONENT = 1.41
MAGNESITE_PRODUCT_LAYER_POROSITY = 0.29
MAGNESITE_PRODUCT_LAYER_EXPONENT = 1.41
MGCO3_KCH_A = 2.5e5
MGCO3_KCH_E_OVER_R = 11200.0

STOICH_CO2_FROM_CACO3 = MW_CO2 / MW_CACO3
STOICH_CAO_FROM_CACO3 = MW_CAO / MW_CACO3
STOICH_CO2_FROM_MGCO3 = MW_CO2 / MW_MGCO3
STOICH_MGO_FROM_MGCO3 = MW_MGO / MW_MGCO3

MAGOX_T_ON = 513.15
MAGOX_TAN_O2_DIFF_COEFF = 9.71e-6
MAGOX_DAVE_O2_DIFF_COEFF = 9.45e-5
MAGOX_THURLBY_SWITCH_T_C = 388.0
MAGOX_THURLBY_LOW_A = 0.264e9
MAGOX_THURLBY_LOW_E_OVER_R = 19940.0
MAGOX_THURLBY_HIGH_A = 1.26e-4
MAGOX_THURLBY_HIGH_E_OVER_R = 1200.0
MAGOX_KINETICS_TAN = 1
MAGOX_KINETICS_THURLBY = 2
MAGOX_KINETICS_MODEL = MAGOX_KINETICS_THURLBY
MAGOX_USE_LITERATURE_O2_EQUILIBRIUM = True
MAGOX_O2_EQ_PRESSURE_COEFF = 1.01325e5
MAGOX_O2_EQ_EXP_A = 32.832
MAGOX_O2_EQ_EXP_B = 59998.0
MAGOX_PRODUCT_LAYER_POROSITY = 0.36
MAGOX_PRODUCT_LAYER_POROSITY_MIN = 0.02
MAGOX_PRODUCT_LAYER_POROSITY_MAX = 0.95

SCHOTTE_RAD_COEFF = 0.692
SCHOTTE_RAD_T3_DENOM = 1.0e8

SOLID_K_POLY_A0 = 19.8
SOLID_K_POLY_A1 = -4.7e-2
SOLID_K_POLY_A2 = 4.15e-5
SOLID_K_POLY_A3 = -1.23e-8
SOLID_K_SCALE = 0.279
SOLID_K_MIN = 0.05
SOLID_K_MAX = 20.0



def clamp(x, lo, hi):
    return np.minimum(np.maximum(x, lo), hi)


def positive(x):
    return np.maximum(x, 0.0)


def softplus_np(x):
    x = np.asarray(x, dtype=np.float64)
    return np.maximum(x, 0.0) + np.log1p(np.exp(-np.abs(x)))


def sigmoid_np(x):
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    positive_mask = x >= 0.0
    out[positive_mask] = 1.0 / (1.0 + np.exp(-x[positive_mask]))
    exp_x = np.exp(x[~positive_mask])
    out[~positive_mask] = exp_x / (1.0 + exp_x)
    return out


def smooth_positive_np(value, scale):
    scale = np.maximum(np.asarray(scale, dtype=np.float64), 1.0e-12)
    return scale * softplus_np(np.asarray(value, dtype=np.float64) / scale)


def smooth_floor_np(value, floor, width):
    return floor + width * softplus_np((np.asarray(value, dtype=np.float64) - floor) / width)


def smooth_cap_np(value, cap, width):
    return cap - width * softplus_np((cap - np.asarray(value, dtype=np.float64)) / width)


def zone_lengths_from_base(zones=ZONES):
    return [V0 * (t1 - t0) for (_, t0, t1, _, _, _, _) in zones]


def cumulative_zone_times(V_mps, lengths):
    edges = [0.0]
    for length in lengths:
        edges.append(edges[-1] + length / float(V_mps))
    return np.asarray(edges, dtype=np.float64)


def validate_initial_mass_fractions(
    mass_fractions: Dict[str, float],
    *,
    tolerance: float = 1.0e-10,
) -> Dict[str, float]:
    keys = set(mass_fractions)
    required = set(SOLID_COMPONENTS)
    missing = required - keys
    extra = keys - required
    if missing:
        raise ValueError(f"Initial composition is missing components: {sorted(missing)}")
    if extra:
        raise ValueError(f"Initial composition contains unknown components: {sorted(extra)}")

    result = {}
    for name in SOLID_COMPONENTS:
        value = float(mass_fractions[name])
        if not np.isfinite(value) or value < 0.0:
            raise ValueError(f"Invalid initial mass fraction {name}={value!r}")
        result[name] = value

    total = float(sum(result.values()))
    if total <= 0.0:
        raise ValueError("Initial composition sum must be positive.")
    if abs(total - 1.0) > tolerance:
        raise ValueError(
            f"Initial total mass fractions must sum to 1; current sum={total:.16g}."
        )

    anchor = "Cr2O3"
    correction = 1.0 - total
    result[anchor] += correction
    if result[anchor] < 0.0:
        raise ValueError("Floating-point normalization correction made Cr2O3 negative.")
    return result


def normalized_initial_mass_fractions(
    initial_mass_fractions: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    if initial_mass_fractions is None:
        total = float(sum(RAW_INITIAL_MASS_FRACTION.values()))
        if total <= 0.0:
            raise ValueError("Initial composition sum must be positive.")
        values = {
            name: float(RAW_INITIAL_MASS_FRACTION[name]) / total
            for name in SOLID_COMPONENTS
        }
        values["Cr2O3"] += 1.0 - float(sum(values.values()))
        return values
    return validate_initial_mass_fractions(initial_mass_fractions)


def initial_mixture_true_density(
    initial_mass_fractions: Optional[Dict[str, float]] = None,
) -> float:
    y0 = normalized_initial_mass_fractions(initial_mass_fractions)
    denom = sum(y0[name] / TRUE_DENSITY[name] for name in SOLID_COMPONENTS)
    if denom <= SMALL:
        raise ValueError("Invalid initial true-density mixture rule.")
    return 1.0 / denom


def calc_hearth_processed_composition(initial_mass_fractions=None):
    initial = normalized_initial_mass_fractions(initial_mass_fractions)
    y = dict(initial)
    y["Fe2O3"] += y["Fe3O4"] * (6.0 * MW_FE2O3 / (4.0 * MW_FE3O4))
    y["CaO"] += y["CaCO3"] * STOICH_CAO_FROM_CACO3
    y["MgO"] += y["MgCO3"] * STOICH_MGO_FROM_MGCO3
    for name in ("H2O_L", "Fe3O4", "CaCO3", "MgCO3"):
        y[name] = 0.0
    total = sum(y.values())
    if total <= 0.0:
        raise ValueError("Invalid processed hearth-layer composition")
    return {name: y[name] / total for name in SOLID_COMPONENTS}


def hearth_and_pellet_masks(yvec, hearth_m=HEARTH_LAYER_THICKNESS_M):
    y = np.asarray(yvec, dtype=np.float64)
    if not (0 <= float(hearth_m) < float(y[-1])):
        raise ValueError("Hearth layer must be shorter than total bed height")
    hearth = y < float(hearth_m)
    pellet = ~hearth
    if np.count_nonzero(pellet) < 2:
        raise ValueError("FDM grid has too few product-pellet nodes")
    return hearth, pellet


def get_hearth_m(result):
    return float(np.asarray(result.get("hearth_thickness_m", [HEARTH_LAYER_THICKNESS_M])).reshape(-1)[0])


def product_y(result, fraction):
    y = np.asarray(result["yvec"], dtype=np.float64)
    h = get_hearth_m(result)
    return h + float(fraction) * (float(y[-1]) - h)


def product_mask(result):
    return hearth_and_pellet_masks(result["yvec"], get_hearth_m(result))[1]


def product_field(result, field_key):
    y = np.asarray(result["yvec"], dtype=np.float64)
    data = np.asarray(result[field_key], dtype=np.float64)
    mask = product_mask(result)
    if data.shape[0] != y.size:
        raise ValueError(f"{field_key} has invalid vertical dimension")
    return y[mask] - get_hearth_m(result), data[mask, :]


def initialize_solid_inventories(
    ny: int,
    eps0: float,
    initial_mass_fractions: Optional[Dict[str, float]] = None,
    yvec=None,
):
    eps0 = float(np.clip(eps0, POROSITY_MIN, POROSITY_MAX))
    y0 = normalized_initial_mass_fractions(initial_mass_fractions)
    rho_true0 = initial_mixture_true_density(y0)
    rho_bulk0 = ((1.0 - eps0) * rho_true0 if PRODUCT_BULK_DENSITY_KG_M3 is None
                 else float(PRODUCT_BULK_DENSITY_KG_M3))
    if rho_bulk0 <= 0: raise ValueError("Product bulk density must be positive")
    solid = {
        name: np.full(ny, rho_bulk0 * y0[name], dtype=np.float64)
        for name in SOLID_COMPONENTS
    }
    if yvec is not None and HEARTH_LAYER_THICKNESS_M > 0.0:
        yvec = np.asarray(yvec, dtype=np.float64)
        if len(yvec) != ny:
            raise ValueError("yvec and ny are inconsistent")
        hearth_mask, _ = hearth_and_pellet_masks(yvec)
        hearth_y = calc_hearth_processed_composition(y0)
        hearth_rho_true = 1.0 / sum(
            hearth_y[name] / TRUE_DENSITY[name] for name in SOLID_COMPONENTS
        )
        hearth_rho_bulk = ((1.0 - eps0) * hearth_rho_true if HEARTH_BULK_DENSITY_KG_M3 is None
                           else float(HEARTH_BULK_DENSITY_KG_M3))
        if hearth_rho_bulk <= 0: raise ValueError("Hearth bulk density must be positive")
        for name in SOLID_COMPONENTS:
            solid[name][hearth_mask] = hearth_rho_bulk * hearth_y[name]
    c0 = {name: values.copy() for name, values in solid.items()}
    return solid, c0


def solid_bulk_density(solid: Dict[str, np.ndarray]) -> np.ndarray:
    total = np.zeros_like(next(iter(solid.values())))
    for name in SOLID_COMPONENTS:
        total += positive(solid[name])
    return total


def solid_volume_fraction(solid: Dict[str, np.ndarray]) -> np.ndarray:
    vf = np.zeros_like(next(iter(solid.values())))
    for name in SOLID_COMPONENTS:
        vf += positive(solid[name]) / TRUE_DENSITY[name]
    return clamp(vf, 0.0, 1.0 - POROSITY_MIN)


def active_porosity(solid: Dict[str, np.ndarray], eps_fixed: float) -> np.ndarray:
    if USE_DYNAMIC_POROSITY:
        return clamp(1.0 - solid_volume_fraction(solid), POROSITY_MIN, POROSITY_MAX)
    return np.full_like(next(iter(solid.values())), eps_fixed, dtype=np.float64)


def interfacial_area(eps, dp_m):
    eps = clamp(eps, POROSITY_MIN, POROSITY_MAX)
    return positive(6.0 * (1.0 - eps) / (SPHERICITY * max(dp_m, 1.0e-12)))


def depletion_cutoff(c0, rel, abs_value):
    return np.maximum(abs_value, rel * c0)


def conversion_from_inventory(c_now, c_initial):
    c_now = positive(np.asarray(c_now, dtype=np.float64))
    c_initial = positive(np.asarray(c_initial, dtype=np.float64))
    value = clamp(1.0 - c_now / np.maximum(c_initial, SMALL), 0.0, 1.0)
    return np.where(c_initial > SMALL, value, 0.0)


def availability(c_now, c_initial, relative_width=1.0e-4):
    c_now = positive(np.asarray(c_now, dtype=np.float64))
    c_initial = positive(np.asarray(c_initial, dtype=np.float64))
    width = relative_width * c_initial + 1.0e-8
    return c_now / np.maximum(c_now + width, SMALL)


def shrinking_core_radius(r0, c_now, c_initial):
    c_now = positive(np.asarray(c_now, dtype=np.float64))
    c_initial = positive(np.asarray(c_initial, dtype=np.float64))
    frac = (c_now + 1.0e-10 * c_initial) / (c_initial + 1.0e-10 * c_initial + SMALL)
    radius = r0 * np.power(np.maximum(frac, 1.0e-20), 1.0 / 3.0)
    return radius, frac



def complete_gas_mass_fractions(gas_y):
    h2o = positive(np.asarray(gas_y["H2O"], dtype=np.float64))
    co2 = positive(np.asarray(gas_y["CO2"], dtype=np.float64))
    o2 = positive(np.asarray(gas_y["O2"], dtype=np.float64))
    reactive = h2o + co2 + o2
    scale = np.where(reactive > 0.999999, 0.999999 / np.maximum(reactive, SMALL), 1.0)
    h2o = h2o * scale
    co2 = co2 * scale
    o2 = o2 * scale
    n2 = positive(1.0 - h2o - co2 - o2)
    total = np.maximum(h2o + co2 + o2 + n2, SMALL)
    return {
        "H2O": h2o / total,
        "CO2": co2 / total,
        "O2": o2 / total,
        "N2": n2 / total,
    }


def gas_mole_fractions(gas_y):
    y = complete_gas_mass_fractions(gas_y)
    n_h2o = y["H2O"] / MW_H2O
    n_co2 = y["CO2"] / MW_CO2
    n_o2 = y["O2"] / MW_O2
    n_n2 = y["N2"] / MW_N2
    denom = np.maximum(n_h2o + n_co2 + n_o2 + n_n2, SMALL)
    return {
        "H2O": n_h2o / denom,
        "CO2": n_co2 / denom,
        "O2": n_o2 / denom,
        "N2": n_n2 / denom,
    }


def gas_mixture_molecular_weight(gas_y):
    y = complete_gas_mass_fractions(gas_y)
    inv_mw = (
        y["H2O"] / MW_H2O
        + y["CO2"] / MW_CO2
        + y["O2"] / MW_O2
        + y["N2"] / MW_N2
    )
    return 1.0 / np.maximum(inv_mw, SMALL)


def gas_partial_pressures(gas_y, p_abs):
    p = clamp(np.asarray(p_abs, dtype=np.float64), 2.0e4, 3.0e5)
    x = gas_mole_fractions(gas_y)
    return {name: clamp(x[name], 0.0, 1.0) * p for name in ("H2O", "CO2", "O2", "N2")}


def gas_molar_concentrations(gas_y, p_abs, Tg):
    T = clamp(np.asarray(Tg, dtype=np.float64), T_MIN, T_MAX)
    partial = gas_partial_pressures(gas_y, p_abs)
    return {name: positive(partial[name] / (R_UNIV * T)) for name in partial}


def gas_props(Tg, p_abs=None, gas_y=None):
    Tg = clamp(np.asarray(Tg, dtype=np.float64), T_MIN, T_MAX)
    cp = 881.0 + 0.31 * Tg - 7.98e-5 * Tg * Tg
    cp = clamp(cp, 100.0, 2500.0)

    mu = MU0 * np.power(Tg / TREF, 1.5) * (SUTH_CC / (SUTH_S + Tg))
    mu = clamp(mu, 1.0e-8, 1.0e-2)

    kg = 0.0021 * np.power(Tg, 1.5) / (123.6 + Tg)
    kg = clamp(kg, 1.0e-5, 20.0)

    if p_abs is not None and gas_y is not None:
        p_local = clamp(np.asarray(p_abs, dtype=np.float64), 2.0e4, 3.0e5)
        mw_mix = gas_mixture_molecular_weight(gas_y)
        rho = p_local * mw_mix / (R_UNIV * Tg)
    else:
        rho = P_OPERATING / (R_AIR * Tg)
    rho = clamp(rho, 0.02, 10.0)
    return cp, mu, kg, rho


def solid_cp(Ts):
    T = clamp(np.asarray(Ts, dtype=np.float64), T_MIN, T_MAX)
    cp1 = 341.6 + 1.324 * T - 4.032e-4 * T * T
    cp2 = np.full_like(T, 1111.0)
    cp3 = 999.0 + 0.0461 * T
    cp = np.where(T <= 950.15, cp1, np.where(T <= 1050.15, cp2, cp3))
    return np.maximum(cp, 100.0)


def gas_sensible_enthalpy(T):
    T = clamp(np.asarray(T, dtype=np.float64), T_MIN, T_MAX)
    T0 = GAS_ENTHALPY_REFERENCE_K
    return (881.0 * (T-T0) + 0.155 * (T*T-T0*T0)
            - (7.98e-5 / 3.0) * (T**3-T0**3))


def solid_sensible_enthalpy(T):
    t = clamp(np.asarray(T, dtype=np.float64), T_MIN, T_MAX)
    t0 = GAS_ENTHALPY_REFERENCE_K
    b1, b2 = 950.15, 1050.15
    def low(v):
        return 341.6 * (v-t0) + 0.662*(v*v-t0*t0) - (4.032e-4/3.0)*(v**3-t0**3)
    h1 = low(b1)
    h2 = h1 + 1111.0*(b2-b1)
    return np.where(t<=b1,low(t),np.where(t<=b2,h1+1111.0*(t-b1),
                      h2+999.0*(t-b2)+0.02305*(t*t-b2*b2)))


def gas_interphase_sensible_sources(rates, Ts, Tg):
    hs = solid_sensible_enthalpy(Ts)
    hg = gas_sensible_enthalpy(Tg)
    sh = rates['S_H2O_g']
    sc = rates['S_CO2_g']
    so = rates['S_O2_g']
    source_g = np.maximum(sh,0.0)*hs + np.minimum(sh,0.0)*hg + sc*hs + so*hg
    q_s_correction = (-np.minimum(sh,0.0)-so)*(hg-hs)
    return source_g, q_s_correction


def solid_thermal_conductivity(Ts, hearth_mask=None):
    T = clamp(np.asarray(Ts, dtype=np.float64), T_MIN, T_MAX)
    k_fired_raw = (
        SOLID_K_POLY_A0 + SOLID_K_POLY_A1 * T
        + SOLID_K_POLY_A2 * T**2 + SOLID_K_POLY_A3 * T**3
    )
    k_fired = clamp(k_fired_raw, SOLID_K_MIN, SOLID_K_MAX)
    k_green = clamp(SOLID_K_SCALE * k_fired_raw, SOLID_K_MIN, SOLID_K_MAX)
    if hearth_mask is None:
        return k_green
    mask = np.asarray(hearth_mask, dtype=bool)
    if mask.shape != T.shape:
        raise ValueError("hearth_mask and Ts shapes must match")
    return np.where(mask, k_fired, k_green)


def grate_steel_cp(Tgbar):
    T_k = clamp(np.asarray(Tgbar, dtype=np.float64), T_MIN, T_MAX)
    T_c = T_k - 273.15
    cp = 1000.0 * (0.431 + 4.187e-4 * T_c)
    return np.maximum(cp, 200.0)


def grate_steel_thermal_conductivity(Tgbar):
    arr = np.asarray(Tgbar, dtype=np.float64)
    return np.full_like(arr, GRATE_STEEL_K_W_MK, dtype=np.float64)


def grate_bar_htc(Tgas, Gmag, dp_m):
    T = clamp(np.asarray(Tgas, dtype=np.float64), T_MIN, T_MAX)
    _, mu, kg, _ = gas_props(T)
    re = positive(float(Gmag) * dp_m / np.maximum(mu, SMALL))
    nu = 5.0 * np.sqrt(re)
    h = positive(kg * nu / max(dp_m, SMALL))
    return h, re, nu


def grate_layer_center_coordinates():
    dz = GRATE_THICKNESS_M / max(int(GRATE_N_LAYERS), 1)
    return -GRATE_THICKNESS_M + (np.arange(GRATE_N_LAYERS) + 0.5) * dz


def grate_porous_resistance_coefficients():
    return (
        float(max(GRATE_VISCOUS_RESISTANCE_1_M2, 0.0)),
        float(max(GRATE_INERTIAL_RESISTANCE_1_M, 0.0)),
    )


def grate_porous_drag(Gmag, Tgas):
    T = clamp(np.asarray(Tgas, dtype=np.float64), T_MIN, T_MAX)
    _, mu, _, rho = gas_props(T)
    D, C2 = grate_porous_resistance_coefficients()
    u_super = max(float(Gmag), 0.0) / np.maximum(rho, SMALL)
    u_interstitial = u_super / max(float(GRATE_POROSITY), SMALL)
    drag = (mu * D + 0.5 * rho * C2 * np.abs(u_super)) * u_super
    return positive(drag), positive(u_super), positive(u_interstitial), rho, mu


def grate_porous_pressure_drop(Gmag, Tgas_ref):
    if (not ENABLE_GRATE_POROUS_MEDIA) or (not ENABLE_GRATE_PRESSURE_DROP) or Gmag <= 0.0:
        return 0.0

    Tref = np.asarray([float(Tgas_ref)], dtype=np.float64)
    drag, _, _, _, _ = grate_porous_drag(Gmag, Tref)
    return max(float(drag[0]) * float(GRATE_THICKNESS_M), 0.0)


def solve_gas_through_grate(T_in, Tgrate, Gmag, dp_m, sgn):
    n = int(GRATE_N_LAYERS)
    Tgrate = clamp(np.asarray(Tgrate, dtype=np.float64), T_MIN, T_MAX)
    if Tgrate.size != n:
        raise ValueError(f"Tgrate size={Tgrate.size}, expected {n}")

    gas_layer = np.zeros(n, dtype=np.float64)
    q_layer = np.zeros(n, dtype=np.float64)
    h_layer = np.zeros(n, dtype=np.float64)

    if (not ENABLE_GRATE_POROUS_MEDIA) or (not ENABLE_GRATE_BAR_HEAT_TRANSFER) or Gmag <= SMALL:
        gas_layer.fill(float(T_in))
        return float(T_in), gas_layer, q_layer, h_layer

    dz = GRATE_THICKNESS_M / max(n, 1)
    area_layer = GRATE_SPECIFIC_SURFACE_AREA_M2_M3 * dz
    flow_order = np.arange(n, dtype=int) if sgn > 0 else np.arange(n - 1, -1, -1)

    Tcur = float(np.clip(T_in, T_MIN, T_MAX))
    for idx in flow_order:
        Tskeleton = float(Tgrate[idx])
        Tout = Tcur
        h_val = 0.0

        for _ in range(3):
            Tref = 0.5 * (Tcur + Tout)
            cp_ref = float(gas_props(np.asarray([Tref]))[0][0])
            h_val = float(grate_bar_htc(np.asarray([Tref]), Gmag, dp_m)[0][0])
            ntu = h_val * area_layer / max(float(Gmag) * cp_ref, SMALL)
            Tout = Tskeleton + (Tcur - Tskeleton) * np.exp(-max(ntu, 0.0))
            Tout = float(np.clip(Tout, T_MIN, T_MAX))

        cp_mean = float(gas_props(np.asarray([0.5 * (Tcur + Tout)]))[0][0])
        q_to_skeleton = float(Gmag) * float(gas_sensible_enthalpy(Tcur) - gas_sensible_enthalpy(Tout))

        gas_layer[idx] = 0.5 * (Tcur + Tout)
        q_layer[idx] = q_to_skeleton
        h_layer[idx] = h_val
        Tcur = Tout

    return float(Tcur), gas_layer, q_layer, h_layer


def solve_grate_solid_energy(T_old, q_conv_per_area, dt):
    T_old = clamp(np.asarray(T_old, dtype=np.float64), T_MIN, T_MAX)
    q_conv = np.asarray(q_conv_per_area, dtype=np.float64)
    n = T_old.size
    if n != GRATE_N_LAYERS or q_conv.size != n:
        raise ValueError("Invalid grate-layer array size.")

    dz = GRATE_THICKNESS_M / max(n, 1)
    cp = grate_steel_cp(T_old)
    solid_fraction = float(np.clip(1.0 - GRATE_POROSITY, 1.0e-6, 1.0))
    capacity = np.maximum(
        GRATE_STEEL_DENSITY_KG_M3 * cp * dz * solid_fraction,
        1.0,
    )

    if n == 1:
        T_new = T_old + max(dt, SMALL) * q_conv / capacity
        return clamp(T_new, T_MIN, T_MAX)

    k_eff = grate_steel_thermal_conductivity(T_old) * solid_fraction
    k_face = harmonic_face_values(k_eff)
    conductance = k_face / max(dz, SMALL)

    lower = np.zeros(n - 1, dtype=np.float64)
    diag = np.zeros(n, dtype=np.float64)
    upper = np.zeros(n - 1, dtype=np.float64)
    rhs = capacity / max(dt, SMALL) * T_old + q_conv

    diag[0] = capacity[0] / dt + conductance[0]
    upper[0] = -conductance[0]

    for i in range(1, n - 1):
        gw = conductance[i - 1]
        ge = conductance[i]
        lower[i - 1] = -gw
        diag[i] = capacity[i] / dt + gw + ge
        upper[i] = -ge

    lower[-1] = -conductance[-1]
    diag[-1] = capacity[-1] / dt + conductance[-1]

    return clamp(solve_tridiagonal(lower, diag, upper, rhs), T_MIN, T_MAX)


def _diffusivity_pressure_scale(p_abs):
    if p_abs is None:
        return 1.0
    p = clamp(np.asarray(p_abs, dtype=np.float64), 2.0e4, 3.0e5)
    return P_OPERATING / np.maximum(p, SMALL)


def water_diffusivity_air(T, p_abs=None):
    T = clamp(np.asarray(T, dtype=np.float64), T_MIN, T_MAX)
    return positive(2.58e-5 * np.power(T / 300.0, 1.75) * _diffusivity_pressure_scale(p_abs))


def co2_diffusivity_air(T, p_abs=None):
    T = clamp(np.asarray(T, dtype=np.float64), T_MIN, T_MAX)
    return positive(7.166e-10 * np.power(T, 1.75) * _diffusivity_pressure_scale(p_abs))


def o2_diffusivity_air(T, p_abs=None):
    T = clamp(np.asarray(T, dtype=np.float64), T_MIN, T_MAX)
    if p_abs is None:
        p = P_OPERATING
    else:
        p = clamp(np.asarray(p_abs, dtype=np.float64), 2.0e4, 3.0e5)
    return positive(MAGOX_DAVE_O2_DIFF_COEFF * np.power(T, 1.75) / np.maximum(p, SMALL))


def schotte_radiation_htc(Tg, Ts):
    if not ENABLE_SCHOTTE_RADIATION_HTC:
        return np.zeros_like(np.asarray(Tg, dtype=np.float64))
    trad = 0.5 * (clamp(Tg, T_MIN, T_MAX) + clamp(Ts, T_MIN, T_MAX))
    return positive(SCHOTTE_RAD_COEFF * trad**3 / SCHOTTE_RAD_T3_DENOM)


def selected_gas_solid_nusselt(Re, Pr, eps, model=None):
    Re = positive(np.asarray(Re, dtype=np.float64))
    Pr = positive(np.asarray(Pr, dtype=np.float64))
    eps = clamp(np.asarray(eps, dtype=np.float64), POROSITY_MIN, POROSITY_MAX)
    if model is None:
        model = GAS_SOLID_HTC_MODEL

    if model == HTC_MODEL_MODIFIED_RANZ_MARSHALL:
        return positive(2.0 + 0.6 * np.sqrt(Re / np.maximum(eps, SMALL)) * np.power(Pr, 1.0 / 3.0))

    if model == HTC_MODEL_WAKAO_FUNAZKRI:
        return positive(2.0 + 1.1 * np.power(Re, 0.6) * np.power(Pr, 1.0 / 3.0))

    if model == HTC_MODEL_ROWE_CLAXTON:
        Re_safe = np.maximum(Re, 1.0e-12)
        Cn = 4.65 * np.power(Re_safe, -0.28)
        n = (2.0 + Cn) / (3.0 * (1.0 + Cn))
        denom_A = np.maximum(1.0 - np.power(1.0 - eps, 1.0 / 3.0), 1.0e-12)
        A = 2.0 / denom_A
        B = 2.0 / np.maximum(3.0 * eps, SMALL)
        return positive(A + B * np.power(Re, n) * np.power(Pr, 2.0 / 3.0))

    if model == HTC_MODEL_GUNN:
        eps2 = eps * eps
        pr13 = np.power(Pr, 1.0 / 3.0)
        term1 = (7.0 - 10.0 * eps + 5.0 * eps2) * (1.0 + 0.7 * np.power(Re, 0.2) * pr13)
        term2 = (1.33 - 2.4 * eps + 1.2 * eps2) * np.power(Re, 0.7) * pr13
        return positive(term1 + term2)

    if model == HTC_MODEL_TAVASSOLI:
        eps2 = eps * eps
        pr13 = np.power(Pr, 1.0 / 3.0)
        term1 = (7.0 - 10.0 * eps + 5.0 * eps2) * (1.0 + 0.1 * np.power(Re, 0.2) * pr13)
        term2 = (1.33 - 2.19 * eps + 1.15 * eps2) * np.power(Re, 0.7) * pr13
        return positive(term1 + term2)

    if model == HTC_MODEL_GNIELINSKI:
        Re_eps = Re / np.maximum(eps, SMALL)
        Re_eps_safe = np.maximum(Re_eps, 1.0e-12)
        pr13 = np.power(Pr, 1.0 / 3.0)
        pr23 = np.power(Pr, 2.0 / 3.0)
        Nu_l = 0.664 * pr13 * np.power(Re_eps, 0.5)
        denom_t = 1.0 + 2.443 * np.power(Re_eps_safe, -0.1) * (pr23 - 1.0)
        denom_t = np.maximum(denom_t, 1.0e-12)
        Nu_t = 0.037 * np.power(Re_eps, 0.8) * Pr / denom_t
        Nu_sp = 2.0 + np.sqrt(Nu_l * Nu_l + Nu_t * Nu_t)
        f_eps = 1.0 + 1.5 * (1.0 - eps)
        return positive(f_eps * Nu_sp)

    raise ValueError(f"Unsupported gas-solid HTC model={model}")


def gas_solid_htc(Tg, Ts, Gmag, eps, dp_m, hearth_mask=None):
    cp, mu, kg, rho = gas_props(Tg)
    vel = Gmag / np.maximum(rho, SMALL)
    re = positive(rho * vel * dp_m / np.maximum(mu, SMALL))
    pr = positive(mu * cp / np.maximum(kg, SMALL))
    nu_product = selected_gas_solid_nusselt(
        re, pr, eps, model=GAS_SOLID_HTC_MODEL
    )
    if hearth_mask is None:
        nu = nu_product
    else:
        mask = np.asarray(hearth_mask, dtype=bool)
        if mask.shape != np.shape(nu_product):
            raise ValueError("hearth_mask shape must equal gas-solid HTC profile shape")
        if np.any(mask):
            nu_hearth = selected_gas_solid_nusselt(
                re, pr, eps, model=HEARTH_GAS_SOLID_HTC_MODEL
            )
            nu = np.where(mask, nu_hearth, nu_product)
        else:
            nu = nu_product
    hconv = kg * nu / max(dp_m, SMALL)
    return positive(hconv + schotte_radiation_htc(Tg, Ts)), re, pr, nu


def htc_model_name(model):
    names = {
        HTC_MODEL_MODIFIED_RANZ_MARSHALL: "Modified Ranz-Marshall",
        HTC_MODEL_WAKAO_FUNAZKRI: "Wakao-Funazkri",
        HTC_MODEL_ROWE_CLAXTON: "Rowe-Claxton",
        HTC_MODEL_GUNN: "Gunn",
        HTC_MODEL_TAVASSOLI: "Tavassoli",
        HTC_MODEL_GNIELINSKI: "Gnielinski",
    }
    return names.get(model, f"Unknown ({model})")


def gas_solid_htc_model_name():
    return htc_model_name(GAS_SOLID_HTC_MODEL)


def hearth_gas_solid_htc_model_name():
    return htc_model_name(HEARTH_GAS_SOLID_HTC_MODEL)


def mass_transfer_coefficient(
    Tg, Gmag, eps, dp_m, diffusivity, sh_coeff=0.6, p_abs=None, gas_y=None
):
    _, mu, _, rho = gas_props(Tg, p_abs=p_abs, gas_y=gas_y)
    vel = Gmag / np.maximum(rho, SMALL)
    re = positive(rho * vel * dp_m / np.maximum(mu, SMALL))
    sc = positive(mu / np.maximum(rho * diffusivity, SMALL))
    sh = 2.0 + sh_coeff * np.sqrt(re / np.maximum(eps, SMALL)) * np.power(sc, 1.0 / 3.0)
    km = positive(diffusivity * sh / max(dp_m, SMALL))
    return km, re, sc, sh



def fluent_porous_resistance_coefficients(eps, dp_m):
    eps_c = clamp(np.asarray(eps, dtype=np.float64), POROSITY_MIN, POROSITY_MAX)
    dp_eff = max(float(dp_m), SMALL)
    phi_dp = SPHERICITY * dp_eff
    D = 150.0 * (1.0 - eps_c) ** 2 / np.maximum(eps_c**3 * phi_dp**2, SMALL)
    C2 = 3.5 * (1.0 - eps_c) / np.maximum(eps_c**3 * phi_dp, SMALL)
    return positive(D), positive(C2)


def fluent_porous_drag(Gmag, Tg, eps, dp_m, p_abs=None, gas_y=None):
    _, mu, _, rho = gas_props(Tg,p_abs=p_abs,gas_y=gas_y)
    D, C2 = fluent_porous_resistance_coefficients(eps, dp_m)
    g = positive(np.asarray(Gmag, dtype=np.float64))
    u_mag = g / np.maximum(rho, SMALL)
    drag = (mu * D + 0.5 * rho * C2 * np.abs(u_mag)) * u_mag
    return positive(drag), positive(u_mag), rho, mu, D, C2


def orient_along_flow(values, sgn):
    arr = np.asarray(values)
    return arr if sgn > 0 else arr[::-1]


def restore_from_flow_orientation(values, sgn):
    arr = np.asarray(values)
    return arr if sgn > 0 else arr[::-1]


def cumulative_trapezoidal_integral(values, dx):
    values = np.asarray(values, dtype=np.float64)
    out = np.zeros_like(values)
    if values.size > 1:
        out[1:] = np.cumsum(0.5*(values[:-1]+values[1:])*dx)
    return out


def gas_flux_profile_from_sources(G_in, S_mass, dy, sgn):
    cumulative = cumulative_trapezoidal_integral(orient_along_flow(S_mass, sgn),dy)
    g = float(G_in)+cumulative
    if np.min(g) <= 0.0:
        raise ValueError('Gas source consumes more gas than supplied at inlet; '
                         'reduce reaction rate or examine pressure closure.')
    return restore_from_flow_orientation(g,sgn)


def _grate_mass_flux(G_profile, sgn):
    g=np.asarray(G_profile,dtype=float)
    return float(g) if g.ndim==0 else float(g[0])



def fluent_momentum_dp_integral(Gmag, Tg, eps, dp_m, dy, sgn,
                                include_convective=INCLUDE_CONVECTIVE_MOMENTUM):
    Tg_f=orient_along_flow(Tg,sgn)
    eps_f=orient_along_flow(eps,sgn)
    g=np.asarray(Gmag,dtype=float)
    g_f=(np.full(Tg_f.shape,float(g)) if g.ndim==0 else orient_along_flow(g,sgn))
    drag,u_mag,rho,_,_,_=fluent_porous_drag(g_f,Tg_f,eps_f,dp_m)
    drop=float(trapezoidal_integral(drag,dx=dy))
    if include_convective and len(Tg_f)>1:
        drop+=float((g_f[-1]**2/rho[-1])-(g_f[0]**2/rho[0]))
    return drop


def total_machine_pressure_drop(Gmag,Tg,eps,dp_m,dy,sgn,
                                include_convective=INCLUDE_CONVECTIVE_MOMENTUM):
    bed=fluent_momentum_dp_integral(Gmag,Tg,eps,dp_m,dy,sgn,
                                    include_convective=include_convective)
    grate=grate_porous_pressure_drop(_grate_mass_flux(Gmag,sgn),np.asarray(Tg)[0])
    return bed+grate




def compute_mass_flux_from_dp(dp_mbar, Tg_ref, eps_ref, dp_m, H):
    H_eff = float(H)
    dpdy = abs(dp_mbar) * 100.0 / max(H_eff, SMALL)
    _, mu, _, rho = gas_props(np.asarray([Tg_ref], dtype=np.float64))
    rho = float(rho[0])
    mu = float(mu[0])
    D, C2 = fluent_porous_resistance_coefficients(
        np.asarray([eps_ref], dtype=np.float64), dp_m
    )
    D = float(D[0])
    C2 = float(C2[0])

    a = 0.5 * rho * C2
    b = mu * D
    if a <= SMALL:
        u = dpdy / max(b, SMALL)
    else:
        disc = max(b * b + 4.0 * a * dpdy, 0.0)
        u = (-b + np.sqrt(disc)) / (2.0 * a)
    return max(rho * u, 1.0e-8)


def solve_mass_flux_from_dp_profile(
    Tg, eps, dp_m, dp_mbar, dy, H, sgn, G_init=None, tol_rel=1.0e-4, max_iter=60
):
    target = abs(dp_mbar) * 100.0
    if target <= 1.0e-9:
        return 0.0

    if G_init is None or G_init <= 0.0:
        G_guess = compute_mass_flux_from_dp(
            dp_mbar, float(np.mean(Tg)), float(np.mean(eps)), dp_m, H
        )
    else:
        G_guess = max(float(G_init), 1.0e-8)

    lo = 0.0
    hi = G_guess
    while total_machine_pressure_drop(hi, Tg, eps, dp_m, dy, sgn) < target:
        hi *= 2.0
        if hi > 1.0e4:
            raise RuntimeError("Failed to bracket mass flux for Fluent momentum equation.")

    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        dp_mid = total_machine_pressure_drop(mid, Tg, eps, dp_m, dy, sgn)
        if abs(dp_mid - target) / target < tol_rel:
            return mid
        if dp_mid < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def solve_inlet_mass_flux_with_sources(Tg,eps,dp_m,dp_mbar,dy,H,sgn,
                                      S_mass,G_init=None,tol_rel=GAS_PRESSURE_REL_TOL):
    target=abs(float(dp_mbar))*100.0
    sf=orient_along_flow(np.asarray(S_mass,dtype=float),sgn)
    cum=cumulative_trapezoidal_integral(sf,dy)
    min_in=max(1.e-7, -float(np.min(cum))+1.e-7)
    if target<=0.0:
        g=max(min_in,1.e-7)
        return g,gas_flux_profile_from_sources(g,S_mass,dy,sgn)
    guess=(float(G_init) if G_init is not None and G_init>0 else
           compute_mass_flux_from_dp(dp_mbar,float(np.mean(Tg)),float(np.mean(eps)),dp_m,H))
    def drop(g):
        profile=restore_from_flow_orientation(g+cum,sgn)
        return total_machine_pressure_drop(profile,Tg,eps,dp_m,dy,sgn)
    lo=min_in
    hi=max(lo*1.1,guess,0.05)
    for _ in range(45):
        if drop(hi)>=target:break
        hi*=2.0
    else:raise RuntimeError('Variable-mass pressure balance could not be bracketed')
    if drop(lo)>target*(1+0.01):
        raise RuntimeError('Local gas sink incompatible with pressure drop: '
                           'negative/outflow-starved inlet flux required')
    for _ in range(58):
        mid=0.5*(lo+hi)
        err=drop(mid)-target
        if abs(err)/target<tol_rel:
            return mid,gas_flux_profile_from_sources(mid,S_mass,dy,sgn)
        if err<0:lo=mid
        else:hi=mid
    mid=0.5*(lo+hi)
    return mid,gas_flux_profile_from_sources(mid,S_mass,dy,sgn)


def build_fluent_pressure_velocity_profiles(Gmag,Tg,eps,dp_m,dy,dp_mbar,sgn):
    T=np.asarray(Tg,dtype=float)
    g=np.asarray(Gmag,dtype=float)
    G=np.full(T.shape,float(g)) if g.ndim==0 else g
    T_f=orient_along_flow(T,sgn)
    eps_f=orient_along_flow(eps,sgn)
    G_f=orient_along_flow(G,sgn)
    drag_f,u_f,rho_f,_,_,_=fluent_porous_drag(G_f,T_f,eps_f,dp_m)
    cumulative=cumulative_trapezoidal_integral(drag_f,dy)
    if INCLUDE_CONVECTIVE_MOMENTUM:
        cumulative=cumulative+(G_f**2/np.maximum(rho_f,SMALL)-
                               G_f[0]**2/max(rho_f[0],SMALL))
    dp_grate=grate_porous_pressure_drop(_grate_mass_flux(G,sgn),T[0])
    bed_drop=cumulative[-1]
    outlet_ref=0.0 if sgn>0 else dp_grate
    p_f=outlet_ref+bed_drop-cumulative
    Ug=restore_from_flow_orientation(sgn*u_f,sgn)
    p_gauge=restore_from_flow_orientation(p_f,sgn)
    drag=restore_from_flow_orientation(drag_f,sgn)
    return Ug,p_gauge,drag






def water_psat_pa(T, p_abs=None):
    T = np.asarray(T, dtype=np.float64)
    t_sat = 647.0 - 5.0 * softplus_np((647.0 - T) / 5.0)
    t_sat = 273.15 + 5.0 * softplus_np((t_sat - 273.15) / 5.0)
    raw = np.exp(25.5415 - 5211.0 / t_sat)
    if p_abs is None:
        p_local = np.full_like(T, P_OPERATING, dtype=np.float64)
    else:
        p_local = clamp(np.asarray(p_abs, dtype=np.float64), 2.0e4, 3.0e5)
    cap = 0.99 * p_local
    return cap - 1000.0 * softplus_np((cap - raw) / 1000.0)


def h2o_partial_pressure_from_gas(gas_y, p_abs):
    return gas_partial_pressures(gas_y, p_abs)["H2O"]


def drying_factor_b(Y_moist):
    y_cr = 0.05
    ratio = positive(np.asarray(Y_moist, dtype=np.float64)) / y_cr
    x = ratio / np.power(1.0 + np.power(ratio, 8.0), 1.0 / 8.0)
    return 1.0 - (1.0 - x) * (1.0 - 1.796 * x + 1.0593 * x * x)


def co2_equilibrium_concentration(Ts):
    Ts = clamp(Ts, T_MIN, T_MAX)
    return positive((12.187 / Ts) * np.exp(7.35 - 5211.0 / Ts))


def limestone_kch(Ts):
    Ts = clamp(Ts, T_MIN, T_MAX)
    return positive(9.12e3 * np.exp(-40000.0 / (1.987 * Ts)))


def magnesite_kch(Ts):
    Ts = clamp(Ts, T_MIN, T_MAX)
    return positive(MGCO3_KCH_A * np.exp(-MGCO3_KCH_E_OVER_R / Ts))


def magox_knudsen_diffusivity(Ts, pore_radius=1.0e-6):
    eps_p = float(np.clip(
        MAGOX_PRODUCT_LAYER_POROSITY,
        MAGOX_PRODUCT_LAYER_POROSITY_MIN,
        MAGOX_PRODUCT_LAYER_POROSITY_MAX,
    ))
    Ts = clamp(Ts, T_MIN, T_MAX)
    return positive(
        (4.0 / 3.0)
        * np.sqrt(8.0 * R_UNIV * Ts / (PI * MW_O2))
        * (3.0 * PI * pore_radius)
        / (4.0 * (PI + 8.0) * (1.0 - eps_p) + SMALL)
    )


def magox_effective_o2_diffusivity(Tg, Ts, p_abs=None):
    eps_p = float(np.clip(
        MAGOX_PRODUCT_LAYER_POROSITY,
        MAGOX_PRODUCT_LAYER_POROSITY_MIN,
        MAGOX_PRODUCT_LAYER_POROSITY_MAX,
    ))
    dmol = o2_diffusivity_air(Tg, p_abs=p_abs)
    dk = magox_knudsen_diffusivity(Ts)
    return positive(eps_p**2 / (1.0 / np.maximum(dmol, SMALL) + 1.0 / np.maximum(dk, SMALL)))


def magox_kmag_thurlby(Ts):
    T = clamp(np.asarray(Ts, dtype=np.float64), T_MIN, T_MAX)
    Tc = T - 273.15
    low = MAGOX_THURLBY_LOW_A * T * np.exp(-MAGOX_THURLBY_LOW_E_OVER_R / T)
    high = MAGOX_THURLBY_HIGH_A * T * np.exp(-MAGOX_THURLBY_HIGH_E_OVER_R / T)
    blend = sigmoid_np((Tc - MAGOX_THURLBY_SWITCH_T_C) / 10.0)
    return positive((1.0 - blend) * low + blend * high)



def magox_kmag_tan(Tg, Sh, dp_m):
    T = clamp(np.asarray(Tg, dtype=np.float64), T_MIN, T_MAX)
    return positive(MAGOX_TAN_O2_DIFF_COEFF * np.power(T, 1.75) * positive(Sh) / max(dp_m, SMALL))


def magox_intrinsic_rate_constant(Tg, Ts, Sh, dp_m):
    if MAGOX_KINETICS_MODEL == MAGOX_KINETICS_TAN:
        return magox_kmag_tan(Tg, Sh, dp_m)
    if MAGOX_KINETICS_MODEL == MAGOX_KINETICS_THURLBY:
        return magox_kmag_thurlby(Ts)
    raise ValueError(f"Unsupported MAGOX_KINETICS_MODEL={MAGOX_KINETICS_MODEL}")

def magox_o2_equilibrium_concentration(Ts):
    if not MAGOX_USE_LITERATURE_O2_EQUILIBRIUM:
        return np.zeros_like(Ts)
    T = clamp(Ts, T_MIN, T_MAX)
    p_eq = MAGOX_O2_EQ_PRESSURE_COEFF * np.exp(MAGOX_O2_EQ_EXP_A - MAGOX_O2_EQ_EXP_B / T)
    return positive(p_eq / (R_UNIV * T))


def calculate_reaction_rates(
    Ts,
    Tg,
    solid,
    c0,
    gas_y,
    eps,
    Gmag,
    dp_m,
    dy=None,
    dt=None,
    p_abs=None,
    reactive_mask=None,
):
    del dy, dt
    rho_bulk = solid_bulk_density(solid)
    As = interfacial_area(eps, dp_m)
    if p_abs is None:
        p_abs = np.full_like(np.asarray(Tg, dtype=np.float64), P_OPERATING)
    else:
        p_abs = clamp(np.asarray(p_abs, dtype=np.float64), 2.0e4, 3.0e5)

    partial = gas_partial_pressures(gas_y, p_abs)
    concentrations = gas_molar_concentrations(gas_y, p_abs, Tg)

    c_h2o = positive(solid["H2O_L"])
    y_moist = c_h2o / np.maximum(rho_bulk, SMALL)
    driving_h2o = (
        water_psat_pa(Ts, p_abs=p_abs) / np.maximum(Ts, SMALL)
        - partial["H2O"] / np.maximum(Tg, SMALL)
    )
    d_h2o = water_diffusivity_air(Tg, p_abs=p_abs)
    kh2o, _, _, _ = mass_transfer_coefficient(
        Tg, Gmag, eps, dp_m, d_h2o, sh_coeff=0.6, p_abs=p_abs, gas_y=gas_y
    )
    coeff_h2o = As * kh2o * MW_H2O / R_UNIV
    dry_factor = drying_factor_b(y_moist) * availability(c_h2o, c0["H2O_L"])
    phase_switch = sigmoid_np(driving_h2o / 0.05)
    rate_factor = (
        (1.0 - phase_switch) * CONDENSATION_RATE_FACTOR
        + phase_switch * DRYING_RATE_FACTOR * dry_factor
    )
    r_h2o = coeff_h2o * driving_h2o * rate_factor
    if not (ENABLE_CHEMICAL_REACTIONS and ENABLE_DRYING_REACTION):
        r_h2o = np.where(r_h2o > 0.0, 0.0, r_h2o)
    if not (ENABLE_CHEMICAL_REACTIONS and ENABLE_CONDENSATION_REACTION):
        r_h2o = np.where(r_h2o < 0.0, 0.0, r_h2o)

    q_latent_total = -r_h2o * H_EVAP
    latent_partition = LATENT_TO_SOLID_CONDENSATION + (
        LATENT_TO_SOLID_DRYING - LATENT_TO_SOLID_CONDENSATION
    ) * sigmoid_np(r_h2o / 0.01)
    q_latent_solid = latent_partition * q_latent_total
    q_latent_gas = (1.0 - latent_partition) * q_latent_total

    cco2 = positive(concentrations["CO2"] / 1000.0)
    ce = co2_equilibrium_concentration(Ts)
    d_co2 = co2_diffusivity_air(Tg, p_abs=p_abs)
    km_co2, _, _, _ = mass_transfer_coefficient(
        Tg, Gmag, eps, dp_m, d_co2, sh_coeff=0.6, p_abs=p_abs, gas_y=gas_y
    )
    r0 = 0.5 * dp_m

    c_caco3 = positive(solid["CaCO3"])
    rc_ca, _ = shrinking_core_radius(r0, c_caco3, c0["CaCO3"])
    deff_ca = d_co2 * LIMESTONE_PRODUCT_LAYER_POROSITY ** LIMESTONE_PRODUCT_LAYER_EXPONENT
    kch_ca = limestone_kch(Ts)
    denom_ca = (
        r0**2 * ce / np.maximum(rc_ca**2 * kch_ca, SMALL)
        + 1.0 / np.maximum(km_co2, SMALL)
        + r0 * (r0 - rc_ca) / np.maximum(rc_ca * deff_ca, SMALL)
    )
    ca_driving = smooth_positive_np(ce - cco2, 1.0e-4)
    r_caco3 = (
        CACO3_RATE_FACTOR
        * (1000.0 * MW_CACO3)
        * As
        * ca_driving
        / np.maximum(denom_ca, SMALL)
        * availability(c_caco3, c0["CaCO3"])
    )
    if not (ENABLE_CHEMICAL_REACTIONS and ENABLE_CACO3_CALCINATION):
        r_caco3 = np.zeros_like(r_caco3)
    src_co2_ca = STOICH_CO2_FROM_CACO3 * r_caco3
    src_cao = STOICH_CAO_FROM_CACO3 * r_caco3
    q_caco3 = -DELTA_H_CACO3 * r_caco3

    c_mgco3 = positive(solid["MgCO3"])
    rc_mg, frac_mg = shrinking_core_radius(r0, c_mgco3, c0["MgCO3"])
    deff_mg = d_co2 * MAGNESITE_PRODUCT_LAYER_POROSITY ** MAGNESITE_PRODUCT_LAYER_EXPONENT
    kch_mg = magnesite_kch(Ts)
    denom_mg = (
        r0**2 / np.maximum(rc_mg**2 * kch_mg, SMALL)
        + 1.0 / np.maximum(km_co2, SMALL)
        + r0 * (r0 - rc_mg) / np.maximum(rc_mg * deff_mg, SMALL)
    )
    mg_driving = smooth_positive_np(ce - cco2, 1.0e-4)
    r_mgco3 = (
        MGCO3_RATE_FACTOR
        * (1000.0 * MW_MGCO3)
        * As
        * mg_driving
        / np.maximum(denom_mg, SMALL)
        * availability(c_mgco3, c0["MgCO3"])
    )
    if not (ENABLE_CHEMICAL_REACTIONS and ENABLE_MGCO3_CALCINATION):
        r_mgco3 = np.zeros_like(r_mgco3)
    src_co2_mg = STOICH_CO2_FROM_MGCO3 * r_mgco3
    src_mgo = STOICH_MGO_FROM_MGCO3 * r_mgco3
    q_mgco3 = -DELTA_H_MGCO3 * r_mgco3

    c_fe3o4 = positive(solid["Fe3O4"])
    rc_mag, frac_mag = shrinking_core_radius(r0, c_fe3o4, c0["Fe3O4"])
    c_o2 = positive(concentrations["O2"])
    c_o2_eq = magox_o2_equilibrium_concentration(Ts)
    d_o2 = o2_diffusivity_air(Tg, p_abs=p_abs)
    km_o2, _, _, sh_o2 = mass_transfer_coefficient(
        Tg, Gmag, eps, dp_m, d_o2, sh_coeff=0.39, p_abs=p_abs, gas_y=gas_y
    )
    deff_o2 = magox_effective_o2_diffusivity(Tg, Ts, p_abs=p_abs)
    k_react = magox_intrinsic_rate_constant(Tg, Ts, sh_o2, dp_m)
    denom_mag = (
        1.0 / np.maximum(km_o2, SMALL)
        + r0 * (r0 - rc_mag) / np.maximum(rc_mag * deff_o2, SMALL)
        + r0**2 / np.maximum(rc_mag**2 * k_react, SMALL)
    )
    oxygen_driving = smooth_positive_np(c_o2 - c_o2_eq, 0.01)

    if MAGOX_KINETICS_MODEL == MAGOX_KINETICS_TAN:
        temperature_activation = (Ts >= MAGOX_T_ON).astype(np.float64)
    elif MAGOX_KINETICS_MODEL == MAGOX_KINETICS_THURLBY:
        temperature_activation = np.ones_like(Ts, dtype=np.float64)
    else:
        raise ValueError(f"Unsupported MAGOX_KINETICS_MODEL={MAGOX_KINETICS_MODEL}")

    r_o2_mol = (
        MAGOX_RATE_FACTOR
        * As
        * oxygen_driving
        / np.maximum(denom_mag, SMALL)
        * temperature_activation
        * availability(c_fe3o4, c0["Fe3O4"])
    )

    if not (ENABLE_CHEMICAL_REACTIONS and ENABLE_MAGNETITE_OXIDATION):
        r_o2_mol = np.zeros_like(r_o2_mol)
    src_o2_mag = -MW_O2 * r_o2_mol
    src_fe3o4 = -4.0 * MW_FE3O4 * r_o2_mol
    src_fe2o3 = 6.0 * MW_FE2O3 * r_o2_mol
    q_magox = -MAGOX_DELTA_H_PER_MOL_O2 * r_o2_mol

    src_co2_total = src_co2_ca + src_co2_mg
    gas_mass_source = r_h2o + src_co2_total + src_o2_mag
    rates = {
        "R_H2O": r_h2o,
        "R_CaCO3": r_caco3,
        "R_MgCO3": r_mgco3,
        "R_O2_mol": r_o2_mol,
        "S_H2O_g": r_h2o,
        "S_CO2_g": src_co2_total,
        "S_O2_g": src_o2_mag,
        "S_gas_mass": gas_mass_source,
        "S_CaO": src_cao,
        "S_MgO": src_mgo,
        "S_Fe3O4": src_fe3o4,
        "S_Fe2O3": src_fe2o3,
        "q_gas": q_latent_gas,
        "q_solid": q_latent_solid + q_caco3 + q_mgco3 + q_magox,
        "q_latent": q_latent_total,
        "q_caco3": q_caco3,
        "q_mgco3": q_mgco3,
        "q_magox": q_magox,
        "X_CaCO3": conversion_from_inventory(c_caco3, c0["CaCO3"]),
        "X_MgCO3": 1.0 - frac_mg,
        "X_mag": 1.0 - frac_mag,
        "Sh_O2": sh_o2,
    }
    if reactive_mask is not None:
        active = np.asarray(reactive_mask, dtype=bool)
        if active.shape != np.shape(Ts):
            raise ValueError("reaction_active mask must match bed node count")
        for name in rates:
            if name.startswith(("R_", "S_", "q_")):
                rates[name] = np.where(active, rates[name], 0.0)
    return rates




def solve_tridiagonal(lower, diag, upper, rhs):
    a = np.asarray(lower, dtype=np.float64).copy()
    b = np.asarray(diag, dtype=np.float64).copy()
    c = np.asarray(upper, dtype=np.float64).copy()
    d = np.asarray(rhs, dtype=np.float64).copy()
    n = b.size
    if n == 1:
        return d / np.maximum(b, SMALL)

    for i in range(1, n):
        pivot = b[i - 1]
        if abs(pivot) < 1.0e-30:
            pivot = np.copysign(1.0e-30, pivot if pivot != 0.0 else 1.0)
        m = a[i - 1] / pivot
        b[i] -= m * c[i - 1]
        d[i] -= m * d[i - 1]

    x = np.empty(n, dtype=np.float64)
    pivot = b[-1]
    if abs(pivot) < 1.0e-30:
        pivot = np.copysign(1.0e-30, pivot if pivot != 0.0 else 1.0)
    x[-1] = d[-1] / pivot
    for i in range(n - 2, -1, -1):
        pivot = b[i]
        if abs(pivot) < 1.0e-30:
            pivot = np.copysign(1.0e-30, pivot if pivot != 0.0 else 1.0)
        x[i] = (d[i] - c[i] * x[i + 1]) / pivot
    return x


def harmonic_face_values(values):
    values = np.maximum(np.asarray(values, dtype=np.float64), SMALL)
    return 2.0 * values[:-1] * values[1:] / (values[:-1] + values[1:])


def _flow_aligned_tridiagonal_solve(diag, lower, upper, rhs, sgn):
    solved=solve_tridiagonal(lower,diag,upper,rhs)
    return restore_from_flow_orientation(solved,sgn)














def normalized_gas_composition(gas_y):
    h2o = clamp(gas_y["H2O"], 0.0, 0.999999)
    co2 = clamp(gas_y["CO2"], 0.0, 0.999999)
    o2 = clamp(gas_y["O2"], 0.0, 0.999999)
    total = h2o + co2 + o2
    scale = np.where(total > 0.999999, 0.999999 / np.maximum(total, SMALL), 1.0)
    return {
        "H2O": h2o * scale,
        "CO2": co2 * scale,
        "O2": o2 * scale,
    }


def positivity_preserving_consumption(c_old, rate, dt):
    c_old = positive(np.asarray(c_old, dtype=np.float64))
    rate = positive(np.asarray(rate, dtype=np.float64))
    effective_k = rate / np.maximum(c_old, 1.0e-20)
    consumed = c_old * (-np.expm1(-effective_k * dt))
    return np.minimum(consumed, c_old)





def copy_state(state):
    return {
        "Ts": state["Ts"].copy(),
        "Tg": state["Tg"].copy(),
        "eps": state["eps"].copy(),
        "gas": {k: v.copy() for k, v in state["gas"].items()},
        "solid": {k: v.copy() for k, v in state["solid"].items()},
        "Ug": state["Ug"].copy(),
        "p_gauge": state["p_gauge"].copy(),
        "p_abs": state["p_abs"].copy(),
        "porous_drag": state["porous_drag"].copy(),
        "Gmag": float(state["Gmag"]),
        "G_local": state["G_local"].copy(),
        "S_gas_mass": state["S_gas_mass"].copy(),
        "q_gas_enthalpy": state["q_gas_enthalpy"].copy(),
        "gas_energy_residual": float(state["gas_energy_residual"]),
        "Tgrate": state["Tgrate"].copy(),
        "Tg_grate": state["Tg_grate"].copy(),
        "Tg_machine_in": float(state["Tg_machine_in"]),
        "Tg_machine_out": float(state["Tg_machine_out"]),
        "Tg_bed_in": float(state["Tg_bed_in"]),
        "Tg_bed_out": float(state["Tg_bed_out"]),
    }


def interpolate_state(a, b, theta):
    w0 = 1.0 - theta
    return {
        "Ts": w0 * a["Ts"] + theta * b["Ts"],
        "Tg": w0 * a["Tg"] + theta * b["Tg"],
        "eps": w0 * a["eps"] + theta * b["eps"],
        "gas": {k: w0 * a["gas"][k] + theta * b["gas"][k] for k in REACTIVE_GAS_SPECIES},
        "solid": {k: w0 * a["solid"][k] + theta * b["solid"][k] for k in SOLID_COMPONENTS},
        "Ug": w0 * a["Ug"] + theta * b["Ug"],
        "p_gauge": w0 * a["p_gauge"] + theta * b["p_gauge"],
        "p_abs": w0 * a["p_abs"] + theta * b["p_abs"],
        "porous_drag": w0 * a["porous_drag"] + theta * b["porous_drag"],
        "Gmag": w0 * a["Gmag"] + theta * b["Gmag"],
        "G_local": w0 * a["G_local"] + theta * b["G_local"],
        "S_gas_mass": w0 * a["S_gas_mass"] + theta * b["S_gas_mass"],
        "q_gas_enthalpy": w0 * a["q_gas_enthalpy"] + theta * b["q_gas_enthalpy"],
        "gas_energy_residual": w0 * a["gas_energy_residual"] + theta*b["gas_energy_residual"],
        "Tgrate": w0 * a["Tgrate"] + theta * b["Tgrate"],
        "Tg_grate": w0 * a["Tg_grate"] + theta * b["Tg_grate"],
        "Tg_machine_in": w0 * a["Tg_machine_in"] + theta * b["Tg_machine_in"],
        "Tg_machine_out": w0 * a["Tg_machine_out"] + theta * b["Tg_machine_out"],
        "Tg_bed_in": w0 * a["Tg_bed_in"] + theta * b["Tg_bed_in"],
        "Tg_bed_out": w0 * a["Tg_bed_out"] + theta * b["Tg_bed_out"],
    }


SAMPLED_2D_FIELDS = (
    "Ts", "Tg", "Ug", "p_gauge", "P_abs", "porous_drag", "eps", "rho_s_bulk", "Xw_dry",
    "Y_H2O", "Y_CO2", "Y_O2", "Y_N2",
    "X_H2O", "X_CO2", "X_O2", "X_N2",
    "p_H2O", "p_CO2", "p_O2", "p_N2",
    "c_H2O_L", "c_Cr2O3", "c_Fe3O4", "c_Fe2O3", "c_Al2O3",
    "c_SiO2", "c_inert", "c_MgCO3", "c_MgO", "c_CaCO3", "c_CaO",
    "X_magnetite", "X_MgCO3", "X_CaCO3",
    "h_gs_total", "h_v_gs", "Nu_gs", "Re_gs",
    "G_local", "S_gas_mass", "q_gas_enthalpy",
)


def allocate_sample_storage(ny, nt):
    fields = {name: np.zeros((ny, nt), dtype=np.float32) for name in SAMPLED_2D_FIELDS}
    fields["Gmag"] = np.zeros(nt, dtype=np.float32)
    fields["G_in"] = np.zeros(nt,dtype=np.float32)
    fields["G_out"] = np.zeros(nt,dtype=np.float32)
    fields["gas_mass_balance_error"] = np.zeros(nt,dtype=np.float32)
    fields["gas_energy_residual_W_m2"] = np.zeros(nt,dtype=np.float32)
    fields["Tgrate"] = np.zeros((GRATE_N_LAYERS, nt), dtype=np.float32)
    fields["Tg_grate"] = np.zeros((GRATE_N_LAYERS, nt), dtype=np.float32)
    for name in ("Tg_machine_in", "Tg_machine_out", "Tg_bed_in", "Tg_bed_out"):
        fields[name] = np.zeros(nt, dtype=np.float32)
    return fields


def store_sample(fields, index, state, c0, dp_m=DP_M, hearth_mask=None):
    rho_bulk = solid_bulk_density(state["solid"])
    dry_solid = np.maximum(rho_bulk - state["solid"]["H2O_L"], SMALL)
    fields["Ts"][:, index] = state["Ts"]
    fields["Tg"][:, index] = state["Tg"]
    fields["Ug"][:, index] = state["Ug"]
    fields["p_gauge"][:, index] = state["p_gauge"]
    fields["P_abs"][:, index] = state["p_abs"]
    fields["porous_drag"][:, index] = state["porous_drag"]
    fields["eps"][:, index] = state["eps"]
    fields["rho_s_bulk"][:, index] = rho_bulk
    h_val, re_val, _, nu_val = gas_solid_htc(
        state["Tg"], state["Ts"], state["G_local"], state["eps"], dp_m,
        hearth_mask=hearth_mask,
    )
    fields["h_gs_total"][:, index] = h_val
    fields["h_v_gs"][:, index] = interfacial_area(state["eps"], dp_m) * h_val
    fields["Nu_gs"][:, index] = nu_val
    fields["Re_gs"][:, index] = re_val
    fields["Xw_dry"][:, index] = state["solid"]["H2O_L"] / dry_solid
    fields["Y_H2O"][:, index] = state["gas"]["H2O"]
    fields["Y_CO2"][:, index] = state["gas"]["CO2"]
    fields["Y_O2"][:, index] = state["gas"]["O2"]
    y_complete = complete_gas_mass_fractions(state["gas"])
    fields["Y_N2"][:, index] = y_complete["N2"]
    x_gas = gas_mole_fractions(state["gas"])
    p_part = gas_partial_pressures(state["gas"], state["p_abs"])
    for sp in ("H2O", "CO2", "O2", "N2"):
        fields[f"X_{sp}"][:, index] = x_gas[sp]
        fields[f"p_{sp}"][:, index] = p_part[sp]
    for name in SOLID_COMPONENTS:
        fields[f"c_{name}"][:, index] = state["solid"][name]
    fields["X_magnetite"][:, index] = conversion_from_inventory(
        state["solid"]["Fe3O4"], c0["Fe3O4"]
    )
    fields["X_MgCO3"][:, index] = conversion_from_inventory(
        state["solid"]["MgCO3"], c0["MgCO3"]
    )
    fields["X_CaCO3"][:, index] = conversion_from_inventory(
        state["solid"]["CaCO3"], c0["CaCO3"]
    )
    fields["Gmag"][index] = state["Gmag"]
    fields["G_local"][:,index] = state["G_local"]
    fields["S_gas_mass"][:,index] = state["S_gas_mass"]
    fields["q_gas_enthalpy"][:,index] = state["q_gas_enthalpy"]
    sgn=1 if (state["Ug"][-1]>0) else -1
    gf=orient_along_flow(state["G_local"],sgn)
    fields["G_in"][index]=gf[0]
    fields["G_out"][index]=gf[-1]
    ds=float(state.get("dy",H_BED/(len(gf)-1)))
    fields["gas_mass_balance_error"][index]=(gf[-1]-gf[0]-
        float(trapezoidal_integral(state["S_gas_mass"],dx=ds)))
    fields["gas_energy_residual_W_m2"][index]=state["gas_energy_residual"]
    fields["Tgrate"][:, index] = state["Tgrate"]
    fields["Tg_grate"][:, index] = state["Tg_grate"]
    fields["Tg_machine_in"][index] = state["Tg_machine_in"]
    fields["Tg_machine_out"][index] = state["Tg_machine_out"]
    fields["Tg_bed_in"][index] = state["Tg_bed_in"]
    fields["Tg_bed_out"][index] = state["Tg_bed_out"]


def inlet_temperature(zone, x_m=None):
    name, t0, t1, _, _, _, _ = zone
    if x_m is None:
        x_m = 0.5 * (t0 + t1) * V0
    return site_inlet_temperature(name, x_m)


def inlet_gas_for_zone(zone_name):
    values = ZONE_INLET_GAS[zone_name]
    total = values["H2O"] + values["CO2"] + values["O2"]
    if not (0.0 <= total < 1.0):
        raise ValueError(f"Invalid inlet gas mass fractions for {zone_name}: sum={total}")
    return values












def mark_zones(ax, V_mps, H, style="lines", xmax=None):
    colors = {
        "UDD": "#b3e5fc", "DDD": "#ffcdd2", "PH": "#fff59d",
        "FZ": "#f8bbd0", "AF": "#c8e6c9", "CZ-1": "#b2ebf2",
        "CZ-2": "#e6e6fa", "CZ-3": "#d1c4e9",
    }
    edges = SITE_PROCESS_ZONE_EDGES_M
    if xmax is None:
        xmax = edges[-1]
    if style == "lines":
        for edge in edges[1:-1]:
            if 0.0 < edge < xmax:
                ax.vlines(edge, 0.0, H, colors="w", linestyles=(0, (6, 4)),
                          linewidth=1.2, alpha=0.8)
    for name, x0, x1 in DISPLAY_ZONES:
        if x0 >= xmax:
            break
        x1c = min(x1, xmax)
        if style == "bands":
            ax.axvspan(x0, x1c, facecolor=colors[name], alpha=0.12, lw=0)
        text_obj = ax.text(
            0.5 * (x0 + x1c), 0.93 * H, name,
            ha="center", va="center",
            fontsize=FONT_ZONE,
            fontfamily="Times New Roman",
            color="w", weight="bold",
        )
        text_obj.set_path_effects([
            pe.Stroke(linewidth=3.0, foreground="black", alpha=0.5), pe.Normal()
        ])


def plot_field(pos, yvec, values, title, cbar_label, filename, vmin=None, vmax=None,
               style="lines", cmap="jet"):
    fig, ax = plt.subplots(figsize=(16, 6))
    image = ax.imshow(
        values,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        extent=[pos[0], pos[-1], yvec[0], yvec[-1]],
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )
    mark_zones(ax, V_MPS, yvec[-1], style=style, xmax=pos[-1])
    if float(yvec[0]) <= HEARTH_LAYER_THICKNESS_M < float(yvec[-1]):
        ax.axhline(HEARTH_LAYER_THICKNESS_M, ls=(0, (4, 3)), color="white", lw=2)
        ax.text(pos[0] + 1.0, HEARTH_LAYER_THICKNESS_M / 2,
                "HEARTH: no chemistry", ha="left", va="center",
                color="white", fontsize=10,
                path_effects=[pe.Stroke(linewidth=2.0, foreground="black"), pe.Normal()])
    cb = fig.colorbar(image, ax=ax)
    cb.set_label(cbar_label, fontsize=FONT_COLORBAR_LABEL, fontweight="bold")
    cb.ax.tick_params(labelsize=FONT_COLORBAR_TICK, width=1.5)

    ax.set_xlabel("Grate Position x (m)", fontsize=FONT_AXIS_LABEL, fontweight="bold")
    ax.set_ylabel("Bed Height y (m)", fontsize=FONT_AXIS_LABEL, fontweight="bold")
    ax.set_title(title, fontsize=FONT_TITLE, fontweight="bold", pad=12)
    ax.tick_params(axis="both", which="major", labelsize=FONT_TICK, width=1.5)

    apply_times_new_roman_bold(ax)
    apply_colorbar_times_new_roman_bold(cb)
    out = os.path.join(OUT_DIR, filename)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out)


def truncate_field_history_at_position(pos, field, xmax):
    pos = np.asarray(pos, dtype=np.float64)
    field = np.asarray(field, dtype=np.float64)
    xmax = float(np.clip(xmax, pos[0], pos[-1]))

    keep = pos <= xmax + 1.0e-12
    pos_cut = pos[keep].copy()
    field_cut = field[:, keep].copy()

    if pos_cut.size == 0:
        return np.array([xmax], dtype=np.float64), field[:, :1].copy()

    if abs(pos_cut[-1] - xmax) <= 1.0e-10:
        pos_cut[-1] = xmax
        return pos_cut, field_cut

    i1 = int(np.searchsorted(pos, xmax, side="right"))
    i1 = min(max(i1, 1), pos.size - 1)
    i0 = i1 - 1
    w = (xmax - pos[i0]) / max(pos[i1] - pos[i0], SMALL)
    endpoint = ((1.0 - w) * field[:, i0] + w * field[:, i1])[:, None]

    pos_cut = np.concatenate([pos_cut, np.array([xmax], dtype=np.float64)])
    field_cut = np.concatenate([field_cut, endpoint], axis=1)
    return pos_cut, field_cut


def interpolate_field_history_at_height(yvec, field, height_m):
    yvec = np.asarray(yvec, dtype=np.float64)
    field = np.asarray(field, dtype=np.float64)
    h = float(np.clip(height_m, yvec[0], yvec[-1]))

    if h <= yvec[0]:
        return field[0, :].copy(), h
    if h >= yvec[-1]:
        return field[-1, :].copy(), h

    i1 = int(np.searchsorted(yvec, h, side="right"))
    i0 = i1 - 1
    w = (h - yvec[i0]) / max(yvec[i1] - yvec[i0], SMALL)
    profile = (1.0 - w) * field[i0, :] + w * field[i1, :]
    return profile, h


def plot_solid_temperature_height_profiles(
    result,
    requested_heights=None,
    filename="11_Ts_different_bed_heights.png",
):
    pos = np.asarray(result["pos"], dtype=np.float64)
    yvec = np.asarray(result["yvec"], dtype=np.float64)
    Ts_c = np.asarray(result["Ts"], dtype=np.float64) - 273.15
    if requested_heights is None:
        requested_heights = [product_y(result, f) for f in SITE_PROFILE_HEIGHT_FRACTIONS]

    profiles = []
    actual_heights = []
    for requested in requested_heights:
        profile, actual = interpolate_field_history_at_height(yvec, Ts_c, requested)
        profiles.append(profile)
        actual_heights.append(actual)
        if requested > yvec[-1] + 1.0e-12:
            print(
                f"Profile height {requested:.3f} m exceeds H={yvec[-1]:.3f} m; "
                f"using bed top {actual:.3f} m."
            )

    fig, ax = plt.subplots(figsize=(12.5, 7.0))
    for profile, height in zip(profiles, actual_heights):
        label = f"{height * 100.0:.0f} cm above grate"
        if abs(height - yvec[-1]) < 1.0e-9:
            label += " (bed top)"
        ax.plot(pos, profile, linewidth=2.8, label=label)

    zone_edges_pos = cumulative_zone_times(V_MPS, zone_lengths_from_base(ZONES)) * V_MPS
    for edge in zone_edges_pos[1:-1]:
        ax.axvline(edge, linestyle=(0, (4, 4)), linewidth=1.2)

    ymax_data = max(float(np.max(profile)) for profile in profiles)
    ymax = max(1400.0, 1.08 * ymax_data)
    ax.set_ylim(0.0, ymax)
    for (name, *_), x0, x1 in zip(ZONES, zone_edges_pos[:-1], zone_edges_pos[1:]):
        ax.text(
            0.5 * (x0 + x1), 1.015, name,
            transform=ax.get_xaxis_transform(),
            ha="center", va="bottom",
            fontsize=FONT_ZONE,
            fontfamily="Times New Roman",
            fontweight="bold",
            clip_on=False,
        )

    ax.set_xlim(pos[0], pos[-1])
    ax.set_xlabel("Grate Position x (m)", fontsize=FONT_AXIS_LABEL, fontweight="bold")
    ax.set_ylabel(r"Solid temperature $T_s$ (°C)",
                  fontsize=FONT_AXIS_LABEL, fontweight="bold")
    ax.set_title(
        "Product-Pellet Temperature Profiles (100 mm Hearth Excluded)",
        fontsize=FONT_TITLE,
        fontweight="bold",
        pad=40,
    )
    ax.grid(True, linestyle=(0, (2, 3)), linewidth=0.8, alpha=0.7)
    legend = ax.legend(
        loc="upper left",
        frameon=False,
        prop={
            "family": "Times New Roman",
            "size": FONT_LEGEND,
            "weight": "bold",
        },
    )
    for legend_text in legend.get_texts():
        legend_text.set_fontfamily("Times New Roman")
        legend_text.set_fontweight("bold")

    ax.tick_params(axis="both", which="major", labelsize=FONT_TICK, width=1.5)
    apply_times_new_roman_bold(ax)

    out = os.path.join(OUT_DIR, filename)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out)

    columns = [pos]
    header = ["grate_position_m"]
    for profile, height in zip(profiles, actual_heights):
        columns.append(profile)
        header.append(f"Ts_C_at_{height:.4f}m")
    csv_path = os.path.join(OUT_DIR, "11_Ts_different_bed_heights.csv")
    np.savetxt(csv_path, np.column_stack(columns), delimiter=",",
               header=",".join(header), comments="")
    print("Saved:", csv_path)


def save_standard_outputs(result):
    os.makedirs(OUT_DIR, exist_ok=True)
    npz_path = os.path.join(OUT_DIR, "fdm_ltne_full_reactions_fluent_momentum_result.npz")
    np.savez_compressed(npz_path, **result)
    print("Saved:", npz_path)

    pos = np.asarray(result["pos"], dtype=np.float64)
    yvec = np.asarray(result["yvec"], dtype=np.float64)

    plot_field(pos, yvec, result["Ts"] - 273.15,
               "FDM Solid Temperature", "Solid temperature (°C)",
               "01_Ts_full.png")
    plot_field(pos, yvec, result["Tg"] - 273.15,
               "FDM Gas Temperature", "Gas temperature (°C)",
               "02_Tg_full.png")

    zone_edges_pos = cumulative_zone_times(V_MPS, zone_lengths_from_base(ZONES)) * V_MPS
    ph_end_position = float(zone_edges_pos[3])
    pos_moisture, xw_moisture = truncate_field_history_at_position(
        pos, result["Xw_dry"], ph_end_position
    )
    plot_field(pos_moisture, yvec, xw_moisture,
               "FDM Solid Moisture through PH Zone (Dry Basis)",
               "Xw (kg-H2O/kg-dry-solid)", "03_Xw_to_PH_end.png")

    plot_field(pos, yvec, result["c_Fe3O4"],
               "Fe3O4 Concentration", "c_Fe3O4 (kg/m³-bed)",
               "04_c_Fe3O4.png", vmin=0.0)
    plot_field(pos, yvec, result["c_CaCO3"],
               "CaCO3 Concentration", "c_CaCO3 (kg/m³-bed)",
               "05_c_CaCO3.png", vmin=0.0)
    plot_field(pos, yvec, result["c_MgCO3"],
               "MgCO3 Concentration", "c_MgCO3 (kg/m³-bed)",
               "06_c_MgCO3.png", vmin=0.0)

    plot_field(pos, yvec, result["Y_O2"],
               "Gas O2 Mass Fraction", "Y_O2 (-)",
               "07_Y_O2.png")
    plot_field(pos, yvec, result["Y_CO2"],
               "Gas CO2 Mass Fraction", "Y_CO2 (-)",
               "08_Y_CO2.png")
    plot_field(pos, yvec, result["Ug"],
               "Fluent-Form Superficial Gas Velocity",
               "Signed superficial velocity (m/s)",
               "09_Ug_fluent_momentum.png", cmap="coolwarm")
    plot_field(pos, yvec, result["p_gauge"],
               "Gas Gauge Pressure from Fluent-Form Momentum Equation",
               "Gauge pressure (Pa)",
               "10_pressure_fluent_momentum.png")
    plot_solid_temperature_height_profiles(result)


def print_final_diagnostics(result):
    print("\n===== Final diagnostics (product pellets only) =====")
    p_mask = product_mask(result)
    for key in ("Ts", "Tg", "Ug", "p_gauge", "Xw_dry", "c_Fe3O4", "c_CaCO3", "c_MgCO3", "Y_H2O", "Y_CO2", "Y_O2"):
        arr = np.asarray(result[key])[p_mask, :]
        print(f"{key:14s}: min={float(np.min(arr)):.6g}, max={float(np.max(arr)):.6g}, final_mean={float(np.mean(arr[:, -1])):.6g}")
    print(f"Gmag: min={float(np.min(result['Gmag'])):.6g}, max={float(np.max(result['Gmag'])):.6g} kg/m2/s")


import argparse
import contextlib
import csv
import json
import math
import os
import shutil
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np


DEFAULT_OUTPUT_DIR = DEFAULT_DATASET_DIR

CONDITION_NAMES = (
    "bed_height_m",
    "pellet_diameter_m",
    "bed_porosity",
    "grate_speed_m_per_min",
    "initial_H2O_L_mass_fraction",
    "initial_Fe3O4_mass_fraction",
    "initial_CaCO3_mass_fraction",
    "initial_MgCO3_mass_fraction",
)

INPUT_NAMES = (
    "x_norm",
    "eta",
    *CONDITION_NAMES,
)

PRIMARY_OUTPUT_FIELDS = (
    "Ts",
    "Tg",
    "Xw_dry",
    "Y_H2O",
    "Y_CO2",
    "Y_O2",
    "c_H2O_L",
    "c_Fe3O4",
    "c_Fe2O3",
    "c_CaCO3",
    "c_CaO",
    "c_MgCO3",
    "c_MgO",
    "Gmag",
    "Ug",
    "p_gauge",
)

PRIMARY_OUTPUT_NAMES = (
    "Ts_K",
    "Tg_K",
    "Xw_dry_kg_per_kg",
    "Y_H2O",
    "Y_CO2",
    "Y_O2",
    "c_H2O_L_kg_per_m3_bed",
    "c_Fe3O4_kg_per_m3_bed",
    "c_Fe2O3_kg_per_m3_bed",
    "c_CaCO3_kg_per_m3_bed",
    "c_CaO_kg_per_m3_bed",
    "c_MgCO3_kg_per_m3_bed",
    "c_MgO_kg_per_m3_bed",
    "Gmag_kg_per_m2_s",
    "Ug_m_per_s",
    "p_gauge_Pa",
)

COMPONENT_NAMES = (
    "Cr2O3",
    "Fe3O4",
    "Fe2O3",
    "Al2O3",
    "SiO2",
    "MgCO3",
    "MgO",
    "H2O_L",
    "inert",
    "CaCO3",
    "CaO",
)

VARIABLE_COMPONENTS = ("H2O_L", "Fe3O4", "CaCO3", "MgCO3")
REMAINDER_COMPONENTS = tuple(
    name for name in COMPONENT_NAMES if name not in VARIABLE_COMPONENTS
)

SPLIT_TO_ID = {"train": 0, "val": 1, "test": 2}
ID_TO_SPLIT = {value: key for key, value in SPLIT_TO_ID.items()}


@dataclass(frozen=True)
class ParameterRanges:
    bed_height_m: Tuple[float, float] = (0.40, 0.55)
    pellet_diameter_m: Tuple[float, float] = (0.012, 0.020)
    bed_porosity: Tuple[float, float] = (0.32, 0.44)
    grate_speed_m_per_min: Tuple[float, float] = (2.50, 4.50)
    initial_H2O_L_mass_fraction: Tuple[float, float] = (0.070, 0.120)
    initial_Fe3O4_mass_fraction: Tuple[float, float] = (0.220, 0.700)
    initial_CaCO3_mass_fraction: Tuple[float, float] = (0.003, 0.025)
    initial_MgCO3_mass_fraction: Tuple[float, float] = (0.003, 0.020)

    def as_array(self) -> np.ndarray:
        return np.asarray(
            [getattr(self, name) for name in CONDITION_NAMES],
            dtype=np.float64,
        )


@dataclass(frozen=True)
class CaseTask:
    case_id: int
    split: str
    condition: Tuple[float, ...]
    full_composition: Tuple[float, ...]
    output_dir: str
    ny: int
    n_time: int
    dt: float
    max_coupled_iter: int
    points_per_case: int
    seed: int
    save_dense: bool
    overwrite: bool


def normalized_baseline_composition() -> Dict[str, float]:
    raw = {name: float(RAW_INITIAL_MASS_FRACTION[name]) for name in COMPONENT_NAMES}
    total = float(sum(raw.values()))
    if total <= 0.0:
        raise ValueError("Baseline composition sum must be positive.")
    result = {name: raw[name] / total for name in COMPONENT_NAMES}
    result["Cr2O3"] += 1.0 - float(sum(result.values()))
    return result


def validate_range(name: str, pair: Sequence[float], *, lower_open: bool = False) -> None:
    lo, hi = map(float, pair)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        raise ValueError(f"Invalid range for {name}: {pair}")
    if lower_open and lo <= 0.0:
        raise ValueError(f"{name} must be positive: {pair}")


def validate_ranges(ranges: ParameterRanges) -> None:
    validate_range("bed_height_m", ranges.bed_height_m, lower_open=True)
    validate_range("pellet_diameter_m", ranges.pellet_diameter_m, lower_open=True)
    validate_range("bed_porosity", ranges.bed_porosity, lower_open=True)
    validate_range("grate_speed_m_per_min", ranges.grate_speed_m_per_min, lower_open=True)
    for name in CONDITION_NAMES[4:]:
        validate_range(name, getattr(ranges, name))
    eps_lo, eps_hi = ranges.bed_porosity
    if not (0.0 < eps_lo < eps_hi < 1.0):
        raise ValueError("bed_porosity range must lie strictly inside (0, 1).")

    variable_upper_sum = (
        ranges.initial_H2O_L_mass_fraction[1]
        + ranges.initial_Fe3O4_mass_fraction[1]
        + ranges.initial_CaCO3_mass_fraction[1]
        + ranges.initial_MgCO3_mass_fraction[1]
    )
    if variable_upper_sum >= 1.0:
        raise ValueError(
            "The upper bounds of H2O_L, Fe3O4, CaCO3 and MgCO3 sum to "
            f"{variable_upper_sum:.6f}, leaving no mass for the remaining components."
        )


def latin_hypercube(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    if n <= 0 or d <= 0:
        return np.empty((0, d), dtype=np.float64)
    result = np.empty((n, d), dtype=np.float64)
    for j in range(d):
        bins = (np.arange(n, dtype=np.float64) + rng.random(n)) / n
        rng.shuffle(bins)
        result[:, j] = bins
    return result


def scale_unit_samples(unit: np.ndarray, ranges: ParameterRanges) -> np.ndarray:
    bounds = ranges.as_array()
    lo = bounds[:, 0]
    hi = bounds[:, 1]
    return lo + unit * (hi - lo)


def baseline_condition(baseline: Mapping[str, float]) -> np.ndarray:
    return np.asarray(
        [
            float(H_BED),
            float(DP_M),
            float(EPS_INIT),
            float(V_MPM),
            baseline["H2O_L"],
            baseline["Fe3O4"],
            baseline["CaCO3"],
            baseline["MgCO3"],
        ],
        dtype=np.float64,
    )


def check_condition_inside_ranges(condition: np.ndarray, ranges: ParameterRanges) -> bool:
    bounds = ranges.as_array()
    return bool(np.all(condition >= bounds[:, 0]) and np.all(condition <= bounds[:, 1]))


def build_full_composition(
    condition: Sequence[float],
    baseline: Mapping[str, float],
) -> Dict[str, float]:
    condition = np.asarray(condition, dtype=np.float64)
    variable_values = {
        "H2O_L": float(condition[4]),
        "Fe3O4": float(condition[5]),
        "CaCO3": float(condition[6]),
        "MgCO3": float(condition[7]),
    }
    for name, value in variable_values.items():
        if not np.isfinite(value) or value < 0.0:
            raise ValueError(f"Invalid sampled mass fraction {name}={value}")

    variable_sum = float(sum(variable_values.values()))
    remainder = 1.0 - variable_sum
    if remainder <= 0.0:
        raise ValueError(
            f"Variable initial components sum to {variable_sum:.8f}; must be below 1."
        )

    baseline_remainder_sum = float(sum(baseline[name] for name in REMAINDER_COMPONENTS))
    if baseline_remainder_sum <= 0.0:
        raise ValueError("Baseline remainder composition sum must be positive.")

    composition = dict(variable_values)
    for name in REMAINDER_COMPONENTS:
        composition[name] = remainder * baseline[name] / baseline_remainder_sum

    composition = {name: float(composition[name]) for name in COMPONENT_NAMES}
    total = float(sum(composition.values()))
    composition["Cr2O3"] += 1.0 - total

    values = np.asarray([composition[name] for name in COMPONENT_NAMES], dtype=np.float64)
    if np.any(~np.isfinite(values)) or np.any(values < -1.0e-14):
        raise ValueError(f"Invalid full composition: {composition}")
    composition = {name: max(0.0, composition[name]) for name in COMPONENT_NAMES}
    composition["Cr2O3"] += 1.0 - float(sum(composition.values()))

    final_sum = float(sum(composition.values()))
    if abs(final_sum - 1.0) > 1.0e-12:
        raise AssertionError(f"Composition sum is not 1: {final_sum:.16g}")
    return composition


def assign_case_splits(
    n_cases: int,
    train_fraction: float,
    val_fraction: float,
    seed: int,
) -> np.ndarray:
    if n_cases < 3:
        raise ValueError("At least 3 cases are required for train/val/test splitting.")
    if not (0.0 < train_fraction < 1.0):
        raise ValueError("train_fraction must lie in (0,1).")
    if not (0.0 < val_fraction < 1.0):
        raise ValueError("val_fraction must lie in (0,1).")
    if train_fraction + val_fraction >= 1.0:
        raise ValueError("train_fraction + val_fraction must be below 1.")

    n_train = max(1, int(round(n_cases * train_fraction)))
    n_val = max(1, int(round(n_cases * val_fraction)))
    if n_train + n_val >= n_cases:
        n_val = max(1, n_cases - n_train - 1)
    n_test = n_cases - n_train - n_val
    if n_test < 1:
        n_train = max(1, n_train - 1)
        n_test = n_cases - n_train - n_val

    rng = np.random.default_rng(seed + 1837)
    order = rng.permutation(n_cases)
    split = np.full(n_cases, SPLIT_TO_ID["test"], dtype=np.int8)
    split[order[:n_train]] = SPLIT_TO_ID["train"]
    split[order[n_train:n_train + n_val]] = SPLIT_TO_ID["val"]

    if split[0] != SPLIT_TO_ID["train"]:
        train_indices = np.flatnonzero(split == SPLIT_TO_ID["train"])
        swap = int(train_indices[-1])
        old = int(split[0])
        split[0] = SPLIT_TO_ID["train"]
        split[swap] = old
    return split


def generate_conditions(
    n_cases: int,
    ranges: ParameterRanges,
    seed: int,
    include_baseline: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    baseline = normalized_baseline_composition()

    n_lhs = n_cases - 1 if include_baseline else n_cases
    lhs = scale_unit_samples(latin_hypercube(n_lhs, len(CONDITION_NAMES), rng), ranges)
    if include_baseline:
        base = baseline_condition(baseline)
        if not check_condition_inside_ranges(base, ranges):
            raise ValueError(
                "The baseline case is outside the configured sampling ranges. "
                "Adjust ranges or run with --no-baseline."
            )
        conditions = np.vstack([base, lhs])
    else:
        conditions = lhs

    compositions = np.empty((n_cases, len(COMPONENT_NAMES)), dtype=np.float64)
    for i, row in enumerate(conditions):
        composition = build_full_composition(row, baseline)
        compositions[i] = [composition[name] for name in COMPONENT_NAMES]
    sums = compositions.sum(axis=1)
    if not np.allclose(sums, 1.0, atol=1.0e-12, rtol=0.0):
        raise AssertionError("Generated full initial compositions do not sum to 1.")
    return conditions, compositions


def nearest_time_indices(pos: np.ndarray, boundaries: np.ndarray) -> np.ndarray:
    indices = [int(np.argmin(np.abs(pos - value))) for value in boundaries]
    expanded = []
    for idx in indices:
        expanded.extend([max(0, idx - 1), idx, min(pos.size - 1, idx + 1)])
    return np.unique(np.asarray(expanded, dtype=np.int64))


def normalized_gradient_score(field: np.ndarray) -> np.ndarray:
    arr = np.asarray(field, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("Gradient-score field must be two-dimensional.")
    gy, gx = np.gradient(arr)
    magnitude = np.sqrt(gx * gx + gy * gy)
    scale = float(np.percentile(magnitude, 95.0))
    if not np.isfinite(scale) or scale <= 1.0e-30:
        return np.zeros_like(magnitude)
    return np.minimum(magnitude / scale, 5.0)


def sample_grid_indices(
    result: Mapping[str, np.ndarray],
    points_per_case: int,
    zone_boundaries_m: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pos = np.asarray(result["pos"], dtype=np.float64)
    yvec = np.asarray(result["yvec"], dtype=np.float64)
    ny = yvec.size
    nt = pos.size
    pellet_rows = np.flatnonzero(yvec >= get_hearth_m(result))
    if pellet_rows.size < 2:
        raise ValueError("Too few product-pellet nodes for dataset sampling")
    valid_flat = (pellet_rows[:, None] * nt + np.arange(nt)[None, :]).reshape(-1)
    total = ny * nt
    n_target = min(int(points_per_case), valid_flat.size)
    if n_target <= 0:
        raise ValueError("points_per_case must be positive.")

    n_front = min(int(round(0.30 * n_target)), n_target)
    n_boundary = min(int(round(0.20 * n_target)), n_target - n_front)
    n_uniform = n_target - n_front - n_boundary

    selected: List[int] = []
    groups: List[int] = []

    score = np.zeros((ny, nt), dtype=np.float64)
    for name in ("Ts", "Xw_dry", "c_Fe3O4", "c_CaCO3", "c_MgCO3"):
        score += normalized_gradient_score(np.asarray(result[name]))
    flat_score = score.ravel()[valid_flat]
    probability = flat_score + 1.0e-8
    probability /= probability.sum()
    if n_front > 0:
        front = rng.choice(valid_flat, size=n_front, replace=False, p=probability)
        selected.extend(front.tolist())
        groups.extend([1] * front.size)

    boundary_candidates = set()
    time_indices = nearest_time_indices(pos, zone_boundaries_m)
    for it in time_indices:
        for iy in pellet_rows:
            boundary_candidates.add(int(iy) * nt + int(it))
    first = int(pellet_rows[0]); last = int(pellet_rows[-1])
    y_layers = np.unique(
        np.clip(np.asarray([first, first+1, first + (last-first)//4,
                            first + (last-first)//2, first + 3*(last-first)//4,
                            last-1, last]), first, last)
    )
    for iy in y_layers:
        for it in range(nt):
            boundary_candidates.add(int(iy) * nt + it)

    already = set(selected)
    candidates = np.asarray(
        sorted(boundary_candidates - already), dtype=np.int64
    )
    if candidates.size > 0 and n_boundary > 0:
        count = min(n_boundary, candidates.size)
        boundary = rng.choice(candidates, size=count, replace=False)
        selected.extend(boundary.tolist())
        groups.extend([2] * boundary.size)

    already = set(selected)
    remaining = np.setdiff1d(
        valid_flat.astype(np.int64),
        np.fromiter(already, dtype=np.int64, count=len(already)),
        assume_unique=False,
    )
    need = n_target - len(selected)
    if need > 0:
        uniform = rng.choice(remaining, size=need, replace=False)
        selected.extend(uniform.tolist())
        groups.extend([0] * uniform.size)

    indices = np.asarray(selected, dtype=np.int64)
    group = np.asarray(groups, dtype=np.int8)
    order = rng.permutation(indices.size)
    indices = indices[order]
    group = group[order]
    iy = indices // nt
    it = indices % nt
    return iy, it, group


def extract_outputs(
    result: Mapping[str, np.ndarray],
    iy: np.ndarray,
    it: np.ndarray,
) -> np.ndarray:
    columns = []
    for field in PRIMARY_OUTPUT_FIELDS:
        arr = np.asarray(result[field])
        if arr.ndim == 2:
            values = arr[iy, it]
        elif arr.ndim == 1:
            values = arr[it]
        else:
            raise ValueError(f"Unsupported output field shape {field}: {arr.shape}")
        columns.append(np.asarray(values, dtype=np.float32))
    return np.column_stack(columns).astype(np.float32, copy=False)


def zone_ids_for_positions(pos: np.ndarray, zone_edges: np.ndarray) -> np.ndarray:
    return np.clip(
        np.searchsorted(zone_edges[1:-1], pos, side="right"),
        0,
        zone_edges.size - 2,
    ).astype(np.int8)


def atomic_savez(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(temp, **arrays)
    os.replace(temp, path)


def case_file_is_valid(path: Path, points_per_case: int) -> bool:
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as data:
            return (
                data["inputs"].shape == (points_per_case, len(INPUT_NAMES))
                and data["outputs"].shape == (points_per_case, len(PRIMARY_OUTPUT_NAMES))
                and abs(float(data["component_sum"][0]) - 1.0) <= 1.0e-12
                and "solver_version" in data
                and str(data["solver_version"][0]) == SOLVER_VERSION
                and "hearth_thickness_m" in data
                and abs(float(data["hearth_thickness_m"][0]) - HEARTH_LAYER_THICKNESS_M) < 1e-10
                and float(np.min(data["inputs"][:, 1])) >= -1e-7
            )
    except Exception:
        return False


def _run_fdm_with_composition(condition: np.ndarray, composition: Dict[str, float], task: CaseTask):
    return run_fdm_full_reactions(
        H=float(condition[0]),
        V_mps=float(condition[3]) / 60.0,
        dp_m=float(condition[1]),
        eps_fixed=float(condition[2]),
        n_time=int(task.n_time),
        ny=int(task.ny),
        dt=float(task.dt),
        max_coupled_iter=int(task.max_coupled_iter),
        initial_mass_fractions=composition,
        reaction_workers=1,
    )


def run_case_task(task: CaseTask) -> Dict[str, object]:
    output_dir = Path(task.output_dir)
    case_path = output_dir / "cases" / f"case_{task.case_id:06d}.npz"
    log_path = output_dir / "logs" / f"case_{task.case_id:06d}.log"

    if not task.overwrite and case_file_is_valid(case_path, task.points_per_case):
        return {
            "case_id": task.case_id,
            "split": task.split,
            "status": "skipped",
            "case_path": str(case_path),
        }

    condition = np.asarray(task.condition, dtype=np.float64)
    composition_values = np.asarray(task.full_composition, dtype=np.float64)
    composition = {
        name: float(value)
        for name, value in zip(COMPONENT_NAMES, composition_values)
    }
    if abs(sum(composition.values()) - 1.0) > 1.0e-12:
        raise ValueError(f"Case {task.case_id}: component sum is not 1.")

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        print(f"case_id={task.case_id}, split={task.split}")
        print("condition=", dict(zip(CONDITION_NAMES, condition.tolist())))
        print("composition=", composition)
        result = _run_fdm_with_composition(condition, composition, task)

        pos = np.asarray(result["pos"], dtype=np.float64)
        yvec = np.asarray(result["yvec"], dtype=np.float64)
        times = np.asarray(result["times"], dtype=np.float64)
        zone_edges = np.asarray(SITE_PROCESS_ZONE_EDGES_M, dtype=np.float64).copy()
        zone_edges[-1] = pos[-1]

        rng = np.random.default_rng(task.seed + 104729 * task.case_id)
        iy, it, sampling_group = sample_grid_indices(
            result, task.points_per_case, zone_edges, rng
        )

        x_m = pos[it]
        y_m = yvec[iy]
        x_norm = x_m / max(float(pos[-1]), 1.0e-20)
        eta = (y_m - HEARTH_LAYER_THICKNESS_M) / max(
            float(condition[0]) - HEARTH_LAYER_THICKNESS_M, 1.0e-20
        )

        condition_tiled = np.broadcast_to(
            condition.reshape(1, -1), (iy.size, condition.size)
        )
        inputs = np.column_stack((x_norm, eta, condition_tiled)).astype(np.float32)
        outputs = extract_outputs(result, iy, it)
        zone_id = zone_ids_for_positions(x_m, zone_edges)
        case_id = np.full(iy.size, task.case_id, dtype=np.int32)
        split_id = np.full(iy.size, SPLIT_TO_ID[task.split], dtype=np.int8)

        arrays = dict(
            solver_version=np.array([SOLVER_VERSION]),
            inputs=inputs,
            outputs=outputs,
            case_id=case_id,
            split_id=split_id,
            zone_id=zone_id,
            sampling_group=sampling_group,
            x_m=x_m.astype(np.float32),
            y_m=y_m.astype(np.float32),
            time_s=times[it].astype(np.float32),
            condition=condition.astype(np.float64),
            full_composition=composition_values.astype(np.float64),
            maximum_balance_residual=np.array([np.max(result["step_diagnostics"][:,11])]),
            maximum_total_mass_residual=np.array([np.max(abs(result["step_diagnostics"][:,12]))]),
            hearth_thickness_m=np.asarray([HEARTH_LAYER_THICKNESS_M], dtype=np.float64),
            product_pellet_height_m=np.asarray([float(condition[0]) - HEARTH_LAYER_THICKNESS_M], dtype=np.float64),
            component_sum=np.asarray([composition_values.sum()], dtype=np.float64),
            input_names=np.asarray(INPUT_NAMES, dtype="U48"),
            output_names=np.asarray(PRIMARY_OUTPUT_NAMES, dtype="U64"),
            component_names=np.asarray(COMPONENT_NAMES, dtype="U16"),
        )
        if task.save_dense:
            dense = []
            for field in PRIMARY_OUTPUT_FIELDS:
                arr = np.asarray(result[field], dtype=np.float32)
                if arr.ndim == 1:
                    arr = np.broadcast_to(arr.reshape(1, -1), (yvec.size, arr.size))
                dense.append(arr)
            arrays.update(
                dense_outputs=np.stack(dense, axis=0).astype(np.float32),
                dense_pos_m=pos.astype(np.float32),
                dense_y_m=yvec.astype(np.float32),
                dense_time_s=times.astype(np.float32),
            )
        atomic_savez(case_path, **arrays)
        print("Saved:", case_path)

    return {
        "case_id": task.case_id,
        "split": task.split,
        "status": "completed",
        "case_path": str(case_path),
    }


class RunningStats:
    def __init__(self, n_features: int):
        self.count = 0
        self.sum = np.zeros(n_features, dtype=np.float64)
        self.sumsq = np.zeros(n_features, dtype=np.float64)
        self.minimum = np.full(n_features, np.inf, dtype=np.float64)
        self.maximum = np.full(n_features, -np.inf, dtype=np.float64)

    def update(self, values: np.ndarray) -> None:
        arr = np.asarray(values, dtype=np.float64)
        self.count += arr.shape[0]
        self.sum += arr.sum(axis=0)
        self.sumsq += np.square(arr).sum(axis=0)
        self.minimum = np.minimum(self.minimum, arr.min(axis=0))
        self.maximum = np.maximum(self.maximum, arr.max(axis=0))

    def as_dict(self, names: Sequence[str]) -> Dict[str, Dict[str, float]]:
        mean = self.sum / max(self.count, 1)
        variance = np.maximum(self.sumsq / max(self.count, 1) - mean * mean, 0.0)
        std = np.sqrt(variance)
        return {
            name: {
                "min": float(self.minimum[i]),
                "max": float(self.maximum[i]),
                "mean": float(mean[i]),
                "std": float(std[i]),
            }
            for i, name in enumerate(names)
        }


def aggregate_case_files(
    output_dir: Path,
    split_assignments: np.ndarray,
    shard_cases: int,
) -> Dict[str, object]:
    shard_root = output_dir / "shards"
    if shard_root.exists():
        shutil.rmtree(shard_root)
    shard_root.mkdir(parents=True, exist_ok=True)

    train_input_stats = RunningStats(len(INPUT_NAMES))
    train_output_stats = RunningStats(len(PRIMARY_OUTPUT_NAMES))
    manifest = {"train": [], "val": [], "test": []}

    for split_name, split_id in SPLIT_TO_ID.items():
        case_ids = np.flatnonzero(split_assignments == split_id)
        if case_ids.size == 0:
            continue
        split_dir = shard_root / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        for shard_index, start in enumerate(range(0, case_ids.size, shard_cases)):
            batch_ids = case_ids[start:start + shard_cases]
            arrays: Dict[str, List[np.ndarray]] = {
                "inputs": [],
                "outputs": [],
                "case_id": [],
                "split_id": [],
                "zone_id": [],
                "sampling_group": [],
                "x_m": [],
                "y_m": [],
                "time_s": [],
            }
            for case_id in batch_ids:
                case_path = output_dir / "cases" / f"case_{int(case_id):06d}.npz"
                if not case_path.is_file():
                    raise FileNotFoundError(f"Missing completed case file: {case_path}")
                with np.load(case_path, allow_pickle=False) as data:
                    for key in arrays:
                        arrays[key].append(np.asarray(data[key]))
                    if split_name == "train":
                        train_input_stats.update(data["inputs"])
                        train_output_stats.update(data["outputs"])

            merged = {key: np.concatenate(value, axis=0) for key, value in arrays.items()}
            shard_path = split_dir / f"{split_name}_shard_{shard_index:04d}.npz"
            atomic_savez(
                shard_path,
                **merged,
                input_names=np.asarray(INPUT_NAMES, dtype="U48"),
                output_names=np.asarray(PRIMARY_OUTPUT_NAMES, dtype="U64"),
            )
            manifest[split_name].append(
                {
                    "path": str(shard_path.relative_to(output_dir)),
                    "n_points": int(merged["inputs"].shape[0]),
                    "case_ids": [int(value) for value in batch_ids],
                }
            )
            print(f"Saved shard: {shard_path} ({merged['inputs'].shape[0]} points)")

    normalization = {
        "source": "training cases only",
        "inputs": train_input_stats.as_dict(INPUT_NAMES),
        "outputs": train_output_stats.as_dict(PRIMARY_OUTPUT_NAMES),
    }
    with (output_dir / "normalization.json").open("w", encoding="utf-8") as file:
        json.dump(normalization, file, ensure_ascii=False, indent=2)

    with (output_dir / "shard_manifest.json").open("w", encoding="utf-8") as file:
        json.dump(manifest, file, ensure_ascii=False, indent=2)
    return manifest


def write_conditions_table(
    output_dir: Path,
    conditions: np.ndarray,
    compositions: np.ndarray,
    split_assignments: np.ndarray,
) -> None:
    csv_path = output_dir / "conditions.csv"
    headers = (
        "case_id",
        "split",
        *CONDITION_NAMES,
        *[f"initial_{name}_mass_fraction" for name in COMPONENT_NAMES],
        "initial_component_sum",
        "initial_Xw_dry",
    )
    with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(headers)
        for case_id, (condition, composition, split_id) in enumerate(
            zip(conditions, compositions, split_assignments)
        ):
            h2o = float(composition[COMPONENT_NAMES.index("H2O_L")])
            xw_dry = h2o / max(1.0 - h2o, 1.0e-20)
            writer.writerow(
                [
                    case_id,
                    ID_TO_SPLIT[int(split_id)],
                    *condition.tolist(),
                    *composition.tolist(),
                    float(composition.sum()),
                    xw_dry,
                ]
            )

    atomic_savez(
        output_dir / "conditions.npz",
        conditions=conditions.astype(np.float64),
        full_compositions=compositions.astype(np.float64),
        component_sums=compositions.sum(axis=1).astype(np.float64),
        split_id=split_assignments.astype(np.int8),
        condition_names=np.asarray(CONDITION_NAMES, dtype="U48"),
        component_names=np.asarray(COMPONENT_NAMES, dtype="U16"),
    )


def parse_pair(values: Sequence[float], name: str) -> Tuple[float, float]:
    if len(values) != 2:
        raise argparse.ArgumentTypeError(f"{name} requires two values: MIN MAX")
    return float(values[0]), float(values[1])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Single-file full-reaction FDM multi-condition surrogate dataset generator."
    )
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--n-cases", type=int, default=256)
    parser.add_argument("--points-per-case", type=int, default=4096)
    parser.add_argument("--ny", type=int, default=120)
    parser.add_argument("--n-time", type=int, default=900)
    parser.add_argument("--dt", type=float, default=0.5)
    parser.add_argument("--max-coupled-iter", type=int, default=6)
    parser.add_argument("--workers", type=int, default=10,
                        help="独立工况并行进程数，默认10。每个进程内数值库线程设为1，避免超额占用核心")
    parser.add_argument("--shard-cases", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20260729)
    parser.add_argument("--train-fraction", type=float, default=0.80)
    parser.add_argument("--val-fraction", type=float, default=0.10)
    parser.add_argument("--save-dense", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-baseline", action="store_true")
    parser.add_argument("--smoke", action="store_true")

    parser.add_argument("--bed-height-range", nargs=2, type=float, default=(0.40, 0.55), metavar=("MIN", "MAX"))
    parser.add_argument("--pellet-diameter-mm-range", nargs=2, type=float, default=(12.0, 20.0), metavar=("MIN", "MAX"))
    parser.add_argument("--porosity-range", nargs=2, type=float, default=(0.32, 0.44), metavar=("MIN", "MAX"))
    parser.add_argument("--grate-speed-range", nargs=2, type=float, default=(2.50, 4.50), metavar=("MIN", "MAX"))
    parser.add_argument("--h2o-range", nargs=2, type=float, default=(0.070, 0.120), metavar=("MIN", "MAX"))
    parser.add_argument("--fe3o4-range", nargs=2, type=float, default=(0.220, 0.700), metavar=("MIN", "MAX"))
    parser.add_argument("--caco3-range", nargs=2, type=float, default=(0.003, 0.025), metavar=("MIN", "MAX"))
    parser.add_argument("--mgco3-range", nargs=2, type=float, default=(0.003, 0.020), metavar=("MIN", "MAX"))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output_dir = resolve_output_dir(args.output_dir)

    ranges = ParameterRanges(
        bed_height_m=parse_pair(args.bed_height_range, "bed_height_range"),
        pellet_diameter_m=tuple(value / 1000.0 for value in parse_pair(args.pellet_diameter_mm_range, "pellet_diameter_mm_range")),
        bed_porosity=parse_pair(args.porosity_range, "porosity_range"),
        grate_speed_m_per_min=parse_pair(args.grate_speed_range, "grate_speed_range"),
        initial_H2O_L_mass_fraction=parse_pair(args.h2o_range, "h2o_range"),
        initial_Fe3O4_mass_fraction=parse_pair(args.fe3o4_range, "fe3o4_range"),
        initial_CaCO3_mass_fraction=parse_pair(args.caco3_range, "caco3_range"),
        initial_MgCO3_mass_fraction=parse_pair(args.mgco3_range, "mgco3_range"),
    )
    validate_ranges(ranges)

    if args.smoke:
        args.n_cases = 3
        args.points_per_case = 128
        args.ny = 16
        args.n_time = 40
        args.dt = 5.0
        args.max_coupled_iter = 2
        args.workers = min(args.workers, args.n_cases)
        args.shard_cases = 2
        args.overwrite = True

    if args.n_cases < 3:
        raise ValueError("n_cases must be at least 3.")
    if args.points_per_case <= 0:
        raise ValueError("points_per_case must be positive.")
    if args.ny < 3 or args.n_time < 3:
        raise ValueError("ny and n_time must be at least 3.")
    if args.dt <= 0.0:
        raise ValueError("dt must be positive.")
    if args.workers < 1:
        raise ValueError("workers must be at least 1.")

    conditions, compositions = generate_conditions(
        args.n_cases,
        ranges,
        args.seed,
        include_baseline=not args.no_baseline,
    )
    if args.smoke:
        conditions = np.repeat(conditions[:1], args.n_cases, axis=0)
        compositions = np.repeat(compositions[:1], args.n_cases, axis=0)
    split_assignments = assign_case_splits(
        args.n_cases,
        args.train_fraction,
        args.val_fraction,
        args.seed,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    write_conditions_table(output_dir, conditions, compositions, split_assignments)

    metadata = {
        "dataset_version": "straight_grate_surrogate_v3_conservative",
        "fdm_solver": "embedded conservative coupled FDM v2",
        "n_cases": int(args.n_cases),
        "points_per_case": int(args.points_per_case),
        "ny": int(args.ny),
        "n_time": int(args.n_time),
        "dt_s": float(args.dt),
        "max_coupled_iter": int(args.max_coupled_iter),
        "parallel_mode": "independent_case_process_pool",
        "parallel_workers": int(min(args.workers, args.n_cases)),
        "seed": int(args.seed),
        "train_fraction": float(args.train_fraction),
        "val_fraction": float(args.val_fraction),
        "test_fraction": float(1.0 - args.train_fraction - args.val_fraction),
        "input_names": list(INPUT_NAMES),
        "output_names": list(PRIMARY_OUTPUT_NAMES),
        "component_names": list(COMPONENT_NAMES),
        "variable_components": list(VARIABLE_COMPONENTS),
        "composition_constraint": "sum(all components including H2O_L) = 1",
        "physics_consistency": {
            "gas_mass_flux_constant_across_bed": False,
            "local_pressure_momentum_equation": True,
            "gas_density_uses_operating_pressure_only": False,
            "continuous_reaction_kinetics": True,
            "c_over_dt_rate_limiter": False,
            "gas_solid_common_control_volumes": True,
            "inlet_boundary": "Danckwerts total flux",
            "dy_based_o2_supply_limiter": False,
            "positivity_time_integrator": "shared time-averaged exponential reaction extent",
        },
        "ranges": {name: list(getattr(ranges, name)) for name in CONDITION_NAMES},
        "sampling": {
            "gradient_front_fraction": 0.30,
            "boundary_interface_fraction": 0.20,
            "uniform_fraction": 0.50,
        },
    }
    with (output_dir / "metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)

    tasks = []
    for case_id in range(args.n_cases):
        split = ID_TO_SPLIT[int(split_assignments[case_id])]
        tasks.append(
            CaseTask(
                case_id=case_id,
                split=split,
                condition=tuple(float(v) for v in conditions[case_id]),
                full_composition=tuple(float(v) for v in compositions[case_id]),
                output_dir=str(output_dir),
                ny=int(args.ny),
                n_time=int(args.n_time),
                dt=float(args.dt),
                max_coupled_iter=int(args.max_coupled_iter),
                points_per_case=int(args.points_per_case),
                seed=int(args.seed),
                save_dense=bool(args.save_dense),
                overwrite=bool(args.overwrite),
            )
        )

    print("Straight-grate surrogate dataset generation")
    print("  FDM solver       : embedded in this file")
    print("  Output directory :", output_dir)
    print("  Cases            :", args.n_cases)
    print("  Points per case  :", args.points_per_case)
    print("  Parallel workers :", min(args.workers, args.n_cases), "independent processes")
    print("  Composition rule : green pellets: input composition; hearth: calcined dry products")
    print(f"  Hearth thickness  : {HEARTH_LAYER_THICKNESS_M:.3f} m; excluded from surrogate training")
    print("  Inputs           :", ", ".join(INPUT_NAMES))
    print("  Outputs          :", ", ".join(PRIMARY_OUTPUT_NAMES))

    failures = []
    if args.workers == 1:
        for index, task in enumerate(tasks, 1):
            try:
                info = run_case_task(task)
                print(
                    f"[{index:4d}/{len(tasks)}] case={task.case_id:06d} "
                    f"split={task.split:<5s} status={info['status']}"
                )
            except Exception as exc:
                failures.append((task.case_id, repr(exc), traceback.format_exc()))
                print(f"Case {task.case_id} failed: {exc}")
                break
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, args.n_cases)) as executor:
            futures = {executor.submit(run_case_task, task): task for task in tasks}
            completed = 0
            for future in as_completed(futures):
                task = futures[future]
                completed += 1
                try:
                    info = future.result()
                    print(
                        f"[{completed:4d}/{len(tasks)}] case={task.case_id:06d} "
                        f"split={task.split:<5s} status={info['status']}"
                    )
                except Exception as exc:
                    failures.append((task.case_id, repr(exc), traceback.format_exc()))
                    print(f"Case {task.case_id} failed: {exc}")

    if failures:
        failure_path = output_dir / "failures.json"
        with failure_path.open("w", encoding="utf-8") as file:
            json.dump(
                [
                    {"case_id": case_id, "error": error, "traceback": tb}
                    for case_id, error, tb in failures
                ],
                file,
                ensure_ascii=False,
                indent=2,
            )
        raise RuntimeError(
            f"{len(failures)} FDM cases failed. Details: {failure_path}"
        )

    aggregate_case_files(
        output_dir,
        split_assignments,
        shard_cases=max(1, int(args.shard_cases)),
    )
    print("\nDataset generation completed.")
    print("  Conditions :", output_dir / "conditions.csv")
    print("  Metadata   :", output_dir / "metadata.json")
    print("  Shards     :", output_dir / "shards")
    print("  Scaling    :", output_dir / "normalization.json")


def _interp_axial_field(pos, values, x_query):
    return float(np.interp(float(x_query), np.asarray(pos, dtype=np.float64),
                           np.asarray(values, dtype=np.float64)))


def _flow_zone_index_at_x(x_m):
    return int(np.clip(
        np.searchsorted(SITE_FLOW_ZONE_EDGES_M[1:-1], float(x_m), side="right"),
        0, len(ZONES) - 1,
    ))


def _flow_zone_name_at_x(x_m):
    return ZONES[_flow_zone_index_at_x(x_m)][0]


def _zone_name_at_x(x_m):
    idx = int(np.clip(
        np.searchsorted(SITE_PROCESS_ZONE_EDGES_M[1:-1], float(x_m), side="right"),
        0, len(DISPLAY_ZONES) - 1,
    ))
    return DISPLAY_ZONES[idx][0]


def _boundary_temperature_series(result):
    pos = np.asarray(result["pos"], dtype=np.float64)
    Tg_c = np.asarray(result["Tg"], dtype=np.float64) - 273.15
    top = Tg_c[-1, :]
    bottom = Tg_c[0, :]

    if "Tg_machine_in" in result and "Tg_machine_out" in result:
        inlet = np.asarray(result["Tg_machine_in"], dtype=np.float64) - 273.15
        outlet = np.asarray(result["Tg_machine_out"], dtype=np.float64) - 273.15
    else:
        inlet = np.empty_like(pos)
        outlet = np.empty_like(pos)
        for j, x in enumerate(pos):
            idx = _flow_zone_index_at_x(x)
            sgn = ZONES[idx][4]
            if sgn > 0:
                inlet[j], outlet[j] = bottom[j], top[j]
            else:
                inlet[j], outlet[j] = top[j], bottom[j]
    return pos, bottom, top, inlet, outlet


def _add_zone_guides(ax, *, labels=True):
    for edge in SITE_PROCESS_ZONE_EDGES_M[1:-1]:
        ax.axvline(edge, color="0.45", lw=0.9, ls=(0, (4, 4)), alpha=0.65)
    if labels:
        ymin, ymax = ax.get_ylim()
        ytext = ymax - 0.035 * (ymax - ymin)
        for name, x0, x1 in DISPLAY_ZONES:
            ax.text(0.5 * (x0 + x1), ytext, name, ha="center", va="top",
                    fontsize=10.5, fontweight="bold")


def plot_site_temperature_clouds(result, output_dir):
    pos = np.asarray(result["pos"], dtype=np.float64)
    y_bed = np.asarray(result["yvec"], dtype=np.float64)
    Tg_bed = np.asarray(result["Tg"], dtype=np.float64) - 273.15
    Ts_bed = np.asarray(result["Ts"], dtype=np.float64) - 273.15

    has_grate = (
        "grate_yvec" in result
        and "Tg_grate" in result
        and "Tgrate" in result
    )

    if has_grate:
        y_grate = np.asarray(result["grate_yvec"], dtype=np.float64)
        Tg_grate = np.asarray(result["Tg_grate"], dtype=np.float64) - 273.15
        Ts_grate = np.asarray(result["Tgrate"], dtype=np.float64) - 273.15

        y_all = np.concatenate([y_grate, y_bed])
        Tg_all = np.vstack([Tg_grate, Tg_bed])
        Ts_all = np.vstack([Ts_grate, Ts_bed])
        ymin = -GRATE_THICKNESS_M
    else:
        y_all = y_bed
        Tg_all = Tg_bed
        Ts_all = Ts_bed
        ymin = 0.0

    fields = [
        (Tg_all, "Gas temperature", "01_Tg_temperature_field.png"),
        (Ts_all, "Solid temperature", "02_Ts_temperature_field.png"),
    ]
    X, Y = np.meshgrid(pos, y_all)

    for data, title, filename in fields:
        fig, ax = plt.subplots(figsize=(15.5, 6.2), constrained_layout=True)
        levels = np.linspace(float(np.nanmin(data)), float(np.nanmax(data)), 48)
        if abs(levels[-1] - levels[0]) < 1.0e-12:
            levels = 40
        cf = ax.contourf(X, Y, data, levels=levels, cmap="turbo", extend="both")
        cb = fig.colorbar(cf, ax=ax, pad=0.012)
        cb.set_label("Temperature (°C)", fontsize=12, fontweight="bold")

        for edge in SITE_PROCESS_ZONE_EDGES_M[1:-1]:
            ax.axvline(edge, color="white", lw=1.0, ls=(0, (5, 4)), alpha=0.9)

        for name, x0, x1 in DISPLAY_ZONES:
            ax.text(
                0.5*(x0+x1), 0.965*H_BED, name,
                color="white", ha="center", va="top",
                fontsize=10, fontweight="bold",
                path_effects=[
                    pe.Stroke(linewidth=2.2, foreground="black"),
                    pe.Normal()
                ]
            )

        hearth_m = get_hearth_m(result)
        ax.axhline(hearth_m, color="white", lw=1.9, ls=(0, (5, 3)), zorder=5)
        ax.text(2.0, 0.50 * hearth_m, "HEARTH LAYER (100 mm; no reaction)",
                ha="left", va="center", fontsize=8.7, fontweight="bold", color="white",
                path_effects=[pe.Stroke(linewidth=2.2, foreground="black"), pe.Normal()])
        ax.text(2.0, hearth_m + 0.50 * (float(y_bed[-1]) - hearth_m),
                "PRODUCT PELLET BED", ha="left", va="center", fontsize=9.2,
                fontweight="bold", color="white",
                path_effects=[pe.Stroke(linewidth=2.2, foreground="black"), pe.Normal()])
        if has_grate:
            ax.axhline(0.0, color="black", lw=1.6)
            ax.text(
                1.2, -0.5*GRATE_THICKNESS_M, "GRATE",
                ha="left", va="center", fontsize=10,
                fontweight="bold", color="white",
                path_effects=[pe.Stroke(linewidth=2.2, foreground="black"), pe.Normal()]
            )

        ax.set_xlim(0.0, GRATE_LEN)
        ax.set_ylim(ymin, H_BED)
        ax.set_xlabel("Furnace position x (m)", fontsize=12, fontweight="bold")
        ax.set_ylabel("Vertical coordinate y (m)", fontsize=12, fontweight="bold")
        ax.set_title(
            f"FDM {title} field — product: {gas_solid_htc_model_name()}; hearth: {hearth_gas_solid_htc_model_name()}",
            fontsize=14, fontweight="bold"
        )
        path = Path(output_dir) / filename
        fig.savefig(path, dpi=260, bbox_inches="tight")
        plt.close(fig)
        print("Saved:", path)


def plot_product_only_temperature_clouds(result, output_dir):
    pos = np.asarray(result["pos"], dtype=np.float64)
    for key, title, filename in (
        ("Tg", "Gas temperature in product pellets", "02b_Tg_product_pellets_only.png"),
        ("Ts", "Solid temperature in product pellets", "02c_Ts_product_pellets_only.png"),
    ):
        yp, data = product_field(result, key)
        data = data - 273.15
        fig, ax = plt.subplots(figsize=(15.5, 5.4), constrained_layout=True)
        im = ax.imshow(data, origin="lower", aspect="auto", cmap="turbo",
                       extent=[pos[0], pos[-1], yp[0], yp[-1]], interpolation="nearest")
        cb = fig.colorbar(im, ax=ax, pad=0.012)
        cb.set_label("Temperature (°C)", fontsize=12, fontweight="bold")
        for edge in SITE_PROCESS_ZONE_EDGES_M[1:-1]:
            ax.axvline(edge, color="white", lw=1.0, ls=(0, (5, 4)), alpha=0.9)
        for name, x0, x1 in DISPLAY_ZONES:
            ax.text(0.5 * (x0 + x1), 0.97 * yp[-1], name, color="white",
                    ha="center", va="top", fontsize=10, fontweight="bold",
                    path_effects=[pe.Stroke(linewidth=2.1, foreground="black"), pe.Normal()])
        ax.set_xlim(pos[0], pos[-1]); ax.set_ylim(0, yp[-1])
        ax.set_xlabel("Furnace position x (m)", fontsize=12, fontweight="bold")
        ax.set_ylabel("Height above product-bed bottom $y_p$ (m)", fontsize=12, fontweight="bold")
        ax.set_title(title + " (100 mm hearth excluded)", fontsize=14, fontweight="bold")
        path = Path(output_dir) / filename
        fig.savefig(path, dpi=260, bbox_inches="tight")
        plt.close(fig)
        print("Saved:", path)


def plot_grate_temperature(result, output_dir):
    if "Tgrate" not in result:
        return
    pos = np.asarray(result["pos"], dtype=np.float64)
    Tgrate_c = np.asarray(result["Tgrate"], dtype=np.float64) - 273.15
    y_grate = np.asarray(result["grate_yvec"], dtype=np.float64)

    fig, ax = plt.subplots(figsize=(15.2, 6.4), constrained_layout=True)
    for i in range(Tgrate_c.shape[0]):
        ax.plot(
            pos, Tgrate_c[i], lw=2.0,
            label=f"Porous grate skeleton (y={y_grate[i]:.3f} m)"
        )

    ax.set_xlim(0.0, GRATE_LEN)
    ax.set_xlabel("Furnace position x (m)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Grate-bar temperature (°C)", fontsize=12, fontweight="bold")
    ax.set_title(
        "Porous-grate steel-skeleton temperature evolution",
        fontsize=14, fontweight="bold"
    )
    ax.grid(True, ls=(0, (2, 3)), alpha=0.45)
    ax.legend(ncol=2, frameon=False, fontsize=10)
    _add_zone_guides(ax)

    path = Path(output_dir) / "03a_Tgrate_porous_layers.png"
    fig.savefig(path, dpi=260, bbox_inches="tight")
    plt.close(fig)

    csv_path = Path(output_dir) / "03a_Tgrate_porous_layers.csv"
    header = ["x_m"] + [f"Tgrate_layer_{i+1}_C" for i in range(Tgrate_c.shape[0])]
    np.savetxt(
        csv_path,
        np.column_stack([pos, *[Tgrate_c[i] for i in range(Tgrate_c.shape[0])]]),
        delimiter=",",
        header=",".join(header),
        comments="",
    )
    print("Saved:", path)
    print("Saved:", csv_path)


def plot_site_five_height_solid_temperature(result, output_dir):
    pos = np.asarray(result["pos"], dtype=np.float64)
    y = np.asarray(result["yvec"], dtype=np.float64)
    Ts_c = np.asarray(result["Ts"], dtype=np.float64) - 273.15
    fractions = np.asarray(SITE_TEMPERATURE_PROFILE_HEIGHT_FRACTIONS, dtype=np.float64)
    heights = np.asarray([product_y(result, frac) for frac in fractions])

    fig, ax = plt.subplots(figsize=(15.2, 6.8), constrained_layout=True)
    columns = [pos]
    header = ["x_m"]
    for frac, h in zip(fractions, heights):
        profile, actual_h = interpolate_field_history_at_height(y, Ts_c, h)
        ax.plot(pos, profile, lw=2.2, label=fr"$\eta_p={frac:.1f}$ (y={actual_h:.3f} m)")
        columns.append(profile)
        header.append(f"Ts_C_pellet_eta_{frac:.1f}")

    ax.set_xlim(0.0, GRATE_LEN)
    ax.set_xlabel("Furnace position x (m)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Solid temperature (°C)", fontsize=12, fontweight="bold")
    ax.set_title("Product-pellet solid temperatures (100 mm hearth excluded)",
                 fontsize=14, fontweight="bold")
    ax.grid(True, ls=(0, (2, 3)), alpha=0.45)
    ax.legend(ncol=3, frameon=False, fontsize=10.5)
    _add_zone_guides(ax)
    path = Path(output_dir) / "03_Ts_five_bed_heights.png"
    fig.savefig(path, dpi=260, bbox_inches="tight")
    plt.close(fig)
    csv_path = Path(output_dir) / "03_Ts_five_bed_heights.csv"
    np.savetxt(csv_path, np.column_stack(columns), delimiter=",",
               header=",".join(header), comments="")
    print("Saved:", path)
    print("Saved:", csv_path)





CHEMICAL_OUTPUT_DIRNAME = "chem_fields"
CHEMICAL_GROUP_DIRS = {
    "gas": "gas",
    "solid": "solid",
    "progress": "progress",
}


def _chemical_group_dir(output_dir, spec):
    root = Path(output_dir) / CHEMICAL_OUTPUT_DIRNAME
    group_name = CHEMICAL_GROUP_DIRS.get(spec.get("group", "misc"), str(spec.get("group", "misc")))
    group_dir = root / group_name
    group_dir.mkdir(parents=True, exist_ok=True)
    return group_dir


def _ensure_parent_dir(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


CHEMICAL_FIELD_SPECS = (
    {
        "key": "Y_H2O",
        "group": "gas",
        "title": "Gas H2O Mass-Fraction Field",
        "cbar_label": r"$Y_{H_2O}$ (-)",
        "profile_ylabel": r"$Y_{H_2O}$ (-)",
        "basename": "01_Y_H2O",
        "vmin": 0.0,
        "vmax": None,
    },
    {
        "key": "Y_CO2",
        "group": "gas",
        "title": "Gas CO2 Mass-Fraction Field",
        "cbar_label": r"$Y_{CO_2}$ (-)",
        "profile_ylabel": r"$Y_{CO_2}$ (-)",
        "basename": "02_Y_CO2",
        "vmin": 0.0,
        "vmax": None,
    },
    {
        "key": "Y_O2",
        "group": "gas",
        "title": "Gas O2 Mass-Fraction Field",
        "cbar_label": r"$Y_{O_2}$ (-)",
        "profile_ylabel": r"$Y_{O_2}$ (-)",
        "basename": "03_Y_O2",
        "vmin": 0.0,
        "vmax": None,
    },
    {
        "key": "Y_N2",
        "group": "gas",
        "title": "Gas N2 Mass-Fraction Field",
        "cbar_label": r"$Y_{N_2}$ (-)",
        "profile_ylabel": r"$Y_{N_2}$ (-)",
        "basename": "04_Y_N2",
        "vmin": 0.0,
        "vmax": None,
    },

    {
        "key": "c_H2O_L",
        "group": "solid",
        "title": "Liquid H2O Inventory Field",
        "cbar_label": r"$c_{H_2O(l)}$ (kg m$^{-3}$-bed)",
        "profile_ylabel": r"$c_{H_2O(l)}$ (kg m$^{-3}$-bed)",
        "basename": "05_c_H2O_L",
        "vmin": 0.0,
        "vmax": None,
    },
    {
        "key": "c_Cr2O3",
        "group": "solid",
        "title": "Cr2O3 Inventory Field",
        "cbar_label": r"$c_{Cr_2O_3}$ (kg m$^{-3}$-bed)",
        "profile_ylabel": r"$c_{Cr_2O_3}$ (kg m$^{-3}$-bed)",
        "basename": "06_c_Cr2O3",
        "vmin": 0.0,
        "vmax": None,
    },
    {
        "key": "c_Fe3O4",
        "group": "solid",
        "title": "Fe3O4 Inventory Field",
        "cbar_label": r"$c_{Fe_3O_4}$ (kg m$^{-3}$-bed)",
        "profile_ylabel": r"$c_{Fe_3O_4}$ (kg m$^{-3}$-bed)",
        "basename": "07_c_Fe3O4",
        "vmin": 0.0,
        "vmax": None,
    },
    {
        "key": "c_Fe2O3",
        "group": "solid",
        "title": "Fe2O3 Inventory Field",
        "cbar_label": r"$c_{Fe_2O_3}$ (kg m$^{-3}$-bed)",
        "profile_ylabel": r"$c_{Fe_2O_3}$ (kg m$^{-3}$-bed)",
        "basename": "08_c_Fe2O3",
        "vmin": 0.0,
        "vmax": None,
    },
    {
        "key": "c_Al2O3",
        "group": "solid",
        "title": "Al2O3 Inventory Field",
        "cbar_label": r"$c_{Al_2O_3}$ (kg m$^{-3}$-bed)",
        "profile_ylabel": r"$c_{Al_2O_3}$ (kg m$^{-3}$-bed)",
        "basename": "09_c_Al2O3",
        "vmin": 0.0,
        "vmax": None,
    },
    {
        "key": "c_SiO2",
        "group": "solid",
        "title": "SiO2 Inventory Field",
        "cbar_label": r"$c_{SiO_2}$ (kg m$^{-3}$-bed)",
        "profile_ylabel": r"$c_{SiO_2}$ (kg m$^{-3}$-bed)",
        "basename": "10_c_SiO2",
        "vmin": 0.0,
        "vmax": None,
    },
    {
        "key": "c_inert",
        "group": "solid",
        "title": "Inert-Solid Inventory Field",
        "cbar_label": r"$c_{inert}$ (kg m$^{-3}$-bed)",
        "profile_ylabel": r"$c_{inert}$ (kg m$^{-3}$-bed)",
        "basename": "11_c_inert",
        "vmin": 0.0,
        "vmax": None,
    },
    {
        "key": "c_MgCO3",
        "group": "solid",
        "title": "MgCO3 Inventory Field",
        "cbar_label": r"$c_{MgCO_3}$ (kg m$^{-3}$-bed)",
        "profile_ylabel": r"$c_{MgCO_3}$ (kg m$^{-3}$-bed)",
        "basename": "12_c_MgCO3",
        "vmin": 0.0,
        "vmax": None,
    },
    {
        "key": "c_MgO",
        "group": "solid",
        "title": "MgO Inventory Field",
        "cbar_label": r"$c_{MgO}$ (kg m$^{-3}$-bed)",
        "profile_ylabel": r"$c_{MgO}$ (kg m$^{-3}$-bed)",
        "basename": "13_c_MgO",
        "vmin": 0.0,
        "vmax": None,
    },
    {
        "key": "c_CaCO3",
        "group": "solid",
        "title": "CaCO3 Inventory Field",
        "cbar_label": r"$c_{CaCO_3}$ (kg m$^{-3}$-bed)",
        "profile_ylabel": r"$c_{CaCO_3}$ (kg m$^{-3}$-bed)",
        "basename": "14_c_CaCO3",
        "vmin": 0.0,
        "vmax": None,
    },
    {
        "key": "c_CaO",
        "group": "solid",
        "title": "CaO Inventory Field",
        "cbar_label": r"$c_{CaO}$ (kg m$^{-3}$-bed)",
        "profile_ylabel": r"$c_{CaO}$ (kg m$^{-3}$-bed)",
        "basename": "15_c_CaO",
        "vmin": 0.0,
        "vmax": None,
    },

    {
        "key": "Xw_dry",
        "group": "progress",
        "title": "Solid Moisture Field on Dry Basis",
        "cbar_label": r"$X_w$ (kg-H$_2$O kg$^{-1}$-dry-solid)",
        "profile_ylabel": r"$X_w$ (kg-H$_2$O kg$^{-1}$-dry-solid)",
        "basename": "16_Xw_dry",
        "vmin": 0.0,
        "vmax": None,
    },
    {
        "key": "X_magnetite",
        "group": "progress",
        "title": "Magnetite Conversion Field",
        "cbar_label": r"$X_{Fe_3O_4}$ (-)",
        "profile_ylabel": r"$X_{Fe_3O_4}$ (-)",
        "basename": "17_X_magnetite",
        "vmin": 0.0,
        "vmax": 1.0,
    },
    {
        "key": "X_CaCO3",
        "group": "progress",
        "title": "CaCO3 Conversion Field",
        "cbar_label": r"$X_{CaCO_3}$ (-)",
        "profile_ylabel": r"$X_{CaCO_3}$ (-)",
        "basename": "18_X_CaCO3",
        "vmin": 0.0,
        "vmax": 1.0,
    },
    {
        "key": "X_MgCO3",
        "group": "progress",
        "title": "MgCO3 Conversion Field",
        "cbar_label": r"$X_{MgCO_3}$ (-)",
        "profile_ylabel": r"$X_{MgCO_3}$ (-)",
        "basename": "19_X_MgCO3",
        "vmin": 0.0,
        "vmax": 1.0,
    },
)


def _finite_min_max(data):
    arr = np.asarray(data, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return 0.0, 1.0
    return float(np.min(finite)), float(np.max(finite))


def _chemical_plot_limits(data, spec):
    data_min, data_max = _finite_min_max(data)
    vmin = spec.get("vmin", None)
    vmax = spec.get("vmax", None)

    if vmin is None:
        vmin = data_min
    if vmax is None:
        vmax = data_max

    vmin = float(vmin)
    vmax = float(vmax)

    if not np.isfinite(vmin):
        vmin = data_min if np.isfinite(data_min) else 0.0
    if not np.isfinite(vmax):
        vmax = data_max if np.isfinite(data_max) else 1.0

    return vmin, vmax


def _style_chemical_colorbar(cb):
    cb.ax.tick_params(labelsize=11, width=1.2)
    try:
        cb.formatter.set_powerlimits((-3, 3))
        cb.update_ticks()
    except Exception:
        pass


def plot_site_single_chemical_field(result, output_dir, spec):
    key = spec["key"]
    if key not in result:
        print(f"Skip chemical field {key}: not found in result")
        return None

    pos = np.asarray(result["pos"], dtype=np.float64)
    y = np.asarray(result["yvec"], dtype=np.float64)
    data = np.asarray(result[key], dtype=np.float64)

    if data.shape != (y.size, pos.size):
        raise ValueError(
            f"Chemical field {key} has shape {data.shape}, "
            f"expected {(y.size, pos.size)}."
        )

    group_dir = _chemical_group_dir(output_dir, spec)

    y_p, data = product_field(result, key)
    vmin, vmax = _chemical_plot_limits(data, spec)

    fig, ax = plt.subplots(figsize=(15.5, 6.2), constrained_layout=True)
    image = ax.imshow(
        data,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        extent=[float(pos[0]), float(pos[-1]), float(y_p[0]), float(y_p[-1])],
        cmap="turbo",
        vmin=vmin,
        vmax=vmax,
    )
    cb = fig.colorbar(image, ax=ax, pad=0.012)
    cb.set_label(spec["cbar_label"], fontsize=12, fontweight="bold")
    _style_chemical_colorbar(cb)

    for edge in SITE_PROCESS_ZONE_EDGES_M[1:-1]:
        if pos[0] < edge < pos[-1]:
            ax.axvline(edge, color="white", lw=1.0, ls=(0, (5, 4)), alpha=0.9)

    for name, x0, x1 in DISPLAY_ZONES:
        if x0 >= pos[-1]:
            break
        x1c = min(float(x1), float(pos[-1]))
        ax.text(
            0.5 * (float(x0) + x1c),
            0.965 * float(y_p[-1]),
            name,
            color="white",
            ha="center",
            va="top",
            fontsize=10,
            fontweight="bold",
            path_effects=[
                pe.Stroke(linewidth=2.2, foreground="black"),
                pe.Normal(),
            ],
        )

    data_min, data_max = _finite_min_max(data)
    ax.set_xlim(float(pos[0]), float(pos[-1]))
    ax.set_ylim(0.0, float(y_p[-1]))
    ax.set_xlabel("Furnace position x (m)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Product-bed height $y_p$ (m)", fontsize=12, fontweight="bold")
    ax.set_title(spec["title"] + " — product pellets only", fontsize=14, fontweight="bold")

    ax.text(
        0.995,
        0.015,
        f"min={data_min:.6g}, max={data_max:.6g}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9.5,
        fontweight="bold",
        color="white",
        path_effects=[pe.Stroke(linewidth=2.0, foreground="black"), pe.Normal()],
    )

    path = _ensure_parent_dir(group_dir / f"{spec['basename']}_field.png")
    fig.savefig(path, dpi=260, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", path)
    return path


def plot_site_single_chemical_height_profiles(result, output_dir, spec):
    key = spec["key"]
    if key not in result:
        print(f"Skip chemical profiles {key}: not found in result")
        return None, None

    pos = np.asarray(result["pos"], dtype=np.float64)
    y = np.asarray(result["yvec"], dtype=np.float64)
    field = np.asarray(result[key], dtype=np.float64)

    if field.shape != (y.size, pos.size):
        raise ValueError(
            f"Chemical field {key} has shape {field.shape}, "
            f"expected {(y.size, pos.size)}."
        )

    group_dir = _chemical_group_dir(output_dir, spec)

    fractions = np.asarray(SITE_PROFILE_HEIGHT_FRACTIONS, dtype=np.float64)
    heights = np.asarray([product_y(result, frac) for frac in fractions])

    fig, ax = plt.subplots(figsize=(15.2, 6.8), constrained_layout=True)
    columns = [pos]
    header = ["x_m"]

    for frac, h in zip(fractions, heights):
        profile, actual_h = interpolate_field_history_at_height(y, field, h)
        ax.plot(
            pos,
            profile,
            lw=2.2,
            label=fr"$\eta_p={frac:.1f}$ (y={actual_h:.3f} m)",
        )
        columns.append(profile)
        header.append(f"{key}_pellet_eta_{frac:.1f}")

    ax.set_xlim(float(pos[0]), float(pos[-1]))
    ax.set_xlabel("Furnace position x (m)", fontsize=12, fontweight="bold")
    ax.set_ylabel(spec["profile_ylabel"], fontsize=12, fontweight="bold")
    ax.set_title(
        f"{spec['title']} at Five Product-Pellet Heights",
        fontsize=14,
        fontweight="bold",
    )
    ax.grid(True, ls=(0, (2, 3)), alpha=0.45)
    ax.legend(ncol=3, frameon=False, fontsize=10.5)
    _add_zone_guides(ax)

    path_png = _ensure_parent_dir(group_dir / f"{spec['basename']}_profiles.png")
    fig.savefig(path_png, dpi=260, bbox_inches="tight")
    plt.close(fig)

    path_csv = _ensure_parent_dir(group_dir / f"{spec['basename']}_profiles.csv")
    np.savetxt(
        path_csv,
        np.column_stack(columns),
        delimiter=",",
        header=",".join(header),
        comments="",
    )

    print("Saved:", path_png)
    print("Saved:", path_csv)
    return path_png, path_csv


def save_chemical_field_summary(result, output_dir):
    root = Path(output_dir) / CHEMICAL_OUTPUT_DIRNAME
    root.mkdir(parents=True, exist_ok=True)
    path = root / "00_chemical_field_summary.csv"

    rows = []
    for spec in CHEMICAL_FIELD_SPECS:
        key = spec["key"]
        if key not in result:
            continue
        _, data = product_field(result, key)
        data_min, data_max = _finite_min_max(data)
        rows.append((
            spec["group"],
            key,
            data_min,
            data_max,
            float(np.nanmean(data[:, 0])),
            float(np.nanmean(data[:, -1])),
        ))

    import csv
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "group",
            "field",
            "global_min",
            "global_max",
            "product_pellet_height_mean_at_x0",
            "product_pellet_height_mean_at_x_end",
        ])
        w.writerows(rows)

    print("Saved:", path)
    return path


def plot_site_all_chemical_components(result, output_dir):
    root = Path(output_dir) / CHEMICAL_OUTPUT_DIRNAME

    print("\nGenerating chemical-component physical fields ...")
    for spec in CHEMICAL_FIELD_SPECS:
        plot_site_single_chemical_field(result, output_dir, spec)
        plot_site_single_chemical_height_profiles(result, output_dir, spec)

    save_chemical_field_summary(result, output_dir)
    print("Chemical-component outputs saved under:", root)


def build_site_te_comparison(result):
    pos, bottom, top, inlet, outlet = _boundary_temperature_series(result)
    rows = []

    for zone_name in ("DDD", "PH", "FZ", "AF"):
        xp, tp = SITE_TEMP_C[zone_name]
        for x, plant in zip(xp, tp):
            pred = _interp_axial_field(pos, inlet, x)
            source_tag = AF_UPPER_HOOD_SOURCE_TAG if zone_name == "AF" else ""
            rows.append((
                f"BC-{zone_name}@{float(x):.2f}",
                "Upper hood", "AF" if zone_name == "AF" else zone_name,
                float(x), float(x), source_tag,
                float(plant), pred, pred - float(plant), "boundary_input"
            ))

    for label, plant_x, model_x, plant, tag in SITE_UPPER_HOOD_VALIDATION:
        zone = _zone_name_at_x(model_x)
        pred = _interp_axial_field(pos, outlet, model_x)
        role = "coupled_boundary_check" if label == "UH15" else "validation_output"
        rows.append((
            label, "Upper hood", zone, float(plant_x), float(model_x), tag,
            float(plant), pred, pred - float(plant), role
        ))

    for x, plant in SITE_ALL_WINDBOX_T_C.items():
        zone = _zone_name_at_x(x)
        wb_no = SITE_WINDBOX_NUMBER_BY_X[float(x)]
        if wb_no <= 2:
            pred = _interp_axial_field(pos, inlet, x)
            role = "boundary_input"
        else:
            pred = _interp_axial_field(pos, outlet, x)
            role = "validation_output"
        rows.append((
            f"WB{wb_no}", f"Windbox {wb_no}", zone, float(x), float(x),
            f"RH_101{wb_no:02d}_TE" if wb_no <= 14 else "",
            float(plant), pred, pred - float(plant), role
        ))

    dtype = [
        ("point_label", "U24"), ("measurement", "U32"), ("zone", "U12"),
        ("plant_x_m", "f8"), ("model_x_m", "f8"), ("source_tag", "U64"),
        ("plant_C", "f8"), ("fdm_C", "f8"), ("difference_C", "f8"),
        ("role", "U24")
    ]
    return np.asarray(rows, dtype=dtype)


def plot_site_te_comparison(result, output_dir):
    table = build_site_te_comparison(result)
    fig, ax = plt.subplots(figsize=(16.5, 7.2), constrained_layout=True)

    roles = table["role"].astype(str)
    input_mask = roles == "boundary_input"
    output_mask = roles == "validation_output"
    coupled_mask = roles == "coupled_boundary_check"

    ax.scatter(
        table["plant_x_m"][input_mask], table["plant_C"][input_mask],
        s=48, marker="x", label="Plant inlet TE (boundary condition)", zorder=6
    )
    ax.scatter(
        table["plant_x_m"][input_mask], table["fdm_C"][input_mask],
        s=48, marker="+", label="FDM prescribed inlet", zorder=7
    )

    ax.scatter(
        table["plant_x_m"][output_mask], table["plant_C"][output_mask],
        s=54, marker="o", label="Plant outlet TE (validation)", zorder=6
    )
    ax.scatter(
        table["plant_x_m"][output_mask], table["fdm_C"][output_mask],
        s=50, marker="s", label="FDM predicted outlet", zorder=7
    )

    ax.scatter(
        table["plant_x_m"][coupled_mask], table["plant_C"][coupled_mask],
        s=64, marker="D", facecolors="none", linewidths=1.5,
        label="Plant TE (coupled BC/output check)", zorder=7
    )
    ax.scatter(
        table["plant_x_m"][coupled_mask], table["fdm_C"][coupled_mask],
        s=54, marker="P", label="FDM coupled-check outlet", zorder=8
    )

    pos, _, _, inlet, outlet = _boundary_temperature_series(result)
    ax.plot(pos, inlet, lw=1.5, ls="--", alpha=0.70,
            label="Prescribed gas-inlet temperature profile")
    ax.plot(pos, outlet, lw=1.8, alpha=0.88,
            label="FDM predicted gas-outlet temperature profile")

    for row in table[output_mask]:
        ax.annotate(
            str(row["point_label"]),
            (float(row["plant_x_m"]), float(row["plant_C"])),
            xytext=(0, 7), textcoords="offset points",
            ha="center", va="bottom", fontsize=7.8, rotation=35
        )

    ax.set_xlim(0.0, GRATE_LEN)
    ax.set_xlabel("Furnace position x (m)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Gas temperature (°C)", fontsize=12, fontweight="bold")
    ax.set_title(
        "FDM gas-inlet boundary and complete outlet-TE validation",
        fontsize=14, fontweight="bold"
    )
    ax.grid(True, ls=(0, (2, 3)), alpha=0.4)
    ax.legend(ncol=2, frameon=False, fontsize=9.0)
    _add_zone_guides(ax)
    ax.text(
        0.012, 0.025,
        "Independent outlet validation = UDD upper hood + windboxes 3–14 + upper hood 15–22.",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=9.0
    )

    path = Path(output_dir) / "04_site_TE_vs_FDM.png"
    fig.savefig(path, dpi=260, bbox_inches="tight")
    plt.close(fig)

    csv_path = Path(output_dir) / "04_site_TE_vs_FDM.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        import csv
        w = csv.writer(f)
        w.writerow(list(table.dtype.names))
        for row in table:
            w.writerow([
                row[name].item() if hasattr(row[name], "item") else row[name]
                for name in table.dtype.names
            ])
    print("Saved:", path)
    print("Saved:", csv_path)
    return table


def _validation_metrics(plant, pred):
    plant = np.asarray(plant, dtype=float)
    pred = np.asarray(pred, dtype=float)
    err = pred - plant
    bias = float(np.mean(err)) if err.size else float("nan")
    mae = float(np.mean(np.abs(err))) if err.size else float("nan")
    rmse = float(np.sqrt(np.mean(err**2))) if err.size else float("nan")
    denom = float(np.sum((plant - np.mean(plant)) ** 2)) if err.size else 0.0
    r2 = float(1.0 - np.sum(err**2) / denom) if denom > 0.0 else float("nan")
    return bias, mae, rmse, r2



def _interp_axial_column(pos, field_2d, x_query):
    pos = np.asarray(pos, dtype=np.float64)
    field = np.asarray(field_2d, dtype=np.float64)
    xq = float(x_query)

    if field.ndim != 2 or field.shape[1] != pos.size:
        raise ValueError(
            f"field_2d shape={field.shape} is incompatible with pos size={pos.size}."
        )
    if xq <= pos[0]:
        return field[:, 0].copy()
    if xq >= pos[-1]:
        return field[:, -1].copy()

    j1 = int(np.searchsorted(pos, xq, side="right"))
    j0 = j1 - 1
    dx = pos[j1] - pos[j0]
    theta = 0.0 if abs(dx) <= SMALL else (xq - pos[j0]) / dx
    return (1.0 - theta) * field[:, j0] + theta * field[:, j1]


def _flow_sign_at_x(x_m):
    idx = _flow_zone_index_at_x(x_m)
    return int(ZONES[idx][4])


def build_site_pressure_drop_comparison(result):
    pos=np.asarray(result['pos']);p=np.asarray(result['p_gauge'])
    diag=np.asarray(result['step_diagnostics']);rows=[]
    for no,(x,raw) in enumerate(zip(SITE_DP_X_M,SITE_DP_MBAR),1):
        sgn=_flow_sign_at_x(x); applied=site_bed_dp_mbar(x)*100
        col=_interp_axial_column(pos,p,x)
        bed=float(abs(col[-1]-col[0]))
        err=float(np.interp(x,diag[:,0],diag[:,13]))
        total=applied+err;grate=total-bed
        rows.append((no,f'WB{no}',_zone_name_at_x(x),x,sgn,site_dp_scale_factor(x),raw,raw*100,
          applied/100,applied,bed/100,grate/100,total/100,total,err/100,err,
          _interp_axial_field(pos,result['Gmag'],x)))
    names=['windbox','point_label','zone','x_m','flow_sign','dp_scale_factor',
        'site_raw_total_dp_mbar','site_raw_total_dp_Pa','applied_total_dp_mbar','applied_total_dp_Pa',
        'fdm_bed_dp_mbar','fdm_grate_dp_mbar','fdm_total_dp_mbar','fdm_total_dp_Pa',
        'difference_mbar','difference_Pa','Gmag_kg_m2_s']
    types=['i4','U12','U12','f8','i4']+['f8']*12
    return np.array(rows,dtype=list(zip(names,types)))



def plot_pressure_drop_validation(result, output_dir):
    table = build_site_pressure_drop_comparison(result)
    numbers = table["windbox"]
    labels = table["point_label"].astype(str)
    site_raw = table["site_raw_total_dp_mbar"]
    applied = table["applied_total_dp_mbar"]
    pred = table["fdm_total_dp_mbar"]
    bed = table["fdm_bed_dp_mbar"]
    grate = table["fdm_grate_dp_mbar"]
    err_mbar = table["difference_mbar"]
    err_pa = table["difference_Pa"]

    fig, ax = plt.subplots(figsize=(16.5, 7.0), constrained_layout=True)
    ax.plot(numbers, site_raw, marker="o", lw=1.6, ls=":", label="Site raw total ΔP")
    ax.plot(numbers, applied, marker="^", lw=2.0, label="Applied total ΔP")
    ax.plot(numbers, pred, marker="s", lw=1.8, label="FDM total ΔP")
    ax.set_xticks(numbers)
    ax.set_xticklabels(labels, rotation=0)
    ax.set_xlabel("Windbox / pressure-drop measurement point", fontweight="bold")
    ax.set_ylabel("Total pressure drop ΔP (mbar)", fontweight="bold")
    ax.set_title(
        "Pressure-drop closure at 22 site measurement points",
        fontweight="bold"
    )
    ax.grid(True, ls=(0, (2, 3)), alpha=0.4)
    ax.legend(frameon=False)
    ax.text(
        0.012, 0.025,
        "CZ-2/CZ-3 applied ΔP = scale × site raw ΔP; closure is checked against applied ΔP.",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=9.0,
    )
    path_cmp = Path(output_dir) / "08_pressure_drop_FDM_vs_plant.png"
    fig.savefig(path_cmp, dpi=260, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(16.5, 7.0), constrained_layout=True)
    bars = ax.bar(numbers, err_pa, width=0.72)
    ax.axhline(0.0, color="black", lw=1.1)
    ax.set_xticks(numbers)
    ax.set_xticklabels(labels, rotation=0)
    ax.set_xlabel("Windbox / pressure-drop measurement point", fontweight="bold")
    ax.set_ylabel("FDM total ΔP - Applied total ΔP (Pa)", fontweight="bold")
    ax.set_title(
        "Pressure-drop closure error by measurement point",
        fontweight="bold"
    )
    ax.grid(True, axis="y", ls=(0, (2, 3)), alpha=0.4)

    finite_err = np.asarray(err_pa, dtype=np.float64)
    if not np.all(np.isfinite(finite_err)):
        raise ValueError("Pressure-drop error contains NaN/Inf; check solver output")
    max_abs_error_pa = float(np.max(np.abs(finite_err))) if finite_err.size else 0.0
    safe_half_span_pa = max(0.05, 1.35 * max_abs_error_pa)
    ax.set_ylim(-safe_half_span_pa, safe_half_span_pa)
    if max_abs_error_pa < 0.01:
        ax.text(
            0.5, 0.93,
            f"Maximum absolute closure error: {max_abs_error_pa:.3e} Pa "
            "(values in CSV)",
            transform=ax.transAxes, ha="center", va="top", fontsize=10.0,
        )
    else:
        for bar, val, wb in zip(bars, finite_err, numbers):
            ax.annotate(
                f"WB{int(wb)}\n{float(val):+.2f} Pa",
                (bar.get_x() + bar.get_width() / 2.0, float(val)),
                xytext=(0, 4 if val >= 0.0 else -4),
                textcoords="offset points", ha="center",
                va="bottom" if val >= 0.0 else "top", fontsize=7.7,
                clip_on=True,
            )
    ax.text(
        0.012, 0.025,
        "Closure relation: ΔPapplied = ΔPbed,FDM + ΔPgrate,FDM.",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=9.0,
    )
    path_err = Path(output_dir) / "09_pressure_drop_error.png"
    fig.savefig(path_err, dpi=260, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(16.5, 7.0), constrained_layout=True)
    ax.plot(numbers, site_raw, marker="o", lw=1.4, ls=":", label="Site raw total ΔP")
    ax.plot(numbers, applied, marker="^", lw=2.0, label="Applied total ΔP")
    ax.plot(numbers, bed, marker="s", lw=1.6, label="FDM bed ΔP")
    ax.plot(numbers, grate, marker="^", lw=1.6, label="FDM grate ΔP")
    ax.plot(numbers, bed + grate, marker="d", lw=1.4, ls="--",
            label="FDM bed + grate")
    ax.set_xticks(numbers)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Windbox / pressure-drop measurement point", fontweight="bold")
    ax.set_ylabel("Pressure drop (mbar)", fontweight="bold")
    ax.set_title("Pressure-drop decomposition: pellet bed + grate", fontweight="bold")
    ax.grid(True, ls=(0, (2, 3)), alpha=0.4)
    ax.legend(frameon=False, ncol=2)
    path_dec = Path(output_dir) / "10_pressure_drop_decomposition.png"
    fig.savefig(path_dec, dpi=260, bbox_inches="tight")
    plt.close(fig)

    bias_mbar, mae_mbar, rmse_mbar, r2 = _validation_metrics(applied, pred)
    bias_pa = bias_mbar * 100.0
    mae_pa = mae_mbar * 100.0
    rmse_pa = rmse_mbar * 100.0

    csv_path = Path(output_dir) / "08_09_pressure_drop_validation.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        import csv
        w = csv.writer(f)
        w.writerow(list(table.dtype.names))
        for row in table:
            w.writerow([
                row[name].item() if hasattr(row[name], "item") else row[name]
                for name in table.dtype.names
            ])
        w.writerow([])
        w.writerow(["Pressure-drop closure metrics"])
        w.writerow(["Bias_mbar", bias_mbar])
        w.writerow(["MAE_mbar", mae_mbar])
        w.writerow(["RMSE_mbar", rmse_mbar])
        w.writerow(["Bias_Pa", bias_pa])
        w.writerow(["MAE_Pa", mae_pa])
        w.writerow(["RMSE_Pa", rmse_pa])
        w.writerow(["R2", r2])
        w.writerow([])
        w.writerow([
            "Note",
            "Applied ΔP is used to invert Gmag. CZ-1/CZ-2/CZ-3 are scaled "
            "from the raw site ΔP by CZ1_DP_SCALE/CZ2_DP_SCALE/CZ3_DP_SCALE; "
            "closure metrics are evaluated against applied ΔP."
        ])

    print("Saved:", path_cmp)
    print("Saved:", path_err)
    print("Saved:", path_dec)
    print("Saved:", csv_path)
    print(
        f"Pressure-drop closure metrics: Bias={bias_pa:+.3f} Pa, "
        f"MAE={mae_pa:.3f} Pa, RMSE={rmse_pa:.3f} Pa, R2={r2:.8f}"
    )
    return {
        "bias_mbar": bias_mbar,
        "mae_mbar": mae_mbar,
        "rmse_mbar": rmse_mbar,
        "bias_Pa": bias_pa,
        "mae_Pa": mae_pa,
        "rmse_Pa": rmse_pa,
        "r2": r2,
        "table": table,
    }


def plot_upper_hood_temperature_comparison(result, output_dir):
    pos, _, _, _, outlet = _boundary_temperature_series(result)
    labels, plant_vals, fdm_vals, plant_xs, model_xs, tags = [], [], [], [], [], []

    for label, plant_x, model_x, plant, tag in SITE_UPPER_HOOD_VALIDATION:
        labels.append(label)
        plant_vals.append(float(plant))
        fdm_vals.append(_interp_axial_field(pos, outlet, model_x))
        plant_xs.append(float(plant_x))
        model_xs.append(float(model_x))
        tags.append(tag)

    idx = np.arange(len(labels), dtype=float)
    plant_vals = np.asarray(plant_vals, dtype=float)
    fdm_vals = np.asarray(fdm_vals, dtype=float)
    errors = fdm_vals - plant_vals

    fig, ax = plt.subplots(figsize=(15.8, 6.4), constrained_layout=True)
    ax.plot(idx, plant_vals, marker="o", lw=2.0, label="Plant upper-hood TE")
    ax.plot(idx, fdm_vals, marker="s", lw=2.0, label="FDM predicted outlet")
    ax.set_xticks(idx)
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_xlabel("Upper-hood comparison point", fontsize=12, fontweight="bold")
    ax.set_ylabel("Temperature (°C)", fontsize=12, fontweight="bold")
    ax.set_title("UDD and 15#–22# upper-hood temperature comparison",
                 fontsize=14, fontweight="bold")
    ax.grid(True, ls=(0, (2, 3)), alpha=0.45)
    ax.legend(frameon=False)

    for x, e, fval in zip(idx, errors, fdm_vals):
        ax.annotate(f"{e:+.1f}", (x, fval), xytext=(0, 8),
                    textcoords="offset points", ha="center", fontsize=8.5)

    path = Path(output_dir) / "07_upper_hood_temperature_FDM_vs_plant.png"
    fig.savefig(path, dpi=260, bbox_inches="tight")
    plt.close(fig)

    csv_path = Path(output_dir) / "07_upper_hood_temperature_comparison.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        import csv
        w = csv.writer(f)
        w.writerow(["point_label", "plant_x_m", "model_x_m", "source_tag",
                    "plant_C", "fdm_C", "difference_C"])
        for row in zip(labels, plant_xs, model_xs, tags, plant_vals, fdm_vals, errors):
            w.writerow(row)
    print("Saved:", path)
    print("Saved:", csv_path)


def plot_windbox_temperature_comparison_and_error(result, output_dir):
    pos, _, _, inlet, outlet = _boundary_temperature_series(result)
    numbers, xs, plant, pred, errors, roles = [], [], [], [], [], []

    for x in sorted(SITE_ALL_WINDBOX_T_C):
        no = SITE_WINDBOX_NUMBER_BY_X[float(x)]
        p = float(SITE_ALL_WINDBOX_T_C[x])
        if no <= 2:
            f = _interp_axial_field(pos, inlet, x)
            role = "boundary_input"
        else:
            f = _interp_axial_field(pos, outlet, x)
            role = "validation_output"
        numbers.append(no)
        xs.append(float(x))
        plant.append(p)
        pred.append(f)
        errors.append(f - p)
        roles.append(role)

    numbers = np.asarray(numbers, dtype=int)
    xs = np.asarray(xs, dtype=float)
    plant = np.asarray(plant, dtype=float)
    pred = np.asarray(pred, dtype=float)
    errors = np.asarray(errors, dtype=float)
    validation_mask = numbers >= 3

    fig, ax = plt.subplots(figsize=(13.8, 6.2), constrained_layout=True)
    ax.plot(numbers, plant, marker="o", lw=2.0, label="Plant TE")
    ax.plot(numbers, pred, marker="s", lw=2.0, label="FDM")
    ax.axvline(2.5, color="0.45", lw=1.0, ls=(0, (4, 4)), alpha=0.8)
    ax.set_xticks(numbers)
    ax.set_xlabel("Windbox number", fontsize=12, fontweight="bold")
    ax.set_ylabel("Temperature (°C)", fontsize=12, fontweight="bold")
    ax.set_title(
        "Windbox temperature comparison: 1–2 boundary inputs, 3–14 outlet validation",
        fontsize=14, fontweight="bold"
    )
    ax.grid(True, ls=(0, (2, 3)), alpha=0.45)
    ax.legend(frameon=False)

    ymax = max(float(np.max(plant)), float(np.max(pred)))
    ymin = min(float(np.min(plant)), float(np.min(pred)))
    yrange = max(ymax - ymin, 1.0)
    ax.text(1.5, ymax + 0.035 * yrange, "BC input", ha="center", va="bottom",
            fontsize=9.5, fontweight="bold")
    ax.text(8.5, ymax + 0.035 * yrange, "Model validation", ha="center", va="bottom",
            fontsize=9.5, fontweight="bold")
    for no, e, fval in zip(numbers, errors, pred):
        label = "BC" if no <= 2 else f"{e:+.1f}"
        ax.annotate(label, (no, fval), xytext=(0, 8), textcoords="offset points",
                    ha="center", fontsize=8.5)

    path_cmp = Path(output_dir) / "05_windbox_temperature_FDM_vs_plant.png"
    fig.savefig(path_cmp, dpi=260, bbox_inches="tight")
    plt.close(fig)

    table = build_site_te_comparison(result)
    roles_all = table["role"].astype(str)
    plot_rows = table[np.isin(roles_all, ["validation_output", "coupled_boundary_check"])]

    ordered_labels = ["UDD-UH1", "UDD-UH2"]
    ordered_labels += [f"WB{i}" for i in range(3, 15)]
    ordered_labels += [f"UH{i}" for i in range(15, 23)]

    lookup = {str(r["point_label"]): r for r in plot_rows}
    rows = [lookup[label] for label in ordered_labels if label in lookup]
    labels = [str(r["point_label"]) for r in rows]
    val_plant = np.asarray([float(r["plant_C"]) for r in rows], dtype=float)
    val_pred = np.asarray([float(r["fdm_C"]) for r in rows], dtype=float)
    val_errors = val_pred - val_plant

    xcat = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(18.5, 6.7), constrained_layout=True)
    ax.axhline(0.0, color="black", lw=1.1)
    bars = ax.bar(xcat, val_errors)
    ax.set_xticks(xcat)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_xlabel("Outlet-temperature comparison point",
                  fontsize=12, fontweight="bold")
    ax.set_ylabel("FDM predicted outlet - Plant outlet TE (°C)",
                  fontsize=12, fontweight="bold")
    ax.set_title(
        "Outlet-temperature error: UDD upper hood + windboxes 3–14 + upper hood 15–22 (UH15 = coupled check)",
        fontsize=14, fontweight="bold", pad=34
    )
    ax.grid(True, axis="y", ls=(0, (2, 3)), alpha=0.4)

    ax.axvline(1.5, color="0.55", lw=1.0, ls=(0, (4, 4)), alpha=0.8)
    ax.axvline(13.5, color="0.55", lw=1.0, ls=(0, (4, 4)), alpha=0.8)
    ymax_err = max(float(np.max(val_errors)), 0.0)
    ymin_err = min(float(np.min(val_errors)), 0.0)
    yr = max(ymax_err - ymin_err, 1.0)
    xtrans = ax.get_xaxis_transform()
    ax.text(0.5, 1.012, "UDD upper hood", transform=xtrans,
            ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.text(7.5, 1.012, "Windboxes 3–14", transform=xtrans,
            ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.text(17.5, 1.012, "Upper hood 15–22", transform=xtrans,
            ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    for bar, val_e in zip(bars, val_errors):
        offset = 0.025 * yr
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val_e + (offset if val_e >= 0 else -offset),
            f"{val_e:+.1f}",
            ha="center", va="bottom" if val_e >= 0 else "top", fontsize=8.6
        )

    path_err = Path(output_dir) / "06_all_outlet_temperature_error.png"
    fig.savefig(path_err, dpi=260, bbox_inches="tight")
    legacy_path_err = Path(output_dir) / "06_windbox_temperature_error.png"
    fig.savefig(legacy_path_err, dpi=260, bbox_inches="tight")
    plt.close(fig)

    row_roles = np.asarray([str(r["role"]) for r in rows])
    independent_mask = row_roles == "validation_output"
    bias, mae, rmse, r2 = _validation_metrics(
        val_plant[independent_mask], val_pred[independent_mask]
    )

    group_metrics = {}
    for group_name, group_labels in {
        "UDD_upper_hood": ["UDD-UH1", "UDD-UH2"],
        "Windbox_3_14": [f"WB{i}" for i in range(3, 15)],
        "Upper_hood_16_22": [f"UH{i}" for i in range(16, 23)],
    }.items():
        idxs = [i for i, label in enumerate(labels) if label in group_labels and independent_mask[i]]
        if idxs:
            group_metrics[group_name] = _validation_metrics(val_plant[idxs], val_pred[idxs])

    if "UH15" in labels:
        i15 = labels.index("UH15")
        group_metrics["UH15_coupled_boundary_check"] = (
            float(val_errors[i15]), abs(float(val_errors[i15])),
            abs(float(val_errors[i15])), float("nan")
        )

    csv_path = Path(output_dir) / "05_06_temperature_validation_comparison.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        import csv
        w = csv.writer(f)
        w.writerow(["point_label", "measurement", "zone", "plant_x_m", "model_x_m",
                    "source_tag", "plant_C", "fdm_C", "difference_C"])
        for r in rows:
            w.writerow([r[name].item() if hasattr(r[name], "item") else r[name]
                        for name in ("point_label", "measurement", "zone", "plant_x_m",
                                     "model_x_m", "source_tag", "plant_C", "fdm_C",
                                     "difference_C")])
        w.writerow([])
        w.writerow(["All independent outlet validation metrics (UH15 excluded: used as AF BC)"])
        w.writerow(["Bias_C", bias])
        w.writerow(["MAE_C", mae])
        w.writerow(["RMSE_C", rmse])
        w.writerow(["R2", r2])
        for name, vals in group_metrics.items():
            w.writerow([])
            w.writerow([name])
            w.writerow(["Bias_C", vals[0]])
            w.writerow(["MAE_C", vals[1]])
            w.writerow(["RMSE_C", vals[2]])
            w.writerow(["R2", vals[3]])

    old_csv_path = Path(output_dir) / "05_06_windbox_temperature_comparison.csv"
    with old_csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        import csv
        w = csv.writer(f)
        w.writerow(["windbox", "x_m", "plant_C", "fdm_C", "difference_C", "role"])
        for row in zip(numbers, xs, plant, pred, errors, roles):
            w.writerow(row)

    print("Saved:", path_cmp)
    print("Saved:", path_err)
    print("Saved:", legacy_path_err)
    print("Saved:", csv_path)
    print(
        f"All outlet validation metrics: Bias={bias:+.2f} °C, "
        f"MAE={mae:.2f} °C, RMSE={rmse:.2f} °C, R2={r2:.4f}"
    )
    return {
        "bias_C": bias, "mae_C": mae, "rmse_C": rmse, "r2": r2,
        "group_metrics": group_metrics,
    }


def _gas_outlet_species_series(result, field_key):
    pos = np.asarray(result["pos"], dtype=np.float64)
    field = np.asarray(result[field_key], dtype=np.float64)
    if field.ndim != 2 or field.shape[1] != pos.size:
        raise ValueError(
            f"{field_key} shape={field.shape} is inconsistent with pos size={pos.size}."
        )

    bottom = field[0, :]
    top = field[-1, :]
    outlet = np.empty_like(pos, dtype=np.float64)

    for j, x in enumerate(pos):
        sgn = ZONES[_flow_zone_index_at_x(x)][4]
        outlet[j] = top[j] if sgn > 0 else bottom[j]

    return pos, outlet


def _h2o_mass_to_mole_percent(y_h2o, y_co2, y_o2, y_n2):
    y_h2o = np.asarray(y_h2o, dtype=np.float64)
    y_co2 = np.asarray(y_co2, dtype=np.float64)
    y_o2 = np.asarray(y_o2, dtype=np.float64)
    y_n2 = np.asarray(y_n2, dtype=np.float64)
    x = gas_mole_fractions({"H2O": y_h2o, "CO2": y_co2, "O2": y_o2})
    return 100.0 * x["H2O"]


def build_site_windbox_humidity_comparison(result):
    pos, h2o_out = _gas_outlet_species_series(result, "Y_H2O")
    _, co2_out = _gas_outlet_species_series(result, "Y_CO2")
    _, o2_out = _gas_outlet_species_series(result, "Y_O2")
    _, n2_out = _gas_outlet_species_series(result, "Y_N2")

    basis = str(SITE_HUMIDITY_COMPARISON_BASIS).strip().lower()
    if basis not in ("mass_percent", "mole_percent"):
        raise ValueError(
            "SITE_HUMIDITY_COMPARISON_BASIS must be "
            "'mass_percent' or 'mole_percent'."
        )

    rows = []
    for x in sorted(SITE_WINDBOX_HUMIDITY_PERCENT):
        wb_no = SITE_WINDBOX_NUMBER_BY_X[float(x)]
        plant_pct = float(SITE_WINDBOX_HUMIDITY_PERCENT[x])

        yh2o = _interp_axial_field(pos, h2o_out, x)
        yco2 = _interp_axial_field(pos, co2_out, x)
        yo2 = _interp_axial_field(pos, o2_out, x)
        yn2 = _interp_axial_field(pos, n2_out, x)

        mass_pct = 100.0 * yh2o
        mole_pct = float(_h2o_mass_to_mole_percent(
            np.asarray([yh2o]), np.asarray([yco2]),
            np.asarray([yo2]), np.asarray([yn2])
        )[0])

        compare_pct = mass_pct if basis == "mass_percent" else mole_pct
        diff_pp = compare_pct - plant_pct
        abs_err_pp = abs(diff_pp)
        rel_err_pct = 100.0 * diff_pp / plant_pct if abs(plant_pct) > SMALL else np.nan

        rows.append((
            wb_no,
            float(x),
            _zone_name_at_x(x),
            SITE_WINDBOX_HUMIDITY_NAME_BY_X[float(x)],
            SITE_WINDBOX_HUMIDITY_SOURCE_BY_X[float(x)],
            plant_pct,
            mass_pct,
            mole_pct,
            compare_pct,
            diff_pp,
            abs_err_pp,
            rel_err_pct,
            basis,
        ))

    dtype = [
        ("windbox", "i4"),
        ("x_m", "f8"),
        ("zone", "U12"),
        ("measurement_name", "U40"),
        ("source_tag", "U32"),
        ("plant_humidity_percent", "f8"),
        ("fdm_h2o_mass_percent", "f8"),
        ("fdm_h2o_mole_percent", "f8"),
        ("fdm_compare_percent", "f8"),
        ("difference_percentage_point", "f8"),
        ("absolute_error_percentage_point", "f8"),
        ("relative_error_percent", "f8"),
        ("comparison_basis", "U16"),
    ]
    return np.asarray(rows, dtype=dtype)


def plot_windbox_humidity_comparison_and_error(result, output_dir):
    table = build_site_windbox_humidity_comparison(result)

    numbers = np.asarray(table["windbox"], dtype=int)
    plant = np.asarray(table["plant_humidity_percent"], dtype=float)
    mass_pct = np.asarray(table["fdm_h2o_mass_percent"], dtype=float)
    mole_pct = np.asarray(table["fdm_h2o_mole_percent"], dtype=float)
    pred = np.asarray(table["fdm_compare_percent"], dtype=float)
    errors = np.asarray(table["difference_percentage_point"], dtype=float)

    basis = str(SITE_HUMIDITY_COMPARISON_BASIS).strip().lower()
    basis_label = "H2O mass %" if basis == "mass_percent" else "H2O mole/vol %"
    alt_values = mole_pct if basis == "mass_percent" else mass_pct
    alt_label = "FDM H2O mole/vol %" if basis == "mass_percent" else "FDM H2O mass %"

    fig, ax = plt.subplots(figsize=(11.8, 6.4), constrained_layout=True)
    ax.plot(numbers, plant, marker="o", lw=2.2, label="Plant humidity MIT")
    ax.plot(numbers, pred, marker="s", lw=2.2, label=f"FDM ({basis_label})")
    ax.plot(numbers, alt_values, marker="^", lw=1.5, ls="--",
            alpha=0.75, label=alt_label)

    ax.set_xticks(numbers)
    ax.set_xlabel("Windbox number", fontsize=12, fontweight="bold")
    ax.set_ylabel("Humidity / H2O concentration (%)", fontsize=12, fontweight="bold")
    ax.set_title(
        f"Windbox flue-gas humidity validation: 3#–7# "
        f"(primary basis: {basis_label})",
        fontsize=14, fontweight="bold"
    )
    ax.grid(True, ls=(0, (2, 3)), alpha=0.45)
    ax.legend(frameon=False)

    for no, pval, fval in zip(numbers, plant, pred):
        ax.annotate(
            f"{fval - pval:+.2f} pp",
            (no, fval),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
        )

    path_cmp = Path(output_dir) / "11_windbox_humidity_FDM_vs_plant.png"
    fig.savefig(path_cmp, dpi=260, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10.8, 5.8), constrained_layout=True)
    ax.axhline(0.0, color="black", lw=1.0)
    bars = ax.bar(numbers, errors)
    ax.set_xticks(numbers)
    ax.set_xlabel("Windbox number", fontsize=12, fontweight="bold")
    ax.set_ylabel("FDM - Plant humidity (percentage points)",
                  fontsize=12, fontweight="bold")
    ax.set_title(
        f"Windbox humidity validation error: 3#–7# ({basis_label})",
        fontsize=14, fontweight="bold"
    )
    ax.grid(True, axis="y", ls=(0, (2, 3)), alpha=0.4)

    span = max(float(np.max(errors) - np.min(errors)), 1.0)
    for bar, val in zip(bars, errors):
        offset = 0.025 * span
        ax.text(
            bar.get_x() + 0.5 * bar.get_width(),
            val + (offset if val >= 0 else -offset),
            f"{val:+.2f}",
            ha="center",
            va="bottom" if val >= 0 else "top",
            fontsize=9,
        )

    path_err = Path(output_dir) / "12_windbox_humidity_error.png"
    fig.savefig(path_err, dpi=260, bbox_inches="tight")
    plt.close(fig)

    bias, mae, rmse, r2 = _validation_metrics(plant, pred)

    csv_path = Path(output_dir) / "11_12_windbox_humidity_validation.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        import csv
        w = csv.writer(f)
        w.writerow([
            "windbox",
            "x_m",
            "zone",
            "measurement_name",
            "source_tag",
            "plant_humidity_percent",
            "fdm_h2o_mass_percent",
            "fdm_h2o_mole_percent",
            "fdm_compare_percent",
            "difference_percentage_point",
            "absolute_error_percentage_point",
            "relative_error_percent",
            "comparison_basis",
        ])
        for r in table:
            w.writerow([
                r[name].item() if hasattr(r[name], "item") else r[name]
                for name in table.dtype.names
            ])

        w.writerow([])
        w.writerow(["Humidity comparison note"])
        w.writerow([
            "Excel unit is '%' only; measurement basis is not explicitly "
            "identified as mass% or mole/vol%."
        ])
        w.writerow([
            "Primary comparison basis",
            SITE_HUMIDITY_COMPARISON_BASIS,
        ])
        w.writerow([
            "To compare against volumetric/molar humidity, set "
            "SITE_HUMIDITY_COMPARISON_BASIS='mole_percent'."
        ])
        w.writerow([])
        w.writerow(["Validation metrics"])
        w.writerow(["Bias_percentage_point", bias])
        w.writerow(["MAE_percentage_point", mae])
        w.writerow(["RMSE_percentage_point", rmse])
        w.writerow(["R2", r2])

    print("Saved:", path_cmp)
    print("Saved:", path_err)
    print("Saved:", csv_path)
    print(
        f"Windbox humidity validation ({basis_label}): "
        f"Bias={bias:+.3f} pp, MAE={mae:.3f} pp, "
        f"RMSE={rmse:.3f} pp, R2={r2:.4f}"
    )

    return {
        "basis": basis,
        "bias_percentage_point": bias,
        "mae_percentage_point": mae,
        "rmse_percentage_point": rmse,
        "r2": r2,
        "table": table,
    }


def plot_hearth_product_htc_diagnostics(result, output_dir):
    from pathlib import Path
    import csv
    pos = np.asarray(result["pos"], dtype=float)
    y = np.asarray(result["yvec"], dtype=float)
    mask = np.asarray(result["is_hearth_node"], dtype=bool)
    if mask.size != y.size or not np.any(mask) or not np.any(~mask):
        return
    h = np.asarray(result["h_gs_total"], dtype=float)
    hv = np.asarray(result["h_v_gs"], dtype=float)
    nu = np.asarray(result["Nu_gs"], dtype=float)
    re = np.asarray(result["Re_gs"], dtype=float)
    hm, hp = h[mask].mean(axis=0), h[~mask].mean(axis=0)
    hvm, hvp = hv[mask].mean(axis=0), hv[~mask].mean(axis=0)
    num, nup = nu[mask].mean(axis=0), nu[~mask].mean(axis=0)
    rem, rep = re[mask].mean(axis=0), re[~mask].mean(axis=0)
    path = Path(output_dir) / "13_dual_layer_gas_solid_htc.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["x_m", "h_hearth_W_m2_K", "h_product_W_m2_K",
                    "hv_hearth_W_m3_K", "hv_product_W_m3_K",
                    "Nu_hearth", "Nu_product", "Re_hearth", "Re_product"])
        w.writerows(zip(pos, hm, hp, hvm, hvp, num, nup, rem, rep))
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, constrained_layout=True)
    axes[0].plot(pos, hm, lw=2, label=f"100-mm hearth: {hearth_gas_solid_htc_model_name()}")
    axes[0].plot(pos, hp, lw=2, label=f"Green pellets: {gas_solid_htc_model_name()}")
    axes[0].set_ylabel(r"$h_{gs}$ (W m$^{-2}$ K$^{-1}$)")
    axes[0].legend(loc="best", fontsize=10)
    axes[1].plot(pos, hvm, lw=2, label="Hearth layer")
    axes[1].plot(pos, hvp, lw=2, label="Product-pellet layer")
    axes[1].set_ylabel(r"$h_v$ (W m$^{-3}$ K$^{-1}$)")
    axes[1].set_xlabel("Furnace position x (m)")
    for ax in axes:
        for edge in SITE_PROCESS_ZONE_EDGES_M[1:-1]:
            ax.axvline(edge, lw=0.8, ls="--", alpha=0.45, color="gray")
        ax.grid(alpha=0.2)
    fig.savefig(Path(output_dir) / "13_dual_layer_gas_solid_htc.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", path)


def save_site_validation_visualizations(result, output_dir):
    plot_site_temperature_clouds(result, output_dir)
    plot_product_only_temperature_clouds(result, output_dir)
    plot_grate_temperature(result, output_dir)
    plot_hearth_product_htc_diagnostics(result, output_dir)
    plot_site_five_height_solid_temperature(result, output_dir)

    plot_site_all_chemical_components(result, output_dir)

    te_table = plot_site_te_comparison(result, output_dir)
    wb_metrics = plot_windbox_temperature_comparison_and_error(result, output_dir)
    plot_upper_hood_temperature_comparison(result, output_dir)
    pressure_metrics = plot_pressure_drop_validation(result, output_dir)

    humidity_metrics = plot_windbox_humidity_comparison_and_error(result, output_dir)

    return te_table, wb_metrics, pressure_metrics, humidity_metrics


def _duration_above_threshold_seconds(time_s, T_c, threshold_c):
    t = np.asarray(time_s, dtype=np.float64)
    v = np.asarray(T_c, dtype=np.float64) - float(threshold_c)
    result = 0.0
    for j in range(t.size - 1):
        a, b = v[j], v[j + 1]
        dt = t[j + 1] - t[j]
        if a >= 0 and b >= 0:
            result += dt
        elif a < 0 and b < 0:
            continue
        elif a == b:
            continue
        else:
            f = float(np.clip(-a / (b - a), 0.0, 1.0))
            if a >= 0:
                result += dt * f
            else:
                result += dt * (1.0 - f)
    return result


def save_pellet_temperature_statistics(result, output_dir):
    pos = np.asarray(result["pos"], dtype=np.float64)
    times = np.asarray(result["times"], dtype=np.float64)
    y = np.asarray(result["yvec"], dtype=np.float64)
    Ts_c = np.asarray(result["Ts"], dtype=np.float64) - 273.15
    hearth = get_hearth_m(result)
    mask = product_mask(result)
    ypel = y[mask]
    Ts_p = Ts_c[mask, :]
    pellet_mean = trapezoidal_integral(np.swapaxes(Ts_p, 0, 1),
                                        float(np.mean(np.diff(ypel)))) / (ypel[-1] - ypel[0])
    pellet_min = np.min(Ts_p, axis=0)
    pellet_max = np.max(Ts_p, axis=0)
    hearth_rows = y < hearth
    if np.count_nonzero(hearth_rows) >= 2:
        yh = y[hearth_rows]
        Th = Ts_c[hearth_rows, :]
        hearth_mean = trapezoidal_integral(Th.T, float(np.mean(np.diff(yh)))) / (yh[-1] - yh[0])
    else:
        hearth_mean = np.full(pos.size, np.nan)

    curves = {
        "product_interface_C": interpolate_field_history_at_height(y, Ts_c, hearth)[0],
        "product_eta0p1_C": interpolate_field_history_at_height(y, Ts_c, product_y(result, .1))[0],
        "product_eta0p3_C": interpolate_field_history_at_height(y, Ts_c, product_y(result, .3))[0],
        "product_eta0p5_C": interpolate_field_history_at_height(y, Ts_c, product_y(result, .5))[0],
        "product_eta0p7_C": interpolate_field_history_at_height(y, Ts_c, product_y(result, .7))[0],
        "product_eta0p9_C": interpolate_field_history_at_height(y, Ts_c, product_y(result, .9))[0],
        "hearth_bottom_C": Ts_c[0, :],
        "hearth_middle_C": interpolate_field_history_at_height(y, Ts_c, hearth * .5)[0],
        "hearth_mean_C": hearth_mean,
        "product_height_average_C": pellet_mean,
        "product_height_min_C": pellet_min,
        "product_height_max_C": pellet_max,
    }
    cols = [pos, times / 60.0] + list(curves.values())
    headers = ["x_m", "time_min"] + list(curves.keys())
    path = Path(output_dir) / "03b_product_pellet_temperature_axial_statistics.csv"
    np.savetxt(path, np.column_stack(cols), delimiter=",",
               header=",".join(headers), comments="")

    import csv
    metrics_path = Path(output_dir) / "03c_product_pellet_temperature_indicators.csv"
    with metrics_path.open("w", newline="", encoding="utf-8-sig") as file:
        w = csv.writer(file)
        w.writerow(["location", "absolute_y_m", "peak_Ts_C", "peak_x_m", "discharge_Ts_C",
                    "time_above_1000_C_min", "thermal_exposure_above_600_C_min"])
        for frac in (0.0, .1, .3, .5, .7, .9, 1.0):
            yy = product_y(result, frac)
            profile, _ = interpolate_field_history_at_height(y, Ts_c, yy)
            idx = int(np.argmax(profile))
            t1000 = _duration_above_threshold_seconds(times, profile, 1000.0) / 60.0
            e600 = trapezoidal_integral(np.maximum(profile - 600.0, 0.0),
                                        float(np.mean(np.diff(times)))) / 60.0
            w.writerow([f"pellet_eta_{frac:.1f}", yy, float(profile[idx]), pos[idx],
                        float(profile[-1]), t1000, e600])
    fig, ax = plt.subplots(figsize=(15.2, 6.3), constrained_layout=True)
    for key, lab in (("hearth_bottom_C", "Hearth bottom y=0"),
                     ("hearth_middle_C", "Hearth middle y=0.05 m"),
                     ("product_interface_C", "Product/hearth interface y=0.10 m")):
        ax.plot(pos, curves[key], lw=2.1, label=lab)
    ax.set_xlim(0, GRATE_LEN)
    ax.set_xlabel("Furnace position x (m)", fontweight="bold")
    ax.set_ylabel("Solid temperature (°C)", fontweight="bold")
    ax.set_title("Hearth thermal diagnostics (excluded from pellet quality statistics)", fontweight="bold")
    ax.legend(frameon=False, ncol=2, fontsize=10)
    ax.grid(True, alpha=.3, ls=(0,(2,3)))
    _add_zone_guides(ax)
    fig.savefig(Path(output_dir)/"03d_hearth_layer_temperature_diagnostics.png",
                dpi=260, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", path, metrics_path)
    return curves


def save_conservative_gas_balance_diagnostics(result,output_dir):
    x=np.asarray(result['pos'],dtype=float)
    y=np.asarray(result['yvec'],dtype=float)
    g=np.asarray(result['G_local'],dtype=float)
    source=np.asarray(result['S_gas_mass'],dtype=float)
    gin=np.asarray(result['G_in'],dtype=float)
    gout=np.asarray(result['G_out'],dtype=float)
    mass_error=np.asarray(result['gas_mass_balance_error'],dtype=float)
    energy_error=np.asarray(result['gas_energy_residual_W_m2'],dtype=float)
    np.savetxt(Path(output_dir)/'14_gas_mass_energy_balance.csv',np.column_stack([
            x,gin,gout,gout-gin,mass_error,energy_error]),
            delimiter=',',comments='',header=(
            'x_m,G_in_kg_m2_s,G_out_kg_m2_s,G_out_minus_G_in_kg_m2_s,'
            'mass_residual_kg_m2_s,gas_enthalpy_discrete_residual_W_m2'))
    fig,axes=plt.subplots(3,1,figsize=(12,11),sharex=True)
    axes[0].plot(x,gin,label='Gas inlet mass flux',lw=2)
    axes[0].plot(x,gout,label='Gas outlet mass flux',lw=2)
    axes[0].set_ylabel('Mass flux (kg m$^{-2}$ s$^{-1}$)')
    axes[0].legend()
    for yp,label in [(0.05,'Hearth 50 mm'),(0.118,'Product bottom +18 mm'),
                     (H_BED-0.02,'Product top -20 mm')]:
        gg=np.array([np.interp(yp,y,g[:,j]) for j in range(g.shape[1])])
        axes[1].plot(x,gg,label=label,lw=2)
    axes[1].set_ylabel('Local G(y) (kg m$^{-2}$ s$^{-1}$)')
    axes[1].legend()
    axes[2].plot(x,energy_error/1000.0,label='Gas sensible-energy residual',lw=2)
    axes[2].set_ylabel('Residual (kW m$^{-2}$)')
    axes[2].set_xlabel('Furnace position x (m)')
    axes[2].legend()
    for ax in axes:
        for zz,za,zb in DISPLAY_ZONES:
            if za>0:ax.axvline(za,c='0.6',ls='--',lw=0.9)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(Path(output_dir)/'14_gas_mass_energy_balance.png',dpi=190)
    plt.close(fig)
    np.savetxt(Path(output_dir)/'14_gas_mass_source_field.csv',
        np.column_stack([np.repeat(x[None,:],len(y),axis=0).ravel(),
                         np.repeat(y[:,None],len(x),axis=1).ravel(),
                         source.ravel(),g.ravel()]),
        delimiter=',',comments='',header='x_m,y_m,gas_mass_source_kg_m3_s,G_local_kg_m2_s')
    print('Gas mass budget: maximum absolute residual =',float(np.max(np.abs(mass_error))))
    print('Gas discrete sensible-energy residual: median |value| kW/m2 =',
          float(np.median(np.abs(energy_error))/1000.0))


def run_site_validation_case(reaction_workers=10):
    out = DEFAULT_RESULT_DIR
    result=run_fdm_full_reactions(H_BED,V_MPS,DP_M,EPS_INIT,ny=NY,n_time=N_TIME,
                                  dt=DT_DEFAULT,reaction_workers=reaction_workers)
    out = ensure_output_dir(out)
    save_coupled_diagnostics(result,out)
    save_run_configuration(out)
    save_pellet_temperature_statistics(result,out)
    save_site_validation_visualizations(result,out)
    plot_product_pellet_bottom_temperature(result,out)
    save_conservative_gas_balance_diagnostics(result,out)
    return result



PRODUCT_BULK_DENSITY_KG_M3 = None
HEARTH_BULK_DENSITY_KG_M3 = None
COUPLED_MAX_ITERATIONS = 80
COUPLED_STATE_TOL_K = 2.e-4
COUPLED_SPECIES_TOL = 2.e-8
BALANCE_REL_TOL = 2.e-6
MIN_ADAPTIVE_DT_S = 0.00390625
MAGOX_HEAT_FACTOR = 1.0
SOLVER_VERSION = 'conservative_cv_coupled_v2'

try:
    from scipy.linalg import solve_banded as _solve_banded
except ImportError:
    _solve_banded = None


def _linear_solve(lower, diag, upper, rhs):
    if _solve_banded is None:
        return solve_tridiagonal(lower, diag, upper, rhs)
    a = np.zeros((3, len(diag)))
    a[0, 1:], a[1], a[2, :-1] = upper, diag, lower
    return _solve_banded((1, 1), a, rhs, check_finite=False)


def _cv_widths(n, dy):
    w = np.full(n, dy)
    w[[0, -1]] *= .5
    return w


def _gas_faces(gin, source_flow, widths):
    return np.r_[gin, gin + np.cumsum(source_flow * widths)]


def _gas_nodes(faces):
    g = .5 * (faces[:-1] + faces[1:])
    g[0], g[-1] = faces[0], faces[-1]
    return g


def _finite_temperature(t):
    t = np.asarray(t, dtype=float)
    if not np.all(np.isfinite(t)) or np.min(t) < T_MIN or np.max(t) > T_MAX:
        raise RuntimeError('Temperature outside physical solver bounds; reduce step/check inputs')
    return t


def step_reaction_rates(Ts, Tg, old, c0, gas, eps, g, dp, dt, pabs, mask):
    raw = calculate_reaction_rates(Ts, Tg, old, c0, gas, eps, g, dp,
                                   p_abs=pabs, reactive_mask=mask)
    rates = dict(raw)
    enabled = bool(ENABLE_CHEMICAL_REACTIONS)
    rw = raw['R_H2O'] if enabled else np.zeros_like(Ts)
    rw = np.where(rw >= 0, rw if ENABLE_DRYING_REACTION else 0.,
                  rw if ENABLE_CONDENSATION_REACTION else 0.)
    if dt > 0:
        rw = (positivity_preserving_consumption(old['H2O_L'], positive(rw), dt)/dt
              - positive(-rw))
    rc = raw['R_CaCO3'] if enabled and ENABLE_CACO3_CALCINATION else np.zeros_like(Ts)
    rm = raw['R_MgCO3'] if enabled and ENABLE_MGCO3_CALCINATION else np.zeros_like(Ts)
    ro = raw['R_O2_mol'] if enabled and ENABLE_MAGNETITE_OXIDATION else np.zeros_like(Ts)
    if dt > 0:
        rc = positivity_preserving_consumption(old['CaCO3'], rc, dt)/dt
        rm = positivity_preserving_consumption(old['MgCO3'], rm, dt)/dt
        ro = positivity_preserving_consumption(old['Fe3O4'], 4*MW_FE3O4*ro, dt)/(dt*4*MW_FE3O4)
    partition = LATENT_TO_SOLID_CONDENSATION + (LATENT_TO_SOLID_DRYING-
        LATENT_TO_SOLID_CONDENSATION)*sigmoid_np(rw/.01)
    qlat = -H_EVAP*rw
    qca, qmg = -DELTA_H_CACO3*rc, -DELTA_H_MGCO3*rm
    qmag = -MAGOX_DELTA_H_PER_MOL_O2*ro*MAGOX_HEAT_FACTOR
    rates.update(R_H2O=rw, R_CaCO3=rc, R_MgCO3=rm, R_O2_mol=ro,
        S_H2O_g=rw, S_CO2_g=STOICH_CO2_FROM_CACO3*rc+STOICH_CO2_FROM_MGCO3*rm,
        S_O2_g=-MW_O2*ro, S_CaO=STOICH_CAO_FROM_CACO3*rc,
        S_MgO=STOICH_MGO_FROM_MGCO3*rm, S_Fe3O4=-4*MW_FE3O4*ro,
        S_Fe2O3=6*MW_FE2O3*ro, q_latent=qlat, q_caco3=qca, q_mgco3=qmg,
        q_magox=qmag, q_gas=(1-partition)*qlat,
        q_solid=partition*qlat+qca+qmg+qmag)
    rates['S_gas_mass'] = rates['S_H2O_g']+rates['S_CO2_g']+rates['S_O2_g']
    return rates


_REACTION_WORKER_FLAGS = (
    'ENABLE_CHEMICAL_REACTIONS', 'ENABLE_DRYING_REACTION',
    'ENABLE_CONDENSATION_REACTION', 'ENABLE_CACO3_CALCINATION',
    'ENABLE_MGCO3_CALCINATION', 'ENABLE_MAGNETITE_OXIDATION',
    'MAGOX_HEAT_FACTOR',
)


def _initialize_reaction_worker(flags):
    globals().update(flags)


def _reaction_rate_chunk(task):
    start, stop, Ts, Tg, old, c0, gas, eps, g, dp, dt, pabs, mask = task
    return start, stop, step_reaction_rates(
        Ts, Tg, old, c0, gas, eps, g, dp, dt, pabs, mask
    )


def _parallel_step_reaction_rates(pool, workers, Ts, Tg, old, c0, gas,
                                  eps, g, dp, dt, pabs, mask):
    n = len(Ts)
    count = min(int(workers), n)
    boundaries = np.linspace(0, n, count + 1, dtype=int)
    tasks = (
        (a, b, Ts[a:b], Tg[a:b],
         {key: val[a:b] for key, val in old.items()},
         {key: val[a:b] for key, val in c0.items()},
         {key: val[a:b] for key, val in gas.items()},
         eps[a:b], g[a:b], dp, dt, pabs[a:b], mask[a:b])
        for a, b in zip(boundaries[:-1], boundaries[1:])
    )
    result = None
    for a, b, partial in pool.map(_reaction_rate_chunk, tasks):
        if result is None:
            result = {key: np.empty(n, dtype=val.dtype)
                      for key, val in partial.items()}
        for key, val in partial.items():
            result[key][a:b] = val
    return result


def update_solid_inventories(solid, rates, dt):
    new = {k: v.copy() for k,v in solid.items()}
    for name, src in [('H2O_L',-rates['R_H2O']),('CaCO3',-rates['R_CaCO3']),
        ('MgCO3',-rates['R_MgCO3']),('CaO',rates['S_CaO']),('MgO',rates['S_MgO']),
        ('Fe3O4',rates['S_Fe3O4']),('Fe2O3',rates['S_Fe2O3'])]:
        new[name] += dt*src
        if np.min(new[name]) < -1.e-9:
            raise RuntimeError('Negative solid inventory: '+name)
        new[name] = np.maximum(new[name],0.)
    return new


def _momentum_local(Tg, gas, pabs, eps, source, gin_guess, dp, dy, sgn,
                    target, tin, tgrate):
    w = _cv_widths(len(Tg),dy)
    sf = orient_along_flow(source,sgn)
    cum = np.r_[0.,np.cumsum(sf*w)]
    cp,mu,kg,rho = gas_props(Tg,p_abs=pabs,gas_y=gas)
    D,C2 = fluent_porous_resistance_coefficients(eps,dp)
    rf = orient_along_flow(rho,sgn)
    mf = orient_along_flow(mu,sgn)
    Df,Cf = orient_along_flow(D,sgn),orient_along_flow(C2,sgn)
    b = 0
    gg = {k:np.array([gas[k][b]]) for k in gas}
    grate_t = .5*(float(tin if sgn>0 else Tg[0])+float(np.mean(tgrate)))
    _,mug,_,rhog = gas_props(np.array([grate_t]),p_abs=np.array([pabs[0]]),gas_y=gg)
    dg,cg = grate_porous_resistance_coefficients()
    def evaluate(gin):
        face = gin+cum
        gn = _gas_nodes(face)
        u = gn/rf
        drag = (mf*Df+.5*rf*Cf*u)*u
        integ = cumulative_trapezoidal_integral(drag,dy)
        if INCLUDE_CONVECTIVE_MOMENTUM:
            integ += gn**2/rf-gn[0]**2/rf[0]
        gbar = face[0] if sgn>0 else face[-1]
        ug = gbar/float(rhog[0])
        grate_dp = ((float(mug[0])*dg+.5*float(rhog[0])*cg*ug)*ug*GRATE_THICKNESS_M
                    if ENABLE_GRATE_POROUS_MEDIA and ENABLE_GRATE_PRESSURE_DROP else 0.)
        return float(integ[-1]+grate_dp),face,gn,drag,integ,grate_dp
    lo = max(1.e-8,-float(np.min(cum))+1.e-8)
    f0=evaluate(lo)[0]
    if f0>target+max(.01,target*1.e-6):
        raise RuntimeError('Reaction gas sink incompatible with prescribed pressure drop')
    f1=evaluate(lo+1.)[0]; f2=evaluate(lo+2.)[0]
    a=.5*(f2-2*f1+f0); b=f1-f0-a; c=f0-target
    if a>1.e-12 and b>0:
        delta=-2*c/(b+np.sqrt(max(b*b-4*a*c,0.)))
    elif abs(a)<=1.e-12 and b>0:
        delta=-c/b
    else:
        raise RuntimeError('Nonmonotone pressure-flow relation')
    out=evaluate(lo+max(delta,0.))
    total,face,gn,drag,integ,grate_dp=out
    pf=(0. if sgn>0 else grate_dp)+integ[-1]-integ
    return (face,restore_from_flow_orientation(gn,sgn),
            restore_from_flow_orientation(pf,sgn),
            restore_from_flow_orientation(sgn*gn/rf,sgn),
            restore_from_flow_orientation(drag,sgn),grate_dp,total)


def _transport_cv(old, faces, gamma, source, sink, inlet, dy, widths,
                  cp=None, intercept=None):
    n=len(old)
    conductance=harmonic_face_values(gamma)/dy
    diag=faces[1:]+sink*widths
    lower=-faces[1:-1].copy()
    upper=np.zeros(n-1)
    rhs=source*widths
    if cp is not None:
        diag=faces[1:]*cp+sink*widths
        lower=-faces[1:-1]*cp[:-1]
        rhs=rhs-faces[1:]*intercept
        rhs[1:]+=faces[1:-1]*intercept[:-1]
    rhs[0]+=faces[0]*inlet
    diag[:-1]+=conductance
    diag[1:]+=conductance
    lower-=conductance
    upper-=conductance
    return _linear_solve(lower,diag,upper,rhs)


def _solid_enthalpy_update(oldT, guessT, oldsolid, newsolid, Tg, eps, hv,
                           qnet, dt, dy, mask):
    w=_cv_widths(len(oldT),dy)
    rho0=solid_bulk_density(oldsolid)
    rho1=solid_bulk_density(newsolid)
    cp=solid_cp(guessT)
    h=solid_sensible_enthalpy(guessT)
    h0=solid_sensible_enthalpy(oldT)
    conductance=harmonic_face_values((1-eps)*solid_thermal_conductivity(guessT,mask))/dy
    diag=(rho1*cp/dt+hv)*w
    rhs=(rho0*h0/dt-rho1*(h-cp*guessT)/dt+hv*Tg+qnet)*w
    diag[:-1]+=conductance
    diag[1:]+=conductance
    return _linear_solve(-conductance,diag,-conductance,rhs)


def _steel_enthalpy(T):
    tc=np.asarray(T)-273.15
    return 431.*tc+.20935*tc**2


def _grate_update_exact(old,guess,q,dt):
    n=len(old)
    dz=GRATE_THICKNESS_M/n
    mass=(1-GRATE_POROSITY)*GRATE_STEEL_DENSITY_KG_M3*dz
    cp=grate_steel_cp(guess)
    diag=mass*cp/dt
    rhs=mass*(_steel_enthalpy(old)-_steel_enthalpy(guess)+cp*guess)/dt+q
    cond=harmonic_face_values((1-GRATE_POROSITY)*grate_steel_thermal_conductivity(guess))/dz
    diag[:-1]+=cond
    diag[1:]+=cond
    return _linear_solve(-cond,diag,-cond,rhs)


def _coupled_step(old,c0,mask,zone,sgn,tin,dpdrop,dp,dy,H,x,dt,eps_fixed,maxiter,
                  reaction_pool=None,reaction_workers=1):
    ts=old['Ts'].copy(); tg=old['Tg'].copy(); tb=old['Tgrate'].copy()
    gas={k:v.copy() for k,v in old['gas'].items()}
    eps=active_porosity(old['solid'],eps_fixed)
    pabs=old['p_abs'].copy(); g=old['G_local'].copy()
    n=len(ts); w=_cv_widths(n,dy); inlet=inlet_gas_for_zone(zone)
    def flow(a): return orient_along_flow(a,sgn)
    def back(a): return restore_from_flow_orientation(a,sgn)
    maxiter=max(int(maxiter),COUPLED_MAX_ITERATIONS)
    for iteration in range(maxiter):
        if reaction_pool is None:
            rates=step_reaction_rates(ts,tg,old['solid'],c0,gas,eps,g,dp,dt,pabs,~mask)
        else:
            rates=_parallel_step_reaction_rates(
                reaction_pool,reaction_workers,ts,tg,old['solid'],c0,gas,
                eps,g,dp,dt,pabs,~mask)
        newsolid=update_solid_inventories(old['solid'],rates,dt)
        face,g,p,ug,drag,dpgrate,dptotal=_momentum_local(tg,gas,pabs,eps,
            rates['S_gas_mass'],float(flow(g)[0]),dp,dy,sgn,dpdrop*100,tin,tb)
        pnew=local_absolute_pressure_from_relative(x,p,sgn)
        grateG=_grate_mass_flux(g,sgn)
        if sgn>0:
            bedin,grategas,qgrate,_=solve_gas_through_grate(tin,tb,grateG,dp,sgn)
        else: bedin=tin
        sg,_=gas_interphase_sensible_sources(rates,ts,tg)
        cp,_,kg,rho=gas_props(tg,p_abs=pnew,gas_y=gas)
        hv=interfacial_area(eps,dp)*gas_solid_htc(tg,ts,g,eps,dp,hearth_mask=mask)[0]
        tf=flow(tg); cpf=flow(cp)
        tgnew=back(_transport_cv(tf,face,flow(eps*kg),flow(hv*ts+rates['q_gas']+sg),
            flow(hv),float(gas_sensible_enthalpy(bedin)),dy,w,cpf,
            gas_sensible_enthalpy(tf)-cpf*tf))
        _finite_temperature(tgnew)
        diffusivities={'H2O':water_diffusivity_air(tg,pnew),'CO2':co2_diffusivity_air(tg,pnew),
                       'O2':o2_diffusivity_air(tg,pnew)}
        gasnew={}
        for sp in REACTIVE_GAS_SPECIES:
            gamma=eps*rho*diffusivities[sp] if ENABLE_GAS_AXIAL_DIFFUSION else np.zeros(n)
            gasnew[sp]=back(_transport_cv(flow(gas[sp]),face,flow(gamma),
                flow(rates['S_'+sp+'_g']),np.zeros(n),inlet[sp],dy,w))
        if min(float(np.min(v)) for v in gasnew.values()) < -1.e-9 or np.max(sum(gasnew.values()))>1+1.e-8:
            raise RuntimeError('Species iteration outside [0,1]; retry smaller time step')
        if dt>0:
            tsnew=_solid_enthalpy_update(old['Ts'],ts,old['solid'],newsolid,tgnew,
                eps,hv,rates['q_solid']-sg,dt,dy,mask)
        else: tsnew=ts.copy()
        _finite_temperature(tsnew)
        bedout=float(flow(tgnew)[-1])
        if sgn<0:
            machineout,grategas,qgrate,_=solve_gas_through_grate(bedout,tb,grateG,dp,sgn)
        else: machineout=bedout
        tbnew=_grate_update_exact(old['Tgrate'],tb,qgrate,dt) if dt>0 else tb.copy()
        _finite_temperature(tbnew)
        errT=max(float(np.max(abs(tgnew-tg))),float(np.max(abs(tsnew-ts))),float(np.max(abs(tbnew-tb))))
        errY=max(float(np.max(abs(gasnew[k]-gas[k]))) for k in gas)
        qgs=hv*(tgnew-tsnew)
        hgflux=face[-1]*gas_sensible_enthalpy(bedout)-face[0]*gas_sensible_enthalpy(bedin)
        gasres=float(hgflux-np.dot(w,-qgs+rates['q_gas']+sg))
        storage=(float(np.dot(w,solid_bulk_density(newsolid)*solid_sensible_enthalpy(tsnew)-
            solid_bulk_density(old['solid'])*solid_sensible_enthalpy(old['Ts'])))/dt if dt>0 else 0.)
        solidres=storage-float(np.dot(w,qgs+rates['q_solid']-sg)) if dt>0 else 0.
        steelmass=(1-GRATE_POROSITY)*GRATE_STEEL_DENSITY_KG_M3*GRATE_THICKNESS_M/len(tb)
        steelstore=float(steelmass*np.sum(_steel_enthalpy(tbnew)-_steel_enthalpy(old['Tgrate']))/dt) if dt>0 else 0.
        steelres=steelstore-float(np.sum(qgrate)) if dt>0 else 0.
        scale=max(abs(float(hgflux)),abs(storage),abs(float(np.dot(w,rates['q_solid']))),1.e4)
        balance=max(abs(gasres),abs(solidres),abs(steelres))/scale
        if errT<COUPLED_STATE_TOL_K and errY<COUPLED_SPECIES_TOL and balance<BALANCE_REL_TOL:
            ts,tg,tb,gas=tsnew,tgnew,tbnew,gasnew
            break
        relax=.55
        ts=(1-relax)*ts+relax*tsnew
        tg=(1-relax)*tg+relax*tgnew
        tb=(1-relax)*tb+relax*tbnew
        gas={k:(1-relax)*gas[k]+relax*gasnew[k] for k in gas}
        pabs=pnew
    else:
        raise RuntimeError(f'Coupled iteration failed at x={x:.6f}, dt={dt}, dT={errT:.3g}, dY={errY:.3g}, balance={balance:.3g}')
    massres=float(np.dot(w,(solid_bulk_density(newsolid)-solid_bulk_density(old['solid']))/dt+
                          rates['S_gas_mass'])) if dt>0 else 0.
    machine_flux=float(face[-1]*gas_sensible_enthalpy(machineout)-face[0]*gas_sensible_enthalpy(tin))
    totalres=(storage+steelstore+machine_flux-float(np.dot(w,rates['q_gas']+rates['q_solid']))
              if dt>0 else gasres)
    species_residuals=[float(face[-1]*flow(gas[sp])[-1]-face[0]*inlet[sp]-
        np.dot(w,rates['S_'+sp+'_g'])) for sp in REACTIVE_GAS_SPECIES]
    epsnew=active_porosity(newsolid,eps_fixed)
    diagnostics=[x,dt,iteration+1,errT,errY,face[0],face[-1],gasres,solidres,steelres,
        totalres,balance,massres,dptotal-dpdrop*100,storage,steelstore,
        float(np.dot(w,qgs)),float(np.dot(w,rates['q_latent'])),
        float(np.dot(w,rates['q_magox'])),float(np.dot(w,rates['q_caco3']+rates['q_mgco3']))]+species_residuals
    state=dict(Ts=ts,Tg=tg,eps=epsnew,gas=gas,solid=newsolid,Ug=ug,p_gauge=p,p_abs=pnew,
        porous_drag=drag,Gmag=float(face[0]),G_local=g,S_gas_mass=rates['S_gas_mass'],
        q_gas_enthalpy=sg,gas_energy_residual=gasres,Tgrate=tb,Tg_grate=grategas,
        Tg_machine_in=float(tin),Tg_machine_out=float(machineout),Tg_bed_in=float(bedin),
        Tg_bed_out=float(bedout),dy=dy)
    heat=dict(q_gs=qgs,q_latent=rates['q_latent'],q_magox=rates['q_magox'],
        q_carbonate=rates['q_caco3']+rates['q_mgco3'])
    return state,diagnostics,heat


DIAGNOSTIC_NAMES=('x_m','dt_s','iterations','iteration_dT_K','iteration_dY',
    'G_in_kg_m2_s','G_out_kg_m2_s','gas_residual_W_m2','solid_residual_W_m2',
    'grate_residual_W_m2','total_residual_W_m2','balance_scaled_residual',
    'total_mass_residual_kg_m2_s','pressure_residual_Pa','bed_storage_W_m2',
    'grate_storage_W_m2','gas_to_solid_W_m2','latent_W_m2','oxidation_W_m2','carbonate_W_m2',
    'H2O_balance_kg_m2_s','CO2_balance_kg_m2_s','O2_balance_kg_m2_s')


def _run_fdm_full_reactions_impl(H,V_mps,dp_m,eps_fixed,n_time=N_TIME,ny=NY,dt=DT_DEFAULT,
                                 max_coupled_iter=MAX_COUPLED_ITER,initial_mass_fractions=None,
                                 reaction_pool=None,reaction_workers=1):
    if not ENABLE_GAS_CONSERVATIVE_COUPLING:
        raise ValueError('This corrected solver requires conservative gas coupling')
    if USE_DYNAMIC_POROSITY:
        raise ValueError('Dynamic bed porosity requires a calibrated intrapellet/interpellet model; use False')
    if H<=HEARTH_LAYER_THICKNESS_M or ny<4 or n_time<2 or dt<=0 or V_mps<=0:
        raise ValueError('Invalid geometry, speed or numerical settings')
    edges=cumulative_zone_times(V_mps,zone_lengths_from_base(ZONES))
    times=np.linspace(0.,edges[-1],n_time); pos=times*V_mps
    y=np.linspace(0,H,ny); dy=y[1]-y[0]; mask,active=hearth_and_pellet_masks(y)
    solid,c0=initialize_solid_inventories(ny,eps_fixed,initial_mass_fractions,yvec=y)
    eps=active_porosity(solid,eps_fixed)
    tin=site_inlet_temperature('UDD',0.)
    Ts_initial = np.full(ny, T_INIT, dtype=np.float64)
    Ts_initial[mask] = HEARTH_INITIAL_T_C + 273.15
    state=dict(Ts=Ts_initial,Tg=np.full(ny,T_INIT),eps=eps,solid=solid,
        gas={k:np.full(ny,inlet_gas_for_zone('UDD')[k]) for k in REACTIVE_GAS_SPECIES},
        p_abs=np.full(ny,P_OPERATING),G_local=np.full(ny,1.),
        Tgrate=np.full(GRATE_N_LAYERS,GRATE_INITIAL_T_C+273.15))
    state,d0,_=_coupled_step(state,c0,mask,'UDD',1,tin,site_bed_dp_mbar(0),dp_m,dy,H,0.,0.,eps_fixed,
                             max_coupled_iter,reaction_pool,reaction_workers)
    fields=allocate_sample_storage(ny,n_time)
    store_sample(fields,0,state,c0,dp_m,mask)
    sample=1; records=[]; layer_records=[]; rejected=0
    heights=[.1,.106,.118,.1+.1*(H-.1),.1+.5*(H-.1)]
    print('Solver:',SOLVER_VERSION,'ny=',ny,'dt=',dt,flush=True)
    print('Initial product/hearth bulk density:',float(solid_bulk_density(solid)[active].mean()),
          float(solid_bulk_density(solid)[mask].mean()),'kg/m3-bed',flush=True)
    for zone,t0,t1 in zip(ZONES,edges[:-1],edges[1:]):
        name,_,_,_,sgn,_,_=zone
        t=float(t0)
        print('Zone',name,'x=',t0*V_mps,'to',t1*V_mps,flush=True)
        while t<t1-1.e-10:
            step=min(dt,t1-t)
            old=state
            while True:
                x=(t+.5*step)*V_mps
                try:
                    state,diag,heat=_coupled_step(old,c0,mask,name,sgn,
                        site_inlet_temperature(name,x),site_bed_dp_mbar(x),dp_m,dy,H,x,
                        step,eps_fixed,max_coupled_iter,reaction_pool,reaction_workers)
                    break
                except RuntimeError:
                    rejected+=1; step*=.5
                    if step<MIN_ADAPTIVE_DT_S: raise
            records.append(diag)
            for height in heights:
                row=[(t+step)*V_mps,height,float(np.interp(height,y,state['Ts'])-273.15),
                     float(np.interp(height,y,state['solid']['H2O_L'])),
                     float(np.interp(height,y,conversion_from_inventory(state['solid']['Fe3O4'],c0['Fe3O4'])))]
                row += [float(np.interp(height,y,heat[k])) for k in ('q_gs','q_latent','q_magox','q_carbonate')]
                layer_records.append(row)
            end=t+step
            while sample<n_time and times[sample]<=end+1.e-9:
                theta=float(np.clip((times[sample]-t)/step,0,1))
                sampled=interpolate_state(old,state,theta)
                if abs(t-t0)<1.e-10 and t0>0:
                    for key in ('Tg','gas','Ug','p_gauge','p_abs','porous_drag','Gmag','G_local',
                                'S_gas_mass','q_gas_enthalpy','gas_energy_residual','Tg_grate',
                                'Tg_machine_in','Tg_machine_out','Tg_bed_in','Tg_bed_out'):
                        sampled[key]=state[key]
                sampled['dy']=dy
                store_sample(fields,sample,sampled,c0,dp_m,mask)
                sample+=1
            t=end
    comp=normalized_initial_mass_fractions(initial_mass_fractions)
    result=dict(pos=pos.astype(np.float32),times=times.astype(np.float32),yvec=y.astype(np.float32),
        grate_yvec=grate_layer_center_coordinates().astype(np.float32),
        initial_component_names=np.array(SOLID_COMPONENTS),initial_mass_fractions=np.array([comp[k] for k in SOLID_COMPONENTS]),
        initial_component_sum=np.array([sum(comp.values())]),bed_height_m=np.array([H]),
        hearth_thickness_m=np.array([.1]),product_pellet_height_m=np.array([H-.1]),
        hearth_initial_temperature_C=np.array([HEARTH_INITIAL_T_C]),
        product_initial_temperature_C=np.array([T_INIT-273.15]),
        grate_initial_temperature_C=np.array([GRATE_INITIAL_T_C]),
        is_hearth_node=mask.astype(np.uint8),is_product_pellet_node=active.astype(np.uint8),
        eta_product=np.where(active,(y-.1)/(H-.1),-1),pellet_diameter_m=np.array([dp_m]),
        bed_porosity=np.array([eps_fixed]),grate_speed_m_per_s=np.array([V_mps]),
        grate_speed_m_per_min=np.array([60*V_mps]),grate_thickness_m=np.array([GRATE_THICKNESS_M]),
        htc_model_product=np.array([gas_solid_htc_model_name()]),htc_model_hearth=np.array([hearth_gas_solid_htc_model_name()]),
        gas_solver_model=np.array([SOLVER_VERSION]),solver_version=np.array([SOLVER_VERSION]),gas_enthalpy_reference_K=np.array([GAS_ENTHALPY_REFERENCE_K]),
        step_diagnostics=np.array(records),step_diagnostic_names=np.array(DIAGNOSTIC_NAMES),
        layer_diagnostics=np.array(layer_records),rejected_steps=np.array([rejected]),**fields)
    result['single_case_reaction_workers']=np.array([reaction_workers],dtype=np.int32)
    print('Accepted/retried steps:',len(records),rejected,flush=True)
    print('Maximum scaled balance residual:',np.max(result['step_diagnostics'][:,11]),flush=True)
    return result


def run_fdm_full_reactions(H,V_mps,dp_m,eps_fixed,n_time=N_TIME,ny=NY,dt=DT_DEFAULT,
                           max_coupled_iter=MAX_COUPLED_ITER,initial_mass_fractions=None,
                           reaction_workers=1):
    workers = min(int(reaction_workers), int(ny))
    if workers < 1:
        raise ValueError('reaction_workers must be >= 1')
    args = (H,V_mps,dp_m,eps_fixed,n_time,ny,dt,max_coupled_iter,
            initial_mass_fractions)
    if workers == 1:
        return _run_fdm_full_reactions_impl(*args)
    flags = {key: globals()[key] for key in _REACTION_WORKER_FLAGS}
    print(f'Single-case reaction workers: {workers} processes', flush=True)
    with ProcessPoolExecutor(max_workers=workers,
                             initializer=_initialize_reaction_worker,
                             initargs=(flags,)) as pool:
        return _run_fdm_full_reactions_impl(*args,reaction_pool=pool,
                                            reaction_workers=workers)


def save_coupled_diagnostics(result,output_dir):
    output_dir=Path(output_dir)
    np.savetxt(output_dir/'15_coupled_step_balance.csv',result['step_diagnostics'],delimiter=',',
               header=','.join(DIAGNOSTIC_NAMES),comments='')
    np.savetxt(output_dir/'16_product_layer_heat_budget.csv',result['layer_diagnostics'],delimiter=',',
        header='x_m,y_m,Ts_C,water_kg_m3,X_magnetite,q_gs_W_m3,q_latent_W_m3,q_magox_W_m3,q_carbonate_W_m3',comments='')
    np.savez_compressed(output_dir/'complete_result.npz',**result)
    a=result['step_diagnostics']
    with (output_dir/'17_zone_heat_integrals.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f)
        writer.writerow(['zone','bed_storage_MJ_m2','grate_storage_MJ_m2','gas_to_solid_MJ_m2',
            'latent_MJ_m2','oxidation_MJ_m2','carbonate_MJ_m2','total_residual_MJ_m2'])
        for name,xa,xb in DISPLAY_ZONES:
            sel=(a[:,0]>=xa)&(a[:,0]<xb)
            totals=np.sum(a[sel,14:20]*a[sel,1,None],axis=0)/1.e6
            residual=np.sum(a[sel,10]*a[sel,1])/1.e6
            writer.writerow([name,*totals,residual])

    fig,ax=plt.subplots(2,1,figsize=(12,7),sharex=True)
    a=result['step_diagnostics']
    for col,label in [(7,'Gas'),(8,'Pellets'),(9,'Grate'),(10,'Total')]:
        ax[0].plot(a[:,0],a[:,col],label=label,lw=1)
    ax[0].set_ylabel('Energy residual (W/m²)'); ax[0].legend()
    ax[1].plot(a[:,0],a[:,11]); ax[1].set_ylabel('Scaled residual (-)')
    ax[1].set_xlabel('Furnace position (m)')
    fig.tight_layout();fig.savefig(output_dir/'15_coupled_step_balance.png',dpi=180);plt.close(fig)



def plot_product_pellet_bottom_temperature(result, output_dir):
    y=np.asarray(result['yvec']);x=np.asarray(result['pos']);T=np.asarray(result['Ts'])-273.15
    heights=[.1,.106,.118,product_y(result,.1)]
    labels=['Interface','Product +6 mm','Product +18 mm','Product eta=0.1']
    curves=[interpolate_field_history_at_height(y,T,h)[0] for h in heights]
    fig,ax=plt.subplots(figsize=(13,6))
    for z,label in zip(curves,labels): ax.plot(x,z,label=label)
    ax.axhline(1000,color='red',ls=':',label='1000 C reference')
    ax.set_xlabel('Furnace position (m)');ax.set_ylabel('Solid temperature (°C)')
    ax.legend();_add_zone_guides(ax);fig.tight_layout()
    fig.savefig(Path(output_dir)/'03e_product_pellet_bottom_temperature.png',dpi=200);plt.close(fig)
    np.savetxt(Path(output_dir)/'03e_product_pellet_bottom_temperature.csv',np.column_stack([x]+curves),
        delimiter=',',header='x_m,interface_C,product_plus6mm_C,product_plus18mm_C,product_eta01_C',comments='')


def save_run_configuration(out):
    config={k:v for k,v in globals().items() if k.isupper() and isinstance(v,(int,float,str,bool,type(None)))}
    config['actual_reaction_switches']={k: bool(ENABLE_CHEMICAL_REACTIONS and globals()[k]) for k in
        ['ENABLE_DRYING_REACTION','ENABLE_CONDENSATION_REACTION','ENABLE_CACO3_CALCINATION',
         'ENABLE_MGCO3_CALCINATION','ENABLE_MAGNETITE_OXIDATION']}
    config['initial_mass_fractions']=normalized_initial_mass_fractions()
    config['notes']=['Density defaults are uncalibrated true-mixture approximations.',
        'CV inlet uses a prescribed total enthalpy/species flux; endpoint cell value may differ.',
        'Chemistry correlations and constant reaction enthalpies require independent calibration.',
        'CZ1/CZ2/CZ3 applied pressure scales default to 1.00/2.50/2.50.']
    Path(out,'run_configuration.json').write_text(json.dumps(config,indent=2,ensure_ascii=False),encoding='utf-8')

if __name__ == "__main__":
    if "--dataset" in sys.argv:
        sys.argv.remove("--dataset")
        main()
    else:
        parser=argparse.ArgumentParser(description="Conservative coupled straight-grate FDM")
        parser.add_argument("--ny",type=int,default=NY)
        parser.add_argument("--dt",type=float,default=DT_DEFAULT)
        parser.add_argument("--n-time",type=int,default=N_TIME)
        parser.add_argument("--workers",type=int,default=4,
            help="现场单算例每个耦合迭代并行计算局部反应的进程数")
        parser.add_argument("--no-plots",action="store_true")
        parser.add_argument("--plots-only",action="store_true",
            help="Reuse complete_result.npz in output-dir and regenerate all plots without solving")
        parser.add_argument("--resume-plots",action="store_true",
            help="After the original 09_*.png failure, resume only remaining validation plots from complete_result.npz")
        parser.add_argument("--temperature-validation-only",action="store_true",
            help="Reload complete_result.npz and regenerate only 04/05/06/07 temperature validation outputs at corrected TE coordinates")
        parser.add_argument("--all-reactions-off",action="store_true")
        parser.add_argument("--no-oxidation-heat",action="store_true")
        parser.add_argument("--output-dir", default=str(DEFAULT_RESULT_DIR),
            help="结果目录。默认在本 .py 文件同级创建 fdm_corrected_results；相对路径按本代码目录解析")
        args=parser.parse_args()
        if args.workers < 1:
            parser.error("--workers must be at least 1")
        NY,DT_DEFAULT,N_TIME=args.ny,args.dt,args.n_time
        if args.all_reactions_off: ENABLE_CHEMICAL_REACTIONS=False
        if args.no_oxidation_heat: MAGOX_HEAT_FACTOR=0.
        out = resolve_output_dir(args.output_dir)
        plot_modes = (args.plots_only, args.resume_plots, args.temperature_validation_only)
        if any(plot_modes):
            if args.no_plots or sum(bool(v) for v in plot_modes) > 1:
                parser.error("--plots-only, --resume-plots, --temperature-validation-only and --no-plots are mutually exclusive")
            archive=out/"complete_result.npz"
            if not archive.is_file():
                parser.error(f"Cannot find saved result: {archive}")
            print("Reloading prior solution (no recalculation):",archive,flush=True)
            with np.load(archive,allow_pickle=False) as saved:
                result={name: saved[name] for name in saved.files}
            mandatory=("pos","yvec","Ts","Tg","p_gauge","step_diagnostics")
            missing=[key for key in mandatory if key not in result]
            if missing:
                parser.error(f"Saved NPZ lacks required fields: {missing}")
        else:
            result=run_fdm_full_reactions(H_BED,V_MPS,DP_M,EPS_INIT,ny=NY,
                                          dt=DT_DEFAULT,n_time=N_TIME,
                                          reaction_workers=args.workers)
            out = ensure_output_dir(out)
            save_coupled_diagnostics(result,out)
            save_run_configuration(out)
        if args.temperature_validation_only:
            plot_site_te_comparison(result, out)
            plot_windbox_temperature_comparison_and_error(result, out)
            plot_upper_hood_temperature_comparison(result, out)
        elif args.resume_plots:
            plot_pressure_drop_validation(result,out)
            plot_windbox_humidity_comparison_and_error(result,out)
            plot_product_pellet_bottom_temperature(result,out)
            save_conservative_gas_balance_diagnostics(result,out)
        elif not args.no_plots:
            save_pellet_temperature_statistics(result,out)
            save_site_validation_visualizations(result,out)
            plot_product_pellet_bottom_temperature(result,out)
            save_conservative_gas_balance_diagnostics(result,out)
        print("Results:",out)
