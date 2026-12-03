"""Axisymmetric pilot-scale iron ore pellet-bed simulation

A staggered-grid finite difference model couples gas flow with separate gas
and solid temperatures, species transport, and the enabled reactions.
The supplied cases cover a pilot-furnace induration cycle, heat transfer in
a bed of fired pellets, and the original user-defined configuration.

References

- Ergun S. 1952. Fluid flow through packed columns. Chemical Engineering
  Progress. 48(2):89–94.
- Fjällborg Ö, Andersson C, Marjavaara D, Sandeep Kumar TK, Dahlin A. 2026.
  Experimental and numerical evaluation of convective heat transfer correlations
  in a packed bed of iron ore pellets. International Journal of Heat and Mass
  Transfer. 257:128217. https://doi.org/10.1016/j.ijheatmasstransfer.2025.128217.
- Razavi SS, Keshavarz Alamdari E. 2025. Induration behavior of iron ore
  pellets in a pilot-scale packed bed furnace: a computational fluid
  dynamics approach. International Journal of Iron and Steel Society of
  Iran. 22(2):1–12. https://doi.org/10.22034/IJISSI.2026.549886.1221.
- Wakao N, Kaguei S, Funazkri T. 1979. Effect of fluid dispersion coefficients
  on particle-to-fluid heat transfer coefficients in packed beds. Chemical
  Engineering Science. 34(3):325–336. https://doi.org/10.1016/0009-2509(79)85064-2.

The induration-cycle comparisons use the Razavi and Keshavarz Alamdari
temperature and conversion results. The heat-transfer case uses the
Fjällborg et al. inlet schedule and the digitized 300 °C temperature data.
Their Table 1 provides the packed-bed heat-transfer correlations used
in that case, including the Rowe–Claxton and modified Ranz–Marshall options.

Commands

Use Python 3.10 or later.

    python -m pip install numpy scipy matplotlib
    python pilot_bed_fdm_literature.py --help
    python pilot_bed_fdm_literature.py --case razavi --mesh-only
    python pilot_bed_fdm_literature.py --case razavi --no-field-plots
    python pilot_bed_fdm_literature.py --case fjallborg --end-time 1800 --no-field-plots
    python pilot_bed_fdm_literature.py --case all --no-field-plots

Use --output PATH to select the results directory. The default is
results_literature_refined beside the script. The SciPy solver is the
default. For the optional PARDISO backend, install pypardiso and
mkl-service, then add --solver pardiso --threads N.

Outputs

- case_conditions.json records the case setup and model inputs.
- probes.csv contains transient probe values, flow and balance diagnostics.
- snapshots.npz contains the mesh and time-resolved gas and solid fields.
- Literature comparisons include temperature curves and error metrics,
  plus conversion or pressure-drop comparisons when available for the case.
- Plot output includes the mesh, probe histories, comparison plots, and
  field snapshots. --no-field-plots skips the per-time field plots.
  --mesh-only writes the case setup and the mesh plot.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
from scipy.sparse import bmat, coo_matrix, csr_matrix, diags
from scipy.sparse.linalg import spsolve


P_OPERATING = 101325.0
R_AIR = 287.0
R_UNIV = 8.314462618
MW_H2O = 0.01801528
MW_AIR = 0.0289652
MW_CO2 = 0.0440095
MW_O2 = 0.0319988
MW_N2 = 0.0280134
MW_AR = 0.039948
MW_FE = 0.055845
MW_FEO = MW_FE + 0.5 * MW_O2
MW_FE3O4 = 0.231533
MW_FE2O3 = (4.0 * MW_FE3O4 + MW_O2) / 6.0
MW_MGCO3 = 0.0843130
MW_MGO = 0.0403040
MW_CACO3 = 0.1000869
MW_CAO = 0.0560774
T_REF = 298.15
T_SOLID_INITIAL = 303.15
T_GAS_INITIAL = 303.15
GAS_SPECIES = ("H2O", "CO2", "O2")
SOLID_SPECIES = ("H2O_l", "Cr2O3", "Fe3O4", "Fe2O3", "Al2O3", "SiO2",
                 "MgCO3", "MgO", "CaCO3", "CaO")
WATER, CR2O3, FE3O4, FE2O3, AL2O3, SIO2, MGCO3, MGO, CACO3, CAO = range(10)
Y_SOLID_RAW = np.array([0.095, 0.148, 0.300, 0.027, 0.1338, 0.117, 0.0092, 0.170, 0.014, 0.0])
RHO_COMPONENT = np.array([1000.0, 5220.0, 5170.0, 5240.0, 3965.0,
                          2600.0, 2960.0, 3580.0, 2710.0, 3340.0])
Y_UDF_GREEN_RAW = np.array([0.095, 0.003906, 0.613331, 0.242632, 0.002525,
                            0.035312, 0.008029, 0.0, 0.003455, 0.0])
RAZAVI_INLET_FEO_DRY_MASS_FRACTION = 0.2113
RAZAVI_FIRED_ASSAY = 0.01 * np.array([
    [66.81, 4.00], [66.96, 3.84], [66.93, 3.12],
    [66.90, 2.78], [66.51, 2.53], [66.95, 2.93],
])
REGION_NAMES = ("wind_box", "hearth_layer", "pellet_zone", "upper_hood")
DRY_AIR = (0.0, 0.0, 0.21 * MW_O2 / (0.21 * MW_O2 + 0.79 * MW_N2))
STAGE_TIMES = (120.0, 300.0, 780.0, 900.0, 1200.0)
FJALLBORG_TIME = np.array([0., 35., 1800., 1835., 3600., 3635., 5400.])
FJALLBORG_INLET_K = 273.15 + np.array([25., 300., 300., 500., 500., 700., 700.])
FJALLBORG_INLET_MOL_PCT = np.array([
    [76.8, 18.3, 2.6, 1.4, 0.9],
    [76.3, 16.6, 3.8, 2.4, 0.9],
    [75.9, 14.9, 5.0, 3.3, 0.9],
])
FJALLBORG_HTC_LABELS = {
    "wakao": "Wakao–Funazkri",
    "rowe-claxton": "Rowe–Claxton",
    "modified-ranz-marshall": "Modified Ranz–Marshall",
}
FJALLBORG_CP_MODELS = ("fdm", "constant-650")
FJALLBORG_REFERENCE_CP = 650.0
FIELD_INTERVAL_S = 15
DEFAULT_PARDISO_THREADS = 24


@dataclass(frozen=True)
class Config:
    radius: float = 0.1325
    heights: tuple[float, float, float, float] = (0.15, 0.10, 0.35, 0.10)
    nr: int = 48
    dz: float = 0.005
    radial_stretch: float = 1.35
    pellet_diameter: float = 0.012
    hearth_diameter: float = 0.012
    sphere_factor: float = 1.0
    dt: float = 0.5
    end_time: float = 1500.0
    tol: float = 5.0e-5
    max_iter: int = 30
    heating_pressure: float = 5510.0
    cooling_pressure: float = 6020.0
    heating_y: tuple[float, float, float] = DRY_AIR
    cooling_y: tuple[float, float, float] = DRY_AIR
    initial_y: tuple[float, float, float] = DRY_AIR
    initial_gas_temperature_k: float = T_GAS_INITIAL
    initial_solid_temperature_k: float = T_SOLID_INITIAL
    initial_water: float | None = None
    drying: bool = True
    condensation: bool = True
    calcination_ca: bool = True
    calcination_mg: bool = True
    oxidation: bool = True
    case: str = "original"
    bed_voidage: float | None = None
    hearth_voidage: float | None = None
    pellet_porosity: float | None = None
    inlet_mass_flow_kg_s: float | None = None
    fjallborg_htc: str = "modified-ranz-marshall"
    fjallborg_cp: str = "fdm"

    def validate(self):
        physical = (self.radius, self.dz, self.radial_stretch, *self.heights,
                    self.pellet_diameter, self.hearth_diameter, self.sphere_factor,
                    self.heating_pressure, self.cooling_pressure, self.dt, self.end_time, self.tol)
        if len(self.heights) != 4 or not np.isfinite(physical).all():
            raise ValueError("请给出四段高度和有限的模型参数。")
        if self.nr < 3 or self.dz <= 0 or self.radius <= 0 or min(self.heights) < 0 or self.heights[2] <= 0:
            raise ValueError("网格需要 nr >= 3，轴向步长、半径和球团层厚度须大于零。")
        if self.dt <= 0 or self.end_time <= 0 or self.tol <= 0 or self.max_iter < 3:
            raise ValueError("时间、收敛容差和迭代次数须为有效正值。")
        if min(self.radial_stretch, self.pellet_diameter, self.hearth_diameter,
               self.sphere_factor, self.heating_pressure, self.cooling_pressure) <= 0:
            raise ValueError("网格拉伸指数、粒径、球形度及进气压力须大于零。")
        for fractions in (self.heating_y, self.cooling_y, self.initial_y):
            if (len(fractions) != 3 or not np.isfinite(fractions).all()
                    or min(fractions) < 0 or sum(fractions) > 1.0):
                raise ValueError("进气和初始组分须按 H2O、CO2、O2 给出湿基质量分数。")
        if self.initial_water is not None and not 0.0 <= self.initial_water < 1.0:
            raise ValueError("初始湿基含水率须在 [0, 1) 内。")
        if self.case in ("razavi", "fjallborg") and self.initial_water not in (None, 0.0):
            raise ValueError("Razavi 预干球和 Fjällborg 成品球使用零初始自由水。")
        for t in (self.initial_gas_temperature_k, self.initial_solid_temperature_k):
            if not 250.0 <= t <= 2200.0:
                raise ValueError("初始气固温度须在物性适用的 250–2200 K 内。")
        for eps in (self.bed_voidage, self.hearth_voidage):
            if eps is not None and not 0.0 < eps < 1.0:
                raise ValueError("床层空隙率须在 (0, 1) 内。")
        if self.pellet_porosity is not None and not 0.0 < self.pellet_porosity < 1.0:
            raise ValueError("颗粒孔隙率须在 (0, 1) 内。")
        if self.inlet_mass_flow_kg_s is not None and (
            not math.isfinite(self.inlet_mass_flow_kg_s) or self.inlet_mass_flow_kg_s <= 0
        ):
            raise ValueError("进气质量流量须为有限正数。")
        if self.case == "fjallborg":
            if self.inlet_mass_flow_kg_s is None:
                raise ValueError("Fjällborg 工况需要指定入口质量流量。")
            if self.fjallborg_htc not in FJALLBORG_HTC_LABELS or self.fjallborg_cp not in FJALLBORG_CP_MODELS:
                raise ValueError("请为 Fjällborg 工况选择有效的换热关联式和固相比热模型。")


def fired_pellet_mass_fractions():
    mass = Y_UDF_GREEN_RAW.copy()
    mass[FE2O3] += mass[FE3O4] * (6.0 * MW_FE2O3 / (4.0 * MW_FE3O4))
    mass[MGO] += mass[MGCO3] * (MW_MGCO3 - MW_CO2) / MW_MGCO3
    mass[CAO] += mass[CACO3] * MW_CAO / MW_CACO3
    mass[[WATER, FE3O4, MGCO3, CACO3]] = 0.0
    return mass / mass.sum()


def razavi_dry_mass_fractions():
    mag_from_feo = MW_FE3O4 / MW_FEO
    initial_magnetite = RAZAVI_INLET_FEO_DRY_MASS_FRACTION * mag_from_feo
    final_iron, final_feo = RAZAVI_FIRED_ASSAY.T
    final_magnetite = final_feo * mag_from_feo
    oxygen_per_magnetite = MW_O2 / (4.0 * MW_FE3O4)
    fired_mass = ((1.0 + oxygen_per_magnetite * initial_magnetite)
                  / (1.0 + oxygen_per_magnetite * final_magnetite))
    initial_iron = float(np.mean(final_iron * fired_mass))
    magnetite_iron = initial_magnetite * (3.0 * MW_FE / MW_FE3O4)
    initial_hematite = (initial_iron - magnetite_iron) / (2.0 * MW_FE / MW_FE2O3)
    gangue = fired_pellet_mass_fractions()
    gangue[FE2O3] = 0.0
    mass = gangue * ((1.0 - initial_magnetite - initial_hematite) / gangue.sum())
    mass[FE3O4] = initial_magnetite
    mass[FE2O3] = initial_hematite
    return mass


def initial_pellet_mass_fractions(config):
    if config.case == "razavi":
        return razavi_dry_mass_fractions()
    if config.case == "fjallborg":
        return fired_pellet_mass_fractions()
    mass = Y_SOLID_RAW / Y_SOLID_RAW.sum()
    if config.initial_water is not None:
        mass[1:] *= (1.0 - config.initial_water) / (1.0 - mass[WATER])
        mass[WATER] = config.initial_water
    return mass


@dataclass(frozen=True)
class Boundary:
    p_bottom: float
    p_top: float
    t_bottom: float
    t_top: float
    gas_y: tuple[float, float, float]
    cooling: bool
    inlet_mass_flow_kg_s: float | None = None


def fjallborg_gas_mass_fractions():
    mass = FJALLBORG_INLET_MOL_PCT * np.array([MW_N2, MW_O2, MW_H2O, MW_CO2, MW_AR])
    return mass[:, [2, 3, 1]] / mass.sum(axis=1, keepdims=True)


_FJALLBORG_GAS = fjallborg_gas_mass_fractions()
_FJALLBORG_GAS_AT_KNOTS = np.vstack((DRY_AIR, _FJALLBORG_GAS[[0, 0, 1, 1, 2, 2]]))


def boundary_at(time_s, config):
    if config.case == "fjallborg":
        inlet_t = float(np.interp(time_s, FJALLBORG_TIME, FJALLBORG_INLET_K))
        inlet_y = tuple(float(np.interp(time_s, FJALLBORG_TIME, y))
                        for y in _FJALLBORG_GAS_AT_KNOTS.T)
        return Boundary(0.0, 0.0, T_REF, inlet_t, inlet_y, False, config.inlet_mass_flow_kg_s)
    if time_s < 900.0:
        if time_s < 120.0:
            inlet_t = 973.0
        elif time_s < 300.0:
            inlet_t = 973.0 + (time_s - 120.0) * 500.0 / 180.0
        elif time_s < 780.0:
            inlet_t = 1473.0
        else:
            inlet_t = 1273.0
        outlet_backflow_t = 298.0 if config.case == "razavi" else 1273.0
        return Boundary(0.0, config.heating_pressure, outlet_backflow_t, inlet_t,
                        config.heating_y, False)
    inlet_t = 1273.0 - 975.0 * min((time_s - 900.0) / 300.0, 1.0)
    return Boundary(config.cooling_pressure, 0.0, inlet_t, 298.0,
                    config.cooling_y, True)


@dataclass
class Grid:
    rf: np.ndarray
    zf: np.ndarray
    r: np.ndarray | None = None
    z: np.ndarray | None = None

    def __post_init__(self):
        if self.r is None:
            self.r = 0.5 * (self.rf[1:] + self.rf[:-1])
        if self.z is None:
            self.z = 0.5 * (self.zf[1:] + self.zf[:-1])
        self.dr = np.diff(self.rf)
        self.dz = np.diff(self.zf)
        self.shape = (self.z.size, self.r.size)
        self.size = self.z.size * self.r.size
        self.ids = np.arange(self.size).reshape(self.shape)
        annulus = np.pi * np.diff(self.rf**2)
        self.area_r = 2.0 * np.pi * self.dz[:, None] * self.rf
        self.area_z = np.broadcast_to(annulus, (self.zf.size, self.r.size))
        self.volume = self.dz[:, None] * annulus
        self.left = np.r_[self.ids[:, :-1].ravel(), self.ids[:-1, :].ravel()]
        self.right = np.r_[self.ids[:, 1:].ravel(), self.ids[1:, :].ravel()]
        self.off_diagonal_rows = np.r_[self.left, self.right]
        self.off_diagonal_cols = np.r_[self.right, self.left]

    def matrix(self, flux_r, flux_z, coefficient=None, cut_z=None):
        mass_flux = np.r_[flux_r[:, 1:-1].ravel(), flux_z[1:-1, :].ravel()]
        if coefficient is None:
            conductance = 0.0
        else:
            coeff = np.broadcast_to(coefficient, self.shape)
            gr = self.area_r[:, 1:-1] / (
                (self.rf[1:-1] - self.r[:-1]) / coeff[:, :-1]
                + (self.r[1:] - self.rf[1:-1]) / coeff[:, 1:]
            )
            gz = self.area_z[1:-1, :] / (
                (self.zf[1:-1] - self.z[:-1])[:, None] / coeff[:-1, :]
                + (self.z[1:] - self.zf[1:-1])[:, None] / coeff[1:, :]
            )
            if cut_z is not None:
                gz[cut_z - 1, :] = 0.0
            conductance = np.r_[gr.ravel(), gz.ravel()]
        fwd = np.maximum(mass_flux, 0.0) + conductance
        bwd = np.maximum(-mass_flux, 0.0) + conductance
        diagonal = np.bincount(self.left, fwd, minlength=self.size)
        diagonal += np.bincount(self.right, bwd, minlength=self.size)
        off = csr_matrix((np.r_[-bwd, -fwd],
                          (self.off_diagonal_rows, self.off_diagonal_cols)),
                         shape=(self.size, self.size))
        return off + diags(diagonal, format="csr")

    def zeros_flux(self):
        return np.zeros_like(self.area_r), np.zeros_like(self.area_z)

    def divergence(self, flux_r, flux_z):
        return np.diff(flux_r, axis=1) + np.diff(flux_z, axis=0)


def voidage(radius, bed_radius, dp, *, use_literature_profile=False):
    s = (bed_radius - radius) / dp
    eps0 = 0.379 + 0.078 / (max(2.0 * bed_radius / dp, 1.800001) - 1.8)
    near = 2.14 * s**2 - 2.53 * s + 1.0
    far = (eps0 + 0.29 * np.exp(-0.6 * s) * np.cos(2.3 * np.pi * (s - 10.16))
           + 0.15 * np.exp(-0.9 * s))
    eps = np.where(s <= 0.637, near, far)
    if use_literature_profile:
        return eps
    return np.clip(eps, 0.26, 0.80)


def gas_density(t):
    return P_OPERATING / (R_AIR * np.clip(t, 250.0, 2200.0))


def gas_viscosity(t):
    t = np.clip(t, 250.0, 2200.0)
    return 1.72e-5 * (t / 273.15)**1.5 * 386.15 / (113.0 + t)


def gas_conductivity(t):
    t = np.clip(t, 250.0, 2200.0)
    return 0.0021 * t**1.5 / (123.6 + t)


def gas_cp(t):
    t = np.clip(t, 250.0, 2200.0)
    return 881.0 + 0.31 * t - 7.98e-5 * t**2


def gas_enthalpy(t):
    return (881.0 * (t - T_REF) + 0.155 * (t**2 - T_REF**2)
            - (7.98e-5 / 3.0) * (t**3 - T_REF**3))


def packed_bed_nusselt(reynolds, prandtl, void_fraction, correlation):
    if correlation == "wakao":
        return 2.0 + 1.1 * reynolds**0.6 * np.cbrt(prandtl)
    if correlation == "rowe-claxton":
        ratio = 4.65 * np.maximum(reynolds, 1.0e-12)**(-0.28)
        n = (2.0 + ratio) / (3.0 * (1.0 + ratio))
        a = 2.0 / (1.0 - np.cbrt(1.0 - void_fraction))
        b = 2.0 / (3.0 * void_fraction)
        return a + b * reynolds**n * prandtl**(2.0 / 3.0)
    if correlation == "modified-ranz-marshall":
        return 2.0 + 0.6 * np.sqrt(reynolds / void_fraction) * np.cbrt(prandtl)
    raise ValueError(f"未知的床层换热关联式 {correlation!r}。")


def solid_cp(t, constant_cp=None):
    if constant_cp is not None:
        return np.full_like(t, constant_cp, dtype=float)
    t = np.clip(t, 250.0, 2200.0)
    return np.where(t <= 950.15, 341.6 + 1.324 * t - 4.032e-4 * t**2,
                    np.where(t <= 1050.15, 1111.0, 999.0 + 0.0461 * t))


def solid_enthalpy(t, constant_cp=None):
    if constant_cp is not None:
        return constant_cp * (t - T_REF)

    def low_primitive(temperature):
        return 341.6 * temperature + 0.662 * temperature**2 - 1.344e-4 * temperature**3

    t1, t2 = 950.15, 1050.15
    h1 = low_primitive(t1)
    h2 = h1 + 1111.0 * (t2 - t1)
    h = np.where(t <= t1, low_primitive(t),
                 np.where(t <= t2, h1 + 1111.0 * (t - t1),
                          h2 + 999.0 * (t - t2) + 0.02305 * (t**2 - t2**2)))
    return h - low_primitive(T_REF)


def solid_conductivity(t, scale):
    t = np.clip(t, 250.0, 2200.0)
    return np.clip(scale * (19.8 - 0.047 * t + 4.15e-5 * t**2 - 1.23e-8 * t**3),
                   0.05, 20.0)


def molecular_diffusivities(t, p_gauge):
    t = np.clip(t, 250.0, 2200.0)
    p_abs = np.clip(P_OPERATING + p_gauge, 2.0e4, 3.0e5)
    return np.stack((2.58e-5 * (t / 300.0)**1.75 * P_OPERATING / p_abs,
                     7.166e-10 * t**1.75 * P_OPERATING / p_abs,
                     9.45e-5 * t**1.75 / p_abs))


@dataclass
class State:
    tg: np.ndarray
    ts: np.ndarray
    y: np.ndarray
    c: np.ndarray
    bulk: np.ndarray
    p: np.ndarray
    ur: np.ndarray
    uz: np.ndarray


@dataclass
class Reaction:
    gas: np.ndarray
    solid: np.ndarray
    q_g: np.ndarray
    q_s: np.ndarray

    @property
    def mass(self):
        return self.gas.sum(axis=0)


@dataclass
class StepInfo:
    iterations: int
    mass_error: float
    energy_error: float
    flow_bottom: float
    flow_top: float
    gas_residual: float


class StepFailure(RuntimeError):
    pass


def print_elapsed(message, started_at):
    elapsed_min = (perf_counter() - started_at) / 60.0
    print(f"{message}  累计耗时 {elapsed_min:.2f} 分钟", flush=True)


@contextmanager
def configured_sparse_solver(backend, threads, *, started_at=None):
    if started_at is None:
        started_at = perf_counter()
    if backend == "scipy":
        print_elapsed("Sparse solver: SciPy spsolve", started_at)
        yield spsolve
        return

    try:
        import mkl
        from pypardiso import PyPardisoSolver
    except (ImportError, OSError) as error:
        raise RuntimeError(
            "无法加载 PARDISO。请在运行此脚本的 Python 环境中执行 "
            "python -m pip install pypardiso mkl-service，或用 --solver scipy 运行参考工况。"
        ) from error

    solver = PyPardisoSolver(mtype=11)
    old_dynamic = mkl.get_dynamic()
    old_global_threads = mkl.get_max_threads()
    old_threads = mkl.domain_get_max_threads(domain="pardiso")
    has_solved = False

    def solve(matrix, rhs):
        nonlocal has_solved
        solution = solver.solve(matrix.tocsr(), rhs)
        has_solved = True
        return solution

    try:
        mkl.set_dynamic(False)
        mkl.set_num_threads(threads)
        mkl.domain_set_num_threads(threads, domain="pardiso")
        configured_threads = mkl.domain_get_max_threads(domain="pardiso")
        print_elapsed(f"Sparse solver: oneMKL PARDISO. Requested threads={threads}, "
                      f"configured threads={configured_threads}.", started_at)
        yield solve
    finally:
        try:
            if has_solved:
                solver.free_memory(everything=True)
        finally:
            mkl.set_num_threads(old_global_threads)
            mkl.domain_set_num_threads(old_threads, domain="pardiso")
            mkl.set_dynamic(old_dynamic)


class PackedBed:
    def __init__(self, config, *, solve_linear=spsolve):
        config.validate()
        self.config = config
        self.solve_linear = solve_linear
        self.solid_cp_constant = (
            FJALLBORG_REFERENCE_CP
            if config.case == "fjallborg" and config.fjallborg_cp == "constant-650"
            else None
        )
        cell_count = round if config.case == "original" else math.ceil
        counts = [max(1, cell_count(height / config.dz)) if height > 0.0 else 0
                  for height in config.heights]
        self.zone_counts = tuple(counts)
        heights = np.r_[0.0, np.cumsum(config.heights)]
        zf = np.concatenate([
            np.linspace(lo, hi, n + 1)[:-1]
            for lo, hi, n in zip(heights[:-1], heights[1:], counts)
        ] + [heights[-1:]])
        u = np.linspace(0.0, 1.0, config.nr + 1)
        rf = config.radius * (1.0 - (1.0 - u)**config.radial_stretch)
        self.grid = Grid(rf, zf)
        g = self.grid
        self.faces = heights
        i0, i1, i2 = np.cumsum(counts)[:3]
        self.hearth_slice = slice(i0, i1)
        self.solid_slice = slice(i0, i2)
        self.pellet_slice = slice(i1, i2)
        self.pellet_solid = slice(counts[1], counts[1] + counts[2])
        self.interface_s = counts[1] if config.case == "original" and counts[1] else None
        self.grid_s = Grid(rf, zf[i0:i2 + 1])
        self.grid_ur = Grid(g.r, zf, rf[1:-1], g.z)
        self.grid_uz = Grid(rf, np.r_[zf[0], g.z, zf[-1]], g.r, zf)
        self.zone = np.repeat(np.arange(len(REGION_NAMES)), counts)
        self.eps = np.ones(g.shape)
        for zone, dp in ((1, config.hearth_diameter), (2, config.pellet_diameter)):
            if counts[zone]:
                self.eps[self.zone == zone] = voidage(
                    g.r, config.radius, dp, use_literature_profile=config.case == "razavi")
        if config.bed_voidage is not None:
            self.eps[self.zone == 2] = config.bed_voidage
        if config.hearth_voidage is not None:
            self.eps[self.zone == 1] = config.hearth_voidage
        self.dp_s = np.where(self.zone[self.solid_slice, None] == 1,
                             config.hearth_diameter, config.pellet_diameter)
        self.pellet_eps = self.eps[self.pellet_slice]
        self.solid_eps = self.eps[self.solid_slice]
        self.area_s = 6.0 * (1.0 - self.solid_eps) / (config.sphere_factor * self.dp_s)
        self.scale_s = np.where(self.zone[self.solid_slice, None] == 1, 1.0, 0.279)
        dp = np.where(self.zone[:, None] == 1, config.hearth_diameter, config.pellet_diameter)
        drag_diameter = config.sphere_factor * dp
        self.dv = 150.0 * (1.0 - self.eps)**2 / (self.eps**3 * drag_diameter**2)
        self.c2 = 3.5 * (1.0 - self.eps) / (self.eps**3 * drag_diameter)
        self.dv_r = self.radial_faces(self.dv)[:, 1:-1]
        self.c2_r = self.radial_faces(self.c2)[:, 1:-1]
        self.dv_z = self.axial_faces(self.dv, average_volume=True)
        self.c2_z = self.axial_faces(self.c2, average_volume=True)
        self.gas_zero_flux = g.zeros_flux()
        self.solid_zero_flux = self.grid_s.zeros_flux()

        self.y_solid = initial_pellet_mass_fractions(config)
        self.rho_pellet_material = 1.0 / np.sum(self.y_solid / RHO_COMPONENT)
        self.rho_pellet = self.rho_pellet_material * (1.0 - (config.pellet_porosity or 0.0))
        rho_s = self.rho_pellet
        self.hearth_y_solid = None
        self.rho_hearth = None
        if counts[1]:
            if config.case == "razavi":
                self.hearth_y_solid = fired_pellet_mass_fractions()
                self.rho_hearth = 1.0 / np.sum(self.hearth_y_solid / RHO_COMPONENT)
            else:
                self.rho_hearth = 1.0 / np.sum(Y_SOLID_RAW / (Y_SOLID_RAW.sum() * RHO_COMPONENT))
            rho_s = np.where(self.zone[self.solid_slice, None] == 1, self.rho_hearth, self.rho_pellet)
        self.thermal_mass_s = (1.0 - self.solid_eps) * rho_s
        self.c0 = self.y_solid[:, None, None] * (1.0 - self.pellet_eps) * self.rho_pellet
        self.cutoff = np.maximum(1.0e-8, 1.0e-6 * 0.69 * self.rho_pellet * self.y_solid)
        ids = g.ids[self.solid_slice].ravel()
        self.pick_solid = csr_matrix((np.ones(ids.size), (np.arange(ids.size), ids)),
                                     shape=(ids.size, g.size))
        self.grad_r, self.grad_z = self.pressure_gradient()

    def radial_faces(self, cell_value):
        g = self.grid
        fraction = (g.rf[1:-1] - g.r[:-1]) / np.diff(g.r)
        internal = cell_value[:, :-1] * (1.0 - fraction) + cell_value[:, 1:] * fraction
        return np.concatenate((cell_value[:, :1], internal, cell_value[:, -1:]), axis=1)

    def axial_faces(self, cell_value, average_volume=False):
        dz = self.grid.dz
        weight_lower = dz[1:] / (dz[:-1] + dz[1:])
        if average_volume:
            weight_lower = 1.0 - weight_lower
        w = weight_lower[:, None]
        internal = cell_value[:-1, :] * w + cell_value[1:, :] * (1.0 - w)
        return np.concatenate((cell_value[:1, :], internal, cell_value[-1:, :]))

    def pressure_gradient(self):
        g = self.grid
        area_r = g.area_r[:, 1:-1].ravel()
        idx_r = np.arange(area_r.size)
        grad_r = coo_matrix(
            (np.r_[-area_r, area_r],
             (np.r_[idx_r, idx_r], np.r_[g.ids[:, :-1].ravel(), g.ids[:, 1:].ravel()])),
            shape=(idx_r.size, g.size)).tocsr()

        area_z = g.area_z
        idx_z = np.arange(area_z.size).reshape(area_z.shape)
        grad_z = coo_matrix(
            (np.r_[-area_z[1:, :].ravel(), area_z[:-1, :].ravel()],
             (np.r_[idx_z[1:, :].ravel(), idx_z[:-1, :].ravel()],
              np.r_[g.ids.ravel(), g.ids.ravel()])),
            shape=(idx_z.size, g.size)).tocsr()
        return grad_r, grad_z

    def initial_state(self):
        g = self.grid
        cfg = self.config
        tg = np.full(g.shape, cfg.initial_gas_temperature_k)
        ts = np.full(self.grid_s.shape, cfg.initial_solid_temperature_k)
        y = np.broadcast_to(np.array(cfg.initial_y)[:, None, None], (3, *g.shape)).copy()
        rho_initial = gas_density(cfg.initial_gas_temperature_k)
        if cfg.inlet_mass_flow_kg_s is None:
            pressure = cfg.heating_pressure * np.clip(
                (g.z - self.faces[1]) / (self.faces[3] - self.faces[1]), 0.0, 1.0)
            p = np.broadcast_to(pressure[:, None], g.shape).copy()
            a = gas_viscosity(cfg.initial_gas_temperature_k) * (self.dv * g.dz[:, None]).sum(axis=0)
            b = 0.5 * rho_initial * (self.c2 * g.dz[:, None]).sum(axis=0)
            speed = 2.0 * cfg.heating_pressure / (a + np.sqrt(a**2 + 4.0 * b * cfg.heating_pressure))
        else:
            speed = cfg.inlet_mass_flow_kg_s / (rho_initial * g.area_z[-1].sum())
            grad = (gas_viscosity(cfg.initial_gas_temperature_k) * self.dv * speed
                    + 0.5 * rho_initial * self.c2 * speed**2)
            dp = grad * g.dz[:, None]
            p = np.cumsum(dp, axis=0) - 0.5 * dp
        uz = np.broadcast_to(-speed, g.area_z.shape).copy()
        return State(tg, ts, y, self.c0.copy(), self.c0.sum(axis=0), p,
                     np.zeros_like(g.area_r), uz)

    def flow(self, old, guess, rho, mu, reaction_mass, dt, bc):
        g, gr, gz = self.grid, self.grid_ur, self.grid_uz
        rho_r = self.radial_faces(rho)
        rho_z = self.axial_faces(rho)
        rho_z[0] = np.where(guess.uz[0] > 0.0, gas_density(bc.t_bottom), rho_z[0])
        rho_z[-1] = np.where(guess.uz[-1] < 0.0, gas_density(bc.t_top), rho_z[-1])
        inlet = 0 if bc.cooling else -1
        signed_in = 1.0 if bc.cooling else -1.0
        fixed_mass_flow = bc.inlet_mass_flow_kg_s is not None
        if fixed_mass_flow:
            rho_z[inlet] = gas_density(bc.t_bottom if bc.cooling else bc.t_top)
        rho_old = gas_density(old.tg)
        mu_r = self.radial_faces(mu)[:, 1:-1]
        mu_z = self.axial_faces(mu)

        momentum_sign = 1.0 if bc.cooling else -1.0
        direction_factor = 1.0 if momentum_sign * np.mean(old.uz) >= 0.0 else -1.0
        mr = direction_factor * self.radial_faces(rho_old) * old.ur
        mz = direction_factor * self.axial_faces(rho_old) * old.uz
        qrr = gr.area_r * 0.5 * (mr[:, :-1] + mr[:, 1:])
        left_area = np.pi * (g.rf[1:-1]**2 - g.r[:-1]**2)
        right_area = np.pi * (g.r[1:]**2 - g.rf[1:-1]**2)
        qrz = left_area * mz[:, :-1] + right_area * mz[:, 1:]
        qzr = gz.area_r * self.axial_faces(mr, average_volume=True)
        qzz = gz.area_z * np.concatenate((mz[:1], 0.5 * (mz[:-1] + mz[1:]), mz[-1:]))

        ar = gr.matrix(qrr, qrz, mu_r)
        az = gz.matrix(qzr, qzz, mu_z)

        dr = mu_r * gr.volume / gr.r**2
        dr[:, 0] += mu_r[:, 0] * gr.area_r[:, 0] / (gr.r[0] - g.rf[0])
        dr[:, -1] += mu_r[:, -1] * gr.area_r[:, -1] / (g.rf[-1] - gr.r[-1])
        dr[:, 0] += np.maximum(-qrr[:, 0], 0.0)
        dr[:, -1] += np.maximum(qrr[:, -1], 0.0)
        dr[0, :] += np.maximum(-qrz[0], 0.0)
        dr[-1, :] += np.maximum(qrz[-1], 0.0)
        dz = np.zeros(gz.shape)
        dz[:, -1] = mu_z[:, -1] * gz.area_r[:, -1] / (g.rf[-1] - g.r[-1])
        dz[0, :] -= qzz[0]
        dz[-1, :] += qzz[-1]
        dr -= gr.divergence(qrr, qrz)
        dz -= gz.divergence(qzr, qzz)

        ur_mid = 0.5 * (guess.ur[:, 1:] + guess.ur[:, :-1])
        uz_mid = 0.5 * (guess.uz[1:, :] + guess.uz[:-1, :])
        ur = guess.ur[:, 1:-1]
        speed_r = np.hypot(ur, self.radial_faces(uz_mid)[:, 1:-1])
        speed_z = np.hypot(guess.uz, self.axial_faces(ur_mid))
        beta_r = 0.5 * rho_r[:, 1:-1] * self.c2_r
        beta_z = 0.5 * rho_z * self.c2_z
        linear_r = beta_r * ur**2 / np.maximum(speed_r, 1.0e-12)
        linear_z = beta_z * guess.uz**2 / np.maximum(speed_z, 1.0e-12)
        dr += gr.volume * (rho_r[:, 1:-1] / dt + mu_r * self.dv_r
                           + beta_r * speed_r + linear_r)
        dz += gz.volume * (rho_z / dt + mu_z * self.dv_z + beta_z * speed_z + linear_z)
        rhs_r = gr.volume * (rho_r[:, 1:-1] * old.ur[:, 1:-1] / dt + linear_r * ur)
        rhs_z = gz.volume * (rho_z * old.uz / dt + linear_z * guess.uz)
        rhs_z[0, :] += g.area_z[0] * bc.p_bottom
        rhs_z[-1, :] -= g.area_z[-1] * bc.p_top
        if not fixed_mass_flow:
            velocity_in = np.maximum(signed_in * guess.uz[inlet], 0.0)
            rho_area = rho_z[inlet] * g.area_z[inlet]
            dz[inlet] += rho_area * velocity_in
            rhs_z[inlet] += 0.5 * signed_in * rho_area * velocity_in**2

        div_r = -self.grad_r.T.multiply(rho_r[:, 1:-1].ravel())
        div_z = -self.grad_z.T.multiply(rho_z.ravel())
        rhs_mass = g.volume * (reaction_mass - self.eps * (rho - rho_old) / dt)
        az = az + diags(dz.ravel())
        grad_z = self.grad_z
        if fixed_mass_flow:
            inlet_velocity = signed_in * bc.inlet_mass_flow_kg_s / np.sum(rho_z[inlet] * g.area_z[inlet])
            free = np.ones(gz.shape)
            free[inlet] = 0.0
            select_free = diags(free.ravel(), format="csr")
            az = select_free @ az + diags(1.0 - free.ravel())
            grad_z = select_free @ grad_z
            rhs_z[inlet] = inlet_velocity
        system = bmat([
            [ar + diags(dr.ravel()), None, self.grad_r],
            [None, az, grad_z],
            [div_r, div_z, None],
        ], format="csc")
        solution = self.solve_linear(system, np.r_[rhs_r.ravel(), rhs_z.ravel(), rhs_mass.ravel()])
        new_ur = np.zeros_like(g.area_r)
        new_ur[:, 1:-1] = solution[:gr.size].reshape(gr.shape)
        new_uz = solution[gr.size:gr.size + gz.size].reshape(gz.shape)
        pressure = solution[gr.size + gz.size:].reshape(g.shape)
        flux_r = g.area_r * rho_r * new_ur
        flux_z = g.area_z * rho_z * new_uz
        return pressure, new_ur, new_uz, flux_r, flux_z

    def heat_transfer(self, guess, rho, mu, speed):
        sl = self.solid_slice
        tg = guess.tg[sl]
        ts = guess.ts
        k_g = gas_conductivity(tg)
        reynolds = rho[sl] * speed[sl] * self.dp_s / mu[sl]
        prandtl = mu[sl] * gas_cp(tg) / k_g
        if self.config.case == "fjallborg":
            nu = packed_bed_nusselt(reynolds, prandtl, self.solid_eps, self.config.fjallborg_htc)
        else:
            exponent = np.cbrt(prandtl)
            nu_hearth = 2.0 + 1.10 * reynolds**0.60 * exponent
            nu_pellet = 2.0 + 0.6 * np.sqrt(reynolds / self.solid_eps) * exponent
            nu = np.where(self.zone[sl, None] == 1, nu_hearth, nu_pellet)
        h_rad = 0.692 * (0.5 * (tg + ts))**3 / 1.0e8
        return self.area_s * (k_g * nu / self.dp_s + h_rad)

    def reactions(self, old, guess, rho, mu, speed, dt, temperature_shift=0.0):
        cfg = self.config
        sl = self.pellet_slice
        sp = self.pellet_solid
        rates = np.zeros_like(old.c)
        gas_rates = np.zeros_like(old.y)
        q_g = np.zeros_like(old.tg)
        q_s = np.zeros_like(old.ts)
        if not any((cfg.drying, cfg.condensation, cfg.calcination_ca,
                    cfg.calcination_mg, cfg.oxidation)):
            return Reaction(gas_rates, rates, q_g, q_s)

        tg = np.clip(guess.tg[sl], 250.0, 2200.0)
        ts = np.clip(guess.ts[sp] + temperature_shift, 250.0, 2200.0)
        yg = np.clip(guess.y[:, sl], 0.0, 1.0)
        rho, mu = rho[sl], mu[sl]
        dp = cfg.pellet_diameter
        a_s = self.area_s[sp]
        rp = 0.5 * dp
        d_water, d_co2, d_o2 = molecular_diffusivities(tg, guess.p[sl])
        re = rho * speed[sl] * dp / mu

        def film(diffusivity, oxygen=False):
            sc = mu / (rho * diffusivity)
            if oxygen:
                sh = 2.0 + 0.39 * np.sqrt(re) * np.cbrt(sc)
            else:
                sh = 2.0 + 0.6 * np.sqrt(re / self.pellet_eps) * np.cbrt(sc)
            return diffusivity * sh / dp

        def consume(raw_rate, species):
            inventory = old.c[species]
            rate = np.maximum(raw_rate, 0.0)
            bounded = rate / (1.0 + dt * rate / np.maximum(inventory, 1.0e-20))
            return np.where(inventory > self.cutoff[species], bounded, 0.0)

        def resistance(species, k_m, d_eff, chemical_resistance):
            fraction = old.c[species] / np.maximum(self.c0[species], 1.0e-20)
            rc = rp * np.cbrt(np.clip(fraction, 1.0e-12, 1.0))
            return (1.0 / k_m + rp * (rp - rc) / (rc * d_eff)
                    + (rp / rc)**2 * chemical_resistance)

        if cfg.drying or cfg.condensation:
            p_sat = np.minimum(np.exp(25.5415 - 5211.0 / np.clip(ts, 273.15, 647.0)),
                               0.99 * P_OPERATING)
            moles_w = yg[0] / MW_H2O
            p_w = P_OPERATING * moles_w / (moles_w + (1.0 - yg[0]) / MW_AIR)
            driving = p_sat / ts - p_w / tg
            prefactor = a_s * film(d_water) * MW_H2O / R_UNIV
            wet_fraction = old.c[WATER] / np.maximum(old.bulk, 1.0)
            x = np.clip(wet_fraction / 0.05, 0.0, 1.0)
            b = 1.0 - (1.0 - x) * (1.0 - 1.796 * x + 1.0593 * x**2)
            water = np.zeros_like(ts)
            if cfg.drying:
                water += consume(prefactor * driving * b, WATER)
            if cfg.condensation:
                water += prefactor * np.minimum(driving, 0.0)
            rates[WATER] -= water
            gas_rates[0, sl] += water
            latent = -2256900.0 * water
            solid_share = np.where(water >= 0.0, 1.0, 0.5)
            q_s[sp] += solid_share * latent
            q_g[sl] += (1.0 - solid_share) * latent

        if cfg.calcination_ca or cfg.calcination_mg:
            c_eq = 12.187 / ts * np.exp(7.35 - 5211.0 / ts)
            c_co2 = rho * yg[1] / (1000.0 * MW_CO2)
            force = a_s * np.maximum(c_eq - c_co2, 0.0)
            k_m = film(d_co2)
            d_eff = d_co2 * 0.29**1.41
            if cfg.calcination_ca:
                k_ca = 9.12e3 * np.exp(-40000.0 / (1.987 * ts))
                resist = resistance(CACO3, k_m, d_eff, c_eq / k_ca)
                ca = consume(1000.0 * MW_CACO3 * force / resist, CACO3)
                rates[CACO3] -= ca
                rates[CAO] += ca * MW_CAO / MW_CACO3
                gas_rates[1, sl] += ca * MW_CO2 / MW_CACO3
                q_s[sp] -= 1.78e6 * ca
            if cfg.calcination_mg:
                k_mg = 2.5e5 * np.exp(-11200.0 / ts)
                resist = resistance(MGCO3, k_m, d_eff, 1.0 / k_mg)
                mg = consume(1000.0 * MW_MGCO3 * force / resist, MGCO3)
                rates[MGCO3] -= mg
                rates[MGO] += mg * MW_MGO / MW_MGCO3
                gas_rates[1, sl] += mg * MW_CO2 / MW_MGCO3
                q_s[sp] -= (117500.0 / MW_MGCO3) * mg

        if cfg.oxidation:
            eps_p = 0.32 if cfg.pellet_porosity is None else cfg.pellet_porosity
            d_k = (np.sqrt(8.0 * R_UNIV * ts / (np.pi * MW_O2)) * np.pi * 1.0e-6
                   / ((np.pi + 8.0) * (1.0 - eps_p)))
            d_eff = eps_p**2 / (1.0 / d_o2 + 1.0 / d_k)
            k_mag = np.where(ts < 661.15, 0.264e9 * ts * np.exp(-19940.0 / ts),
                             1.26e-4 * ts * np.exp(-1200.0 / ts))
            c_eq = P_OPERATING * np.exp(32.832 - 59998.0 / ts) / (R_UNIV * ts)
            c_o2 = rho * yg[2] / MW_O2
            resist = resistance(FE3O4, film(d_o2, oxygen=True), d_eff, 1.0 / k_mag)
            raw_mol = np.where(ts >= 513.15, a_s * (c_o2 - c_eq) / resist, 0.0)
            mag = consume(4.0 * MW_FE3O4 * raw_mol, FE3O4)
            o2_mol = mag / (4.0 * MW_FE3O4)
            rates[FE3O4] -= mag
            rates[FE2O3] += 6.0 * MW_FE2O3 * o2_mol
            gas_rates[2, sl] -= MW_O2 * o2_mol
            q_s[sp] += 4.72e5 * o2_mol

        return Reaction(gas_rates, rates, q_g, q_s)

    def gas_advection(self, flux_r, flux_z):
        g = self.grid
        outward_bottom, outward_top = -flux_z[0], flux_z[-1]
        outflow = np.zeros(g.shape)
        outflow[0] += np.maximum(outward_bottom, 0.0)
        outflow[-1] += np.maximum(outward_top, 0.0)
        matrix = g.matrix(flux_r, flux_z) + diags(outflow.ravel(), format="csr")
        inflow = (np.maximum(-outward_bottom, 0.0), np.maximum(-outward_top, 0.0))
        return matrix, inflow

    def gas_diffusion(self, coefficient, inflow):
        g = self.grid
        diag = np.zeros(g.shape)
        diag[0] = np.where(inflow[0] > 0.0,
                           coefficient[0] * g.area_z[0] / (g.z[0] - g.zf[0]), 0.0)
        diag[-1] = np.where(inflow[1] > 0.0,
                            coefficient[-1] * g.area_z[-1] / (g.zf[-1] - g.z[-1]), 0.0)
        return (g.matrix(*self.gas_zero_flux, coefficient) + diags(diag.ravel(), format="csr"),
                (diag[0], diag[-1]))

    def solve_species(self, old, guess, rho, pressure, adv, inflow,
                      reaction, reaction_dy, dt, bc):
        g = self.grid
        gas_mass = self.eps * rho * g.volume
        old_mass = self.eps * gas_density(old.tg) * g.volume
        diffusivities = molecular_diffusivities(guess.tg, pressure)
        new_y = np.empty_like(guess.y)
        implicit_sources = np.empty_like(guess.y)
        transient = gas_mass / dt
        for i in range(len(GAS_SPECIES)):
            source = reaction.gas[i]
            y_i = np.maximum(guess.y[i], 0.0)
            sink = np.maximum(-reaction_dy[i], np.maximum(-source, 0.0) / np.maximum(y_i, 1.0e-14))
            production = np.maximum(source + sink * y_i, 0.0)
            matrix_d, diff_in = self.gas_diffusion(self.eps * rho * diffusivities[i], inflow)
            rhs = old_mass * old.y[i] / dt + g.volume * production
            rhs[0] += (inflow[0] + diff_in[0]) * bc.gas_y[i]
            rhs[-1] += (inflow[1] + diff_in[1]) * bc.gas_y[i]
            matrix = adv + matrix_d + diags((transient + g.volume * sink).ravel(), format="csr")
            new_y[i] = self.solve_linear(matrix, rhs.ravel()).reshape(g.shape)
            implicit_sources[i] = production - sink * new_y[i]
        return new_y, implicit_sources

    def solve_energy(self, old, guess, rho, adv, inflow, h_v, reaction, q_s_derivative, dt, bc):
        g, gs = self.grid, self.grid_s
        mass_new = self.eps * rho * g.volume
        mass_old = self.eps * gas_density(old.tg) * g.volume
        solid_capacity = self.thermal_mass_s * gs.volume / dt
        hv = h_v * gs.volume

        gas_k_eff = self.eps * gas_conductivity(guess.tg)
        gd, diff_in = self.gas_diffusion(gas_k_eff, inflow)
        solid_k_eff = (1.0 - self.solid_eps) * solid_conductivity(guess.ts, self.scale_s)
        sd = gs.matrix(*self.solid_zero_flux, solid_k_eff, cut_z=self.interface_s)

        cp_g = gas_cp(guess.tg)
        cp_constant = self.solid_cp_constant
        cp_s = solid_cp(guess.ts, cp_constant)
        offset_g = gas_enthalpy(guess.tg) - cp_g * guess.tg
        offset_s = solid_enthalpy(guess.ts, cp_constant) - cp_s * guess.ts
        enthalpy_operator = adv + diags((mass_new / dt).ravel(), format="csr")
        h_g_diag = self.pick_solid.T @ hv.ravel()
        reaction_diag = q_s_derivative * gs.volume
        ag = enthalpy_operator @ diags(cp_g.ravel()) + gd + diags(h_g_diag)
        a_s = sd + diags((solid_capacity * cp_s + hv - reaction_diag).ravel())
        cross = -diags(hv.ravel()) @ self.pick_solid

        rhs_g = mass_old * gas_enthalpy(old.tg) / dt + reaction.q_g * g.volume
        rhs_g[0] += inflow[0] * gas_enthalpy(bc.t_bottom) + diff_in[0] * bc.t_bottom
        rhs_g[-1] += inflow[1] * gas_enthalpy(bc.t_top) + diff_in[1] * bc.t_top
        rhs_g = rhs_g.ravel() - enthalpy_operator @ offset_g.ravel()
        rhs_s = (solid_capacity * (solid_enthalpy(old.ts, cp_constant) - offset_s)
                 + reaction.q_s * gs.volume - reaction_diag * guess.ts)
        operator = bmat([[ag, cross.T], [cross, a_s]], format="csc")
        solution = self.solve_linear(operator, np.r_[rhs_g, rhs_s.ravel()])
        return (solution[:g.size].reshape(g.shape), solution[g.size:].reshape(gs.shape),
                diff_in)

    def advance(self, old, dt, bc):
        cfg, g = self.config, self.grid
        guess = old
        previous_error = np.inf
        relaxation = 0.85
        for iteration in range(1, cfg.max_iter + 1):
            rho = gas_density(guess.tg)
            mu = gas_viscosity(guess.tg)
            speed = np.hypot(0.5 * (guess.ur[:, :-1] + guess.ur[:, 1:]),
                             0.5 * (guess.uz[:-1] + guess.uz[1:]))
            reaction = self.reactions(old, guess, rho, mu, speed, dt)
            reaction_shift = self.reactions(old, guess, rho, mu, speed, dt, 0.20)
            guess_y_shift = replace(guess, y=guess.y + 1.0e-5)
            reaction_y_shift = self.reactions(old, guess_y_shift, rho, mu, speed, dt)
            reaction_dy = (reaction_y_shift.gas - reaction.gas) / 1.0e-5
            q_s_derivative = np.minimum((reaction_shift.q_s - reaction.q_s) / 0.20, 0.0)
            p, ur, uz, flux_r, flux_z = self.flow(old, guess, rho, mu, reaction.mass, dt, bc)
            adv, inflow = self.gas_advection(flux_r, flux_z)
            y, actual_species_source = self.solve_species(
                old, guess, rho, p, adv, inflow, reaction, reaction_dy, dt, bc)
            h_v = self.heat_transfer(guess, rho, mu, speed)
            tg, ts, diff_in = self.solve_energy(
                old, guess, rho, adv, inflow, h_v, reaction, q_s_derivative, dt, bc)
            if not all(np.isfinite(x).all() for x in (p, ur, uz, y, tg, ts)):
                raise StepFailure("线性求解得到非有限值。")
            pressure_scale = (max(1000.0, float(np.abs(p).max()))
                              if bc.inlet_mass_flow_kg_s is not None else bc.p_top + bc.p_bottom)
            error = max(
                np.max(np.abs(tg - guess.tg)) / 1000.0,
                np.max(np.abs(ts - guess.ts)) / 1000.0,
                np.max(np.abs(y - guess.y)),
                np.max(np.abs(p - guess.p)) / pressure_scale,
                np.max(np.abs(ur - guess.ur)) / (1.0 + np.max(np.abs(uz))),
                np.max(np.abs(uz - guess.uz)) / (1.0 + np.max(np.abs(uz))),
                np.max(np.abs(actual_species_source - reaction.gas)) / 10.0,
            )
            if error < cfg.tol:
                if min(tg.min(), ts.min()) < 250.0 or max(tg.max(), ts.max()) > 2200.0:
                    raise StepFailure("收敛温度超出物性关联式的 250–2200 K 适用区间。")
                if y.min() < -1.0e-10 or y.sum(axis=0).max() > 1.0 + 1.0e-8:
                    raise StepFailure("收敛的气相质量分数越界。")
                y = np.maximum(y, 0.0)
                c = np.maximum(old.c + dt * reaction.solid, 0.0)
                bulk = old.bulk - dt * reaction.mass[self.pellet_slice]
                new = State(tg, ts, y, c, bulk, p, ur, uz)
                info = self.balances(old, new, dt, reaction, bc, flux_r, flux_z,
                                     diff_in, iteration)
                return new, info

            if error > 1.10 * previous_error:
                relaxation = max(0.4, 0.8 * relaxation)
            elif error < 0.75 * previous_error:
                relaxation = min(0.9, relaxation + 0.03)
            previous_error = error
            guess = replace(
                old,
                tg=guess.tg + relaxation * (tg - guess.tg),
                ts=guess.ts + relaxation * (ts - guess.ts),
                y=guess.y + relaxation * (y - guess.y),
                p=guess.p + relaxation * (p - guess.p),
                ur=guess.ur + relaxation * (ur - guess.ur),
                uz=guess.uz + relaxation * (uz - guess.uz),
            )
        raise StepFailure(f"{cfg.max_iter} 次非线性迭代后残差为 {error:.3g}。")

    def balances(self, old, new, dt, reaction, bc, flux_r, flux_z, diff_in, iterations):
        g, gs = self.grid, self.grid_s
        mg_old = self.eps * gas_density(old.tg) * g.volume
        mg_new = self.eps * gas_density(new.tg) * g.volume
        gas_error = ((mg_new - mg_old) / dt + g.divergence(flux_r, flux_z)
                     - reaction.mass * g.volume)
        solid_mass_change = np.sum((new.bulk - old.bulk) * g.volume[self.pellet_slice]) / dt
        flow_bottom = float(flux_z[0].sum())
        flow_top = float(flux_z[-1].sum())
        mass_error = float((mg_new - mg_old).sum() / dt + solid_mass_change
                           + flow_top - flow_bottom)

        hg_new = gas_enthalpy(new.tg)
        gas_heat_storage = np.sum(mg_new * hg_new - mg_old * gas_enthalpy(old.tg)) / dt
        cp_constant = self.solid_cp_constant
        delta_hs = solid_enthalpy(new.ts, cp_constant) - solid_enthalpy(old.ts, cp_constant)
        solid_heat_storage = np.sum(self.thermal_mass_s * gs.volume * delta_hs) / dt
        enthalpy_bottom = flux_z[0] * np.where(flux_z[0] > 0, gas_enthalpy(bc.t_bottom), hg_new[0])
        enthalpy_top = flux_z[-1] * np.where(flux_z[-1] < 0, gas_enthalpy(bc.t_top), hg_new[-1])
        conducted = np.sum(diff_in[0] * (new.tg[0] - bc.t_bottom))
        conducted += np.sum(diff_in[1] * (new.tg[-1] - bc.t_top))
        q_reaction = np.sum(reaction.q_g * g.volume) + np.sum(reaction.q_s * gs.volume)
        energy_error = float(gas_heat_storage + solid_heat_storage
                             + np.sum(enthalpy_top - enthalpy_bottom) + conducted - q_reaction)
        return StepInfo(iterations, mass_error, energy_error, flow_bottom, flow_top,
                        float(np.max(np.abs(gas_error / g.volume))))


def component_conversion(initial, remaining):
    fraction = np.full_like(initial, np.nan)
    return np.divide(initial - remaining, initial, out=fraction, where=initial > 0.0)


def probe_row(time_s, state, model, info):
    g = model.grid
    gs = model.grid_s
    z_probe, r_near = probe_locations(model.config)
    ts_near = np.array([np.interp(r_near, gs.r, row) for row in state.ts])
    center = np.interp(z_probe, gs.z, state.ts[:, 0])
    near = np.interp(z_probe, gs.z, ts_near)
    z_pellet = g.z[model.pellet_slice]
    conversion_axis = component_conversion(model.c0[FE3O4, :, 0], state.c[FE3O4, :, 0])
    oxidation = np.interp(z_probe, z_pellet, conversion_axis)
    row = {"time_s": time_s}
    for i, (tc, tw, x) in enumerate(zip(center, near, oxidation), 1):
        row[f"P{i}_center_C"] = tc - 273.15
        row[f"P{i}_near_wall_C"] = tw - 273.15
        row[f"P{i}_center_X_magnetite"] = x
    if model.config.case == "razavi":
        ferrous_oxide = 100.0 * (MW_FEO / MW_FE3O4) * state.c[FE3O4] / state.bulk
        feo_center = np.interp(z_probe, z_pellet, ferrous_oxide[:, 0])
        feo_radial = np.array([np.interp(r_near, gs.r, row) for row in ferrous_oxide])
        feo_near = np.interp(z_probe, z_pellet, feo_radial)
        for i, (axis, lateral) in enumerate(zip(feo_center, feo_near), 1):
            row[f"P{i}_center_FeO_wt_pct"] = axis
            row[f"P{i}_near_wall_FeO_wt_pct"] = lateral
    area = g.area_z[0]
    pressure_profile = state.p @ area / area.sum()
    p_wind, p_hearth, p_pellet = np.interp(model.faces[1:4], g.z, pressure_profile)
    if model.config.case == "fjallborg":
        p_wind = p_hearth = 0.0
        p_pellet = (pressure_profile[-1] + (g.zf[-1] - g.z[-1])
                    * (pressure_profile[-1] - pressure_profile[-2]) / (g.z[-1] - g.z[-2])
                    if g.z.size > 1 else 2.0 * pressure_profile[-1])
        row.update(
            inlet_temperature_profile_C=float(np.interp(time_s, FJALLBORG_TIME, FJALLBORG_INLET_K) - 273.15),
            outlet_temperature_area_mean_C=float(state.tg[0] @ area / area.sum() - 273.15),
            inlet_mass_flow_kg_h=-3600.0 * info.flow_top,
        )
    row.update(
        dp_hearth_Pa=p_hearth - p_wind,
        dp_pellet_Pa=p_pellet - p_hearth,
        flow_bottom_kg_s=info.flow_bottom,
        flow_top_kg_s=info.flow_top,
        mass_balance_kg_s=info.mass_error,
        max_gas_mass_residual_kg_m3_s=info.gas_residual,
        energy_balance_W=info.energy_error,
        iterations=info.iterations,
    )
    return row


def probe_locations(config):
    faces = np.r_[0.0, np.cumsum(config.heights)]
    if config.case == "fjallborg":
        return faces[2] + config.heights[2] * np.array([0.9, 0.5, 0.1]), max(0.0, config.radius - 0.05)
    if config.case == "razavi":
        return faces[2] + np.array([0.320, 0.175, 0.010]), 0.75 * config.radius
    z = np.clip(faces[1] + np.array([0.42, 0.275, 0.11]), faces[2], faces[3])
    return z, 0.75 * config.radius


def snapshot(time_s, state, model):
    g = model.grid
    ts = np.full(g.shape, np.nan)
    ts[model.solid_slice] = state.ts
    c = np.full((len(SOLID_SPECIES), *g.shape), np.nan)
    c[:, model.pellet_slice] = state.c
    bulk = np.full(g.shape, np.nan)
    bulk[model.pellet_slice] = state.bulk
    if model.hearth_y_solid is not None:
        hearth_bulk = model.thermal_mass_s[:model.zone_counts[1]]
        c[:, model.hearth_slice] = model.hearth_y_solid[:, None, None] * hearth_bulk
        bulk[model.hearth_slice] = hearth_bulk
    conversion = {}
    for i, name in ((FE3O4, "X_magnetite"), (CACO3, "X_CaCO3"), (MGCO3, "X_MgCO3")):
        data = np.full(g.shape, np.nan)
        data[model.pellet_slice] = component_conversion(model.c0[i], state.c[i])
        conversion[name] = data
    return dict(
        time_s=time_s, Tg_K=state.tg, Ts_K=ts, pressure_gauge_Pa=state.p,
        rho_gas_kg_m3=gas_density(state.tg),
        ur_face_m_s=state.ur, uz_face_m_s=state.uz,
        Y_H2O=state.y[0], Y_CO2=state.y[1], Y_O2=state.y[2],
        Y_N2=1.0 - state.y.sum(axis=0),
        solid_inventory_kg_m3_bed=c, solid_bulk_density_kg_m3_bed=bulk,
        **conversion,
    )


def configure_plots():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    has_times = any(f.name == "Times New Roman" for f in font_manager.fontManager.ttflist)
    font = "Times New Roman" if has_times else "DejaVu Serif"
    plt.rcParams.update({"font.family": font, "font.weight": "bold",
                         "axes.labelweight": "bold", "axes.titleweight": "bold",
                         "mathtext.fontset": "stix"})
    return plt


def write_probe_plot(output_dir, rows, plt, config):
    t = np.array([row["time_s"] for row in rows]) / 60.0
    fig, ax = plt.subplots(figsize=(7.8, 4.6), layout="constrained")
    for i, color in enumerate(("tab:red", "tab:green", "tab:blue"), 1):
        ax.plot(t, [row[f"P{i}_center_C"] for row in rows], color=color,
                label=f"P{i}, axis")
        ax.plot(t, [row[f"P{i}_near_wall_C"] for row in rows], color=color,
                linestyle="--", label=f"P{i}, near wall")
    for time_s in stage_times(config):
        if time_s < t[-1] * 60.0:
            ax.axvline(time_s / 60.0, color="0.6", linewidth=0.8)
    ax.set(xlabel="Time (min)", ylabel="Solid temperature (°C)")
    ax.legend(frameon=False, ncol=2, loc="best", fontsize=9)
    fig.savefig(output_dir / "solid_probe_temperature.png", dpi=220)
    plt.close(fig)


def write_mesh(output_dir, model, plt):
    from matplotlib.collections import LineCollection

    g = model.grid
    fig = plt.figure(figsize=(4.3, 6.0))
    ax = fig.add_axes((0.15, 0.11, 0.40, 0.78))
    ax.set(xlim=(g.rf[0], g.rf[-1]), ylim=(g.zf[0], g.zf[-1]),
           xlabel="r (m)", ylabel="z (m)")
    ax.set_aspect("equal")
    names = ("Wind box", "Hearth layer", "Pellet bed", "Upper hood")
    fills = ("#eaf2f8", "#fae7d3", "#e3f0ea", "#eaf2f8")
    for lower, upper, name, fill in zip(model.faces[:-1], model.faces[1:], names, fills):
        if upper <= lower:
            continue
        ax.axhspan(lower, upper, color=fill, zorder=0)
        ax.annotate(f"{name}\n{1000 * (upper - lower):g} mm",
                    (g.rf[-1], 0.5 * (lower + upper)), xytext=(13, 0),
                    textcoords="offset points", va="center", fontsize=10,
                    annotation_clip=False,
                    arrowprops={"arrowstyle": "-", "color": "0.30", "lw": 0.65})
    lines = [[(r, g.zf[0]), (r, g.zf[-1])] for r in g.rf]
    lines += [[(g.rf[0], z), (g.rf[-1], z)] for z in g.zf]
    linewidth = 0.20 if g.r.size >= 64 else 0.34
    ax.add_collection(LineCollection(lines, colors="#586a73", linewidths=linewidth))
    interfaces = np.unique(model.faces[(model.faces > g.zf[0]) & (model.faces < g.zf[-1])])
    ax.hlines(interfaces, g.rf[0], g.rf[-1], color="#9b443d", linewidth=1.25)
    ax.tick_params(axis="both", labelsize=9)
    ax.locator_params(axis="x", nbins=3)
    ax.xaxis.set_major_formatter("{x:g}")
    fig.text(0.50, 0.94, f"{g.r.size} radial × {g.z.size} axial cells",
             ha="center", va="center", fontsize=13)
    fig.savefig(output_dir / "pilot_bed_mesh.png", dpi=240)
    plt.close(fig)


def species_label(name):
    formula = re.sub(r"(\d+)", r"_{\1}", name.removesuffix("_l"))
    phase = "(l)" if name.endswith("_l") else ""
    return rf"$\mathrm{{{formula}}}$" + phase


def field_limits(values, limits):
    vmin, vmax = limits
    lo = float(np.nanmin(values)) if vmin is None else vmin
    hi = float(np.nanmax(values)) if vmax is None else vmax
    if lo == hi and vmin is None and lo > 0.0:
        lo = 0.0
    return lo, max(hi, lo + 0.05)


def snapshot_folder(output_dir, time_s):
    whole, sep, fraction = np.format_float_positional(time_s, trim="-").partition(".")
    folder = output_dir / f"t_{whole.zfill(4)}{sep}{fraction}s"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def save_npz(path, **data):
    temporary = NamedTemporaryFile(mode="wb", dir=path.parent, suffix=".tmp", delete=False)
    temp_path = Path(temporary.name)
    try:
        with temporary:
            np.savez_compressed(temporary, **data)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def write_field_plots(output_dir, model, result, plt):
    from matplotlib.ticker import MaxNLocator

    time_s = result["time_s"]
    folder = snapshot_folder(output_dir, time_s)

    uz_faces = result["uz_face_m_s"]
    uz = 0.5 * (uz_faces[:-1] + uz_faces[1:])
    gas_c = result["Tg_K"] - 273.15
    solid_c = result["Ts_K"] - 273.15
    t_min = min(float(np.min(gas_c)), float(np.nanmin(solid_c)))
    t_max = max(float(np.max(gas_c)), float(np.nanmax(solid_c)))
    temp_limits = (t_min, max(t_max, t_min + 1.0))
    fields = [
        ("gas_temperature", gas_c, "Gas temperature (°C)", temp_limits),
        ("solid_temperature", solid_c, "Solid temperature (°C)", temp_limits),
        ("bed_porosity", model.eps, "Bed voidage (–)", (min(0.26, model.eps.min()), 1.0)),
        ("pressure_gauge", result["pressure_gauge_Pa"] / 1000.0,
         "Gauge pressure (kPa)", (None, None)),
        ("axial_velocity", uz, "Axial velocity (m/s)", (None, None)),
    ]
    for name in (*GAS_SPECIES, "N2"):
        fields.append((f"gas_{name}_mass_fraction", 100.0 * result[f"Y_{name}"],
                       f"Gas {species_label(name)} mass fraction (%)", (None, None)))
    for name, values in zip(SOLID_SPECIES, result["solid_inventory_kg_m3_bed"]):
        label = species_label(name) + r" inventory (kg·m$^{-3}$ bed)"
        fields.append((f"solid_{name}_inventory", values, label, (0.0, None)))
    for key, name in (("X_magnetite", "Fe3O4"), ("X_CaCO3", "CaCO3"), ("X_MgCO3", "MgCO3")):
        if np.isfinite(result[key]).any():
            fields.append((key, result[key], f"{species_label(name)} conversion (–)", (0.0, 1.0)))

    g = model.grid
    fig = plt.figure(figsize=(3.45, 5.50))
    ax = fig.add_axes((0.14, 0.11, 0.42, 0.80))
    cax = fig.add_axes((0.59, 0.16, 0.040, 0.70))
    mesh = ax.pcolormesh(g.rf, g.zf, gas_c, cmap="jet", shading="flat")
    interfaces = np.unique(model.faces[(model.faces > g.zf[0]) & (model.faces < g.zf[-1])])
    ax.hlines(interfaces, g.rf[0], g.rf[-1], color="0.30", linewidth=0.65)
    ax.set(xlabel="r (m)", ylabel="z (m)", title=f"t = {time_s:g} s")
    ax.set_aspect("equal", anchor="E")
    ax.locator_params(axis="x", nbins=3)
    ax.xaxis.set_major_formatter("{x:g}")
    ax.tick_params(labelsize=9)
    colorbar = fig.colorbar(mesh, cax=cax, format="%.2f", ticks=MaxNLocator(nbins=5))
    colorbar.ax.tick_params(labelsize=9)
    try:
        for filename, values, label, limits in fields:
            mesh.set_array(np.ma.masked_invalid(values).ravel())
            mesh.set_clim(*field_limits(values, limits))
            colorbar.set_label(label, size=10)
            fig.savefig(folder / f"{filename}.png", dpi=180, bbox_inches="tight", pad_inches=0.05)
    finally:
        plt.close(fig)


def stage_times(config):
    return tuple(FJALLBORG_TIME[1:]) if config.case == "fjallborg" else STAGE_TIMES


REFERENCE_TEMPERATURE = {
    "razavi": (
        """
        2.9 65.1  72.3 474.8  150.4 669.9  216.9 894.3  300.7 1066.7  375.9 1190.3  448.2 1258.6  520.5 1297.6
        601.4 1307.3  679.5 1310.6  827.0 1261.8  902.2 1209.8  968.7 1278.1  1052.5 1252.1  1130.6 1200.0  1200.0 1053.7
        1272.3 897.6  1344.6 780.5  1422.7 640.7  1500.7 533.4  1575.9 458.6  1648.2 377.3  1726.3 289.5  1792.8 237.4
        """,
        """
        0.0 52.1  72.3 208.2  150.4 351.2  216.9 520.3  300.7 699.2  375.9 887.8  448.2 1040.7  520.5 1222.8
        601.4 1268.3  676.6 1310.6  751.8 1336.6  827.0 1310.6  902.2 1268.3  971.6 1245.5  1049.6 1128.5  1130.6 1024.4
        1200.0 858.6  1272.3 702.5  1344.6 565.9  1422.7 465.1  1503.6 380.5  1575.9 276.4  1648.2 221.2  1729.2 185.4
        1792.8 136.6
        """,
        """
        0.0 26.0  72.3 136.6  150.4 227.7  216.9 315.5  300.7 426.0  375.9 611.4  448.2 809.8  520.5 962.6
        601.4 1109.0  679.5 1232.5  751.8 1304.1  827.0 1352.9  902.2 1326.8  968.7 1053.7  1049.6 933.4  1130.6 725.2
        1200.0 543.1  1272.3 380.5  1344.6 263.4  1422.7 211.4  1503.6 146.4  1575.9 100.8  1648.2 71.6  1729.2 55.3
        1792.8 48.8
        """,
    ),
    "fjallborg": (
        """
        0.0 39.0  20.0 57.9  40.0 96.6  60.0 138.0  80.0 174.0  100.0 205.9  120.0 230.6  140.0 250.9
        160.0 264.8  180.0 276.1  200.0 284.4  220.0 290.5  240.0 295.2  260.0 298.1  280.0 299.2  300.0 301.1
        320.0 302.7  341.0 303.7  361.0 303.4  382.0 304.4  403.0 304.7  423.0 304.9  444.0 304.8  464.0 306.0
        484.0 304.9  504.0 305.4  524.0 304.8  544.0 305.4  564.0 305.3  584.0 304.8  604.0 304.6  624.0 304.4
        644.0 304.7  666.0 305.3  686.0 304.5  706.0 304.4  726.0 305.0  746.0 304.5  766.0 304.4  786.0 304.0
        806.0 304.0  826.0 303.7  846.0 304.4  866.0 304.4  887.0 304.1  907.0 304.5  927.0 304.4  947.0 304.4
        967.0 304.4  988.0 304.0  1009.0 303.7  1029.0 304.1  1049.0 303.7  1069.0 304.9  1091.0 304.5  1111.0 304.0
        1131.0 304.1  1152.0 303.4  1172.0 303.8  1193.0 303.4
        """,
        """
        0.0 33.8  20.0 35.5  40.0 37.3  60.0 42.6  80.0 49.7  100.0 58.5  120.0 69.2  140.0 82.6
        160.0 94.9  180.0 109.1  200.0 123.8  220.0 139.3  240.0 154.8  260.0 168.8  280.0 182.7  300.0 196.3
        320.0 209.1  340.0 221.0  360.0 231.5  380.0 241.2  400.0 249.6  420.0 257.7  440.0 265.3  460.0 270.7
        480.0 276.1  500.0 280.8  520.0 284.6  540.0 287.3  560.0 289.9  580.0 292.0  601.0 294.9  621.0 295.9
        641.0 297.4  665.0 299.5  685.0 299.3  705.0 300.3  725.0 300.7  747.0 301.3  767.0 301.2  787.0 302.1
        807.0 302.1  827.0 302.0  848.0 302.4  868.0 302.8  888.0 302.7  908.0 302.7  928.0 302.8  948.0 302.4
        968.0 303.1  988.0 302.7  1008.0 302.9  1028.0 303.0  1048.0 303.0  1068.0 303.7  1090.0 303.6  1111.0 303.1
        1131.0 303.4  1151.0 303.0  1171.0 303.1  1191.0 303.1
        """,
        """
        0.0 29.6  20.0 30.4  40.0 32.1  60.0 33.2  80.0 33.1  100.0 34.8  120.0 36.0  140.0 39.5
        161.0 41.2  181.0 46.3  203.0 51.5  223.0 57.4  243.0 63.9  263.0 71.8  283.0 80.9  303.0 89.0
        323.0 97.4  343.0 109.0  363.0 119.9  383.0 130.6  403.0 140.8  423.0 151.4  444.0 163.1  464.0 174.3
        484.0 182.9  504.0 193.1  524.0 202.5  544.0 212.2  564.0 220.5  584.0 228.3  604.0 235.9  624.0 242.6
        644.0 248.7  664.0 254.5  684.0 259.4  705.0 263.7  725.0 267.6  745.0 272.4  765.0 274.7  785.0 278.5
        805.0 280.6  825.0 283.0  845.0 284.6  865.0 286.9  885.0 288.6  906.0 289.7  926.0 290.1  948.0 291.8
        969.0 292.4  989.0 292.9  1010.0 294.1  1031.0 294.2  1051.0 294.2  1071.0 295.3  1091.0 295.3  1111.0 295.6
        1132.0 295.6  1152.0 295.5  1172.0 296.4  1192.0 296.0
        """,
    ),
}

RAZAVI_TERMINAL_X = (
    (0.971, 0.970, 0.026),
    (0.941, 0.950, 0.025),
    (0.904, 0.927, 0.032),
)
FJALLBORG_PRESSURE_DROP = ((300, 4.50, 4.73), (500, 6.25, 6.51), (700, 8.10, 8.59))


def case_defaults(case):
    base = Config(case=case)
    if case == "original":
        return base
    base = replace(base, nr=72, dz=0.003, initial_water=0.0, drying=False,
                   condensation=False, calcination_ca=False, calcination_mg=False)
    if case == "razavi":
        return replace(
            base, radius=0.1325, heights=(0.15, 0.10, 0.35, 0.10),
            pellet_diameter=0.012, hearth_diameter=0.012, hearth_voidage=0.40,
            pellet_porosity=0.31, end_time=1800.0,
        )
    if case == "fjallborg":
        return replace(
            base, radius=math.sqrt(0.1 / math.pi), heights=(0.0, 0.0, 0.508, 0.0),
            pellet_diameter=0.01205, bed_voidage=0.4056, inlet_mass_flow_kg_s=700.0 / 3600.0,
            pellet_porosity=0.2146, initial_gas_temperature_k=float(FJALLBORG_INLET_K[0]),
            end_time=5400.0, oxidation=False, fjallborg_htc="wakao",
        )
    raise ValueError(f"未知工况 {case!r}。")


def simulate(config, output_dir, plots=True, *, field_plots=True, solve_linear=spsolve, started_at=None):
    if started_at is None:
        started_at = perf_counter()
    model = PackedBed(config, solve_linear=solve_linear)
    output_dir.mkdir(parents=True, exist_ok=True)
    if config.case != "original":
        write_case_conditions(output_dir, model)
    plt = configure_plots() if plots else None
    state = model.initial_state()
    time_s = 0.0
    rows = [probe_row(time_s, state, model, StepInfo(0, 0.0, 0.0, np.nan, np.nan, np.nan))]
    g = model.grid
    grid_data = dict(
        r_m=g.r, z_m=g.z, r_faces_m=g.rf, z_faces_m=g.zf, zone_index=model.zone,
        zone_names=np.array(REGION_NAMES),
        porosity=model.eps, solid_species=np.array(SOLID_SPECIES),
    )

    output_times = set(range(0, int(config.end_time) + 1, FIELD_INTERVAL_S))
    output_times.add(config.end_time)
    frame_indices = {t: i for i, t in enumerate(sorted(output_times))}
    first_snapshot = snapshot(time_s, state, model)
    values = {key: np.empty((len(output_times), *np.shape(value)), dtype=np.asarray(value).dtype)
              for key, value in first_snapshot.items()}

    def record_snapshot(result):
        index = frame_indices[result["time_s"]]
        for key, value in result.items():
            values[key][index] = value
        if plt is not None and field_plots:
            write_field_plots(output_dir, model, result, plt)

    events = sorted((output_times - {0}) | {t for t in stage_times(config) if 0 < t <= config.end_time})
    current_dt = config.dt
    min_dt = config.dt / 256.0
    next_log = min(60.0, config.end_time)
    rejected = 0
    print_elapsed(f"Grid: {model.grid.r.size} radial × {model.grid.z.size} axial cells. "
                  f"Height {model.faces[-1]:.3f} m. dt ≤ {config.dt:g} s.", started_at)
    if plt is not None:
        write_mesh(output_dir, model, plt)
    record_snapshot(first_snapshot)

    for target in events:
        while target - time_s > 1.0e-9:
            dt = min(current_dt, target - time_s)
            bc = boundary_at(time_s + 0.5 * dt, config)
            try:
                next_state, info = model.advance(state, dt, bc)
            except StepFailure as error:
                if dt <= min_dt:
                    raise RuntimeError(f"求解未收敛。t={time_s:.6f} s，dt={dt:.6g} s。{error}") from error
                current_dt = max(dt * 0.5, min_dt)
                rejected += 1
                if rejected <= 8 or rejected % 25 == 0:
                    print_elapsed(f"Retry at t={time_s:.3f} s with dt={current_dt:.4g} s. "
                                  f"{error}", started_at)
                continue
            state = next_state
            time_s += dt
            rows.append(probe_row(time_s, state, model, info))
            if time_s + 1.0e-8 >= next_log:
                stage = "cooling" if bc.cooling else "heating"
                print_elapsed(f"t={time_s:7.1f} s  {stage:7s}  "
                              f"Ts,max={state.ts.max()-273.15:7.1f} °C  "
                              f"top flow={info.flow_top:+.5f} kg/s  "
                              f"mass residual={info.mass_error:+.2e} kg/s", started_at)
                next_log += 60.0
            if info.iterations < config.max_iter // 2:
                current_dt = min(config.dt, current_dt * 1.35)
        if target in output_times:
            record_snapshot(snapshot(target, state, model))

    with (output_dir / "probes.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    save_npz(output_dir / "snapshots.npz", **grid_data, **values)
    if plt is not None:
        write_probe_plot(output_dir, rows, plt, config)
    max_mass_error = max(abs(row["mass_balance_kg_s"]) for row in rows)
    max_heat_error = max(abs(row["energy_balance_W"]) for row in rows)
    print(f"Completed {len(rows)-1} accepted steps, {rejected} retries. "
          f"Max |mass balance|={max_mass_error:.3g} kg/s. "
          f"Max |energy balance|={max_heat_error:.3g} W.", flush=True)
    print(f"Results: {output_dir.resolve()}", flush=True)
    return rows


def write_case_conditions(output_dir, model):
    cfg = model.config
    z, near_r = probe_locations(cfg)
    measured_r = near_r if cfg.case == "fjallborg" else 0.0
    bed_volume = model.grid.volume[model.pellet_slice]
    bulk_mass = model.c0.sum(axis=0)
    conditions = {
        "configuration": asdict(cfg),
        "coordinates": "z from the bottom of the computational domain; r from the axis",
        "comparison_probes": [
            dict(name=f"P{i}", r_m=measured_r, z_m=float(height))
            for i, height in enumerate(z, 1)
        ],
        "axis_and_near_wall_diagnostic_radius_m": [0.0, near_r],
        "actual_grid_cells_r_z": [int(model.grid.r.size), int(model.grid.z.size)],
        "axial_cells_by_region": dict(zip(REGION_NAMES, model.zone_counts)),
        "radial_cell_size_min_max_m": [float(model.grid.dr.min()), float(model.grid.dr.max())],
        "axial_cell_size_min_max_m": [float(model.grid.dz.min()), float(model.grid.dz.max())],
        "nominal_reference_end_time_s": case_defaults(cfg.case).end_time,
        "initial_gas_temperature_K": cfg.initial_gas_temperature_k,
        "initial_solid_temperature_K": cfg.initial_solid_temperature_k,
        "bed_area_m2": math.pi * cfg.radius**2,
        "bed_model_mean_voidage": float(np.sum(model.pellet_eps * bed_volume) / bed_volume.sum()),
        "initial_pellet_mass_fractions": dict(zip(SOLID_SPECIES, model.y_solid.tolist())),
        "model_pellet_material_density_kg_m3": float(model.rho_pellet_material),
        "model_pellet_apparent_density_kg_m3": float(model.rho_pellet),
        "model_initial_pellet_bed_mass_kg": float(np.sum(bulk_mass * bed_volume)),
        "model": "Axisymmetric staggered FDM, Ergun drag and separate gas and solid energy balances.",
        "walls": "No-slip gas velocity at the cylindrical wall, symmetry on axis. Zero heat and species flux at the wall.",
    }
    if cfg.case == "razavi":
        conditions.update(
            source="Razavi and Keshavarz Alamdari, IJISSI vol. 22 no. 2 pp. 1–12, DOI 10.22034/IJISSI.2026.549886.1221",
            geometry_basis="Fig. 1(b), sum of the four annotated heights is 0.70 m; prose says 0.80 m",
            boundary_basis="Fig. 2(a). The graph shows the ramp at 2–5 min and the final hold at 20–30 min.",
            pressure_basis="Paper specifies pressure openings. The inlet total gauge pressures are FDM defaults or CLI inputs. Outlet static gauge pressure is 0 Pa.",
            initial_temperature_basis="Uniform gas and pellet temperatures are FDM defaults or CLI inputs.",
            pellet_porosity_basis="The 31% in §2.5 is interpreted as particle porosity. Interparticle voidage follows Eqs. (14)–(15).",
            pellet_composition_basis="Predried feed. §2.5 dry FeO is attributed to Fe3O4. Initial hematite is inferred from Table 1 mean iron inventory with oxygen mass gain and residual FeO accounted for. Other oxides follow the in-house fired-pellet gangue ratios.",
            initial_FeO_equivalent_dry_mass_fraction=RAZAVI_INLET_FEO_DRY_MASS_FRACTION,
            thermal_stages=[
                dict(start_s=0, end_s=120, direction="down", temperatures_K=[973, 973]),
                dict(start_s=120, end_s=300, direction="down", temperatures_K=[973, 1473]),
                dict(start_s=300, end_s=780, direction="down", temperatures_K=[1473, 1473]),
                dict(start_s=780, end_s=900, direction="down", temperatures_K=[1273, 1273]),
                dict(start_s=900, end_s=1200, direction="up", temperatures_K=[1273, 298]),
                dict(start_s=1200, end_s=1800, direction="up", temperatures_K=[298, 298]),
            ],
            reference_temperature="Experimental markers digitized from Fig. 2(b)",
            reference_conversion="Center-probe data and error bars digitized from Fig. 3. Table 1 reports separate end-of-test assay values.",
        )
        if model.hearth_y_solid is not None:
            conditions.update(
                hearth_composition_basis="In-house UDF fired-pellet recipe. The in-house bed voidage and a 12 mm equivalent particle diameter are used for the inert layer.",
                hearth_solid_interface="Continuous conduction between the hearth and pellet layer.",
                initial_hearth_mass_fractions=dict(zip(SOLID_SPECIES, model.hearth_y_solid.tolist())),
                model_hearth_material_density_kg_m3=float(model.rho_hearth),
            )
    elif cfg.case == "fjallborg":
        iz = model.pellet_slice.start
        darcy = float(model.dv[iz, 0])
        forchheimer = float(model.c2[iz, 0])
        mass_flux = cfg.inlet_mass_flow_kg_s / conditions["bed_area_m2"]
        nominal_stages = []
        for temp_c, measured_kpa, published_kpa in FJALLBORG_PRESSURE_DROP:
            tg = temp_c + 273.15
            rho = float(gas_density(tg))
            mu = float(gas_viscosity(tg))
            k = float(gas_conductivity(tg))
            velocity = mass_flux / rho
            reynolds = mass_flux * cfg.pellet_diameter / mu
            prandtl = mu * gas_cp(tg) / k
            nu = packed_bed_nusselt(reynolds, prandtl, model.pellet_eps[0, 0], cfg.fjallborg_htc)
            pressure_drop = cfg.heights[2] * (
                mu * darcy * velocity + 0.5 * rho * forchheimer * velocity**2)
            nominal_stages.append(dict(
                inlet_temperature_C=temp_c, gas_density_kg_m3=rho, gas_viscosity_Pa_s=mu,
                superficial_velocity_m_s=velocity, particle_Re=float(reynolds),
                Pr=float(prandtl), Nu_selected=float(nu),
                h_conv_W_m2_K=float(k * nu / cfg.pellet_diameter),
                uniform_isothermal_Ergun_drop_kPa=pressure_drop / 1000.0,
                Table7_measured_drop_kPa=measured_kpa, Table7_published_drop_kPa=published_kpa,
            ))
        conditions.update(
            source="Fjällborg et al., 10.1016/j.ijheatmasstransfer.2025.128217",
            geometry_basis="Bed only with equivalent circular area; Fig. 1 and Tables 3–4",
            literature_loaded_bed_mass_kg=120.0,
            pellet_composition_basis="Fired-pellet recipe from the in-house UDF hearth layer. Particle porosity and solid initial temperature from Table 3.",
            boundary_basis="Fig. 3 with approximately 35 s ramps digitized from the plot. The Fig. 5(a) time origin is used directly. Table 2 percentages were interpreted as molar. Ar is included in the inert remainder.",
            flow_boundary="Uniform inlet mass flux, downward flow, 0 Pa static gauge at the bottom outlet",
            solid_heat_capacity_model=cfg.fjallborg_cp,
            initial_solid_cp_J_kg_K=float(solid_cp(cfg.initial_solid_temperature_k, model.solid_cp_constant)),
            gas_solid_convection=FJALLBORG_HTC_LABELS[cfg.fjallborg_htc],
            gas_solid_radiation="Original FDM Schotte term for each convection option",
            darcy_m_inv_2=darcy,
            forchheimer_m_inv=forchheimer,
            nominal_isothermal_diagnostics=nominal_stages,
            temperature_knots_s_K=np.column_stack((FJALLBORG_TIME, FJALLBORG_INLET_K)).tolist(),
            inlet_species_order=["H2O", "CO2", "O2"],
            inlet_mass_fractions_at_knots=_FJALLBORG_GAS_AT_KNOTS.tolist(),
            reference_temperature="Experimental markers from Fig. 5(a) at 300 °C. Fig. 5(b,c) are excluded because plotted ranges and captions conflict.",
            reference_pressure_drop="Table 7. Model drop across the bed at the end of each temperature level, with no separate grate loss.",
        )
    (output_dir / "case_conditions.json").write_text(
        json.dumps(conditions, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )


def write_rows(path, rows):
    if rows:
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def first_temperature_crossing(times, temperatures, threshold):
    reached = np.flatnonzero(temperatures >= threshold)
    if reached.size == 0:
        return float("nan")
    i = reached[0]
    if i == 0:
        return float(times[0])
    return float(np.interp(threshold, temperatures[i-1:i+1], times[i-1:i+1]))


def compare_temperatures(config, records, output, plt):
    case = config.case
    references = REFERENCE_TEMPERATURE[case]
    z, near_r = probe_locations(config)
    times = np.array([row["time_s"] for row in records])
    source = "Razavi Fig. 2(b)" if case == "razavi" else "Fjällborg Fig. 5(a), 300 °C"
    sample_suffix = "center_C" if case == "razavi" else "near_wall_C"
    limit_s = times[-1] if case == "razavi" else min(times[-1], 1200.0)
    model_fields = {}
    if case == "fjallborg":
        model_fields = {"heat_transfer_model": config.fjallborg_htc, "solid_cp_model": config.fjallborg_cp}
    observed_window = times <= limit_s + 1.0e-8
    compare_rows = []
    metrics = []
    plot_series = []
    for i, digitized in enumerate(references, 1):
        probe = f"P{i}"
        predicted = np.array([row[f"{probe}_{sample_suffix}"] for row in records])
        reference = np.fromstring(digitized, sep=" ").reshape(-1, 2)
        reference = reference[(reference[:, 0] >= times[0]) & (reference[:, 0] <= limit_s + 1.0e-8)]
        if reference.size:
            experimental_t, experimental_C = reference.T
            model_C = np.interp(experimental_t, times, predicted)
            error = model_C - experimental_C
            compare_rows.extend(
                dict(probe=probe, source=source, time_s=t, r_m=0.0 if case == "razavi" else near_r,
                     z_m=z[i-1], experiment_C=exp, fdm_C=pred, error_C=err, **model_fields)
                for t, exp, pred, err in zip(experimental_t, experimental_C, model_C, error)
            )
            metric = dict(
                probe=probe, source=source, count=len(error),
                rmse_C=float(np.sqrt(np.mean(error**2))),
                mae_C=float(np.mean(np.abs(error))),
                bias_C=float(np.mean(error)),
                mean_relative_error_K_pct=100.0 * float(np.mean(np.abs(error) / (experimental_C + 273.15))),
                **model_fields,
            )
            if case == "fjallborg":
                t_exp = first_temperature_crossing(experimental_t, experimental_C, 200.0)
                t_fdm = first_temperature_crossing(times[observed_window], predicted[observed_window], 200.0)
                metric.update(experiment_t200_s=t_exp, fdm_t200_s=t_fdm, t200_delay_s=t_fdm - t_exp)
            metrics.append(metric)
        plot_series.append((predicted, reference))
    write_rows(output / "temperature_comparison.csv", compare_rows)
    write_rows(output / "temperature_metrics.csv", metrics)
    if plt is None:
        return
    length_scale = 60.0 if case == "razavi" else 1.0
    time_label = "Time (min)" if case == "razavi" else "Time (s)"
    positions = ("90% bed height", "50% bed height", "10% bed height")
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.0), sharex=True, sharey=True, layout="constrained")
    comparison_title = (
        "Razavi and Keshavarz Alamdari, Fig. 2(b)"
        if case == "razavi"
        else "Fjällborg et al., Fig. 5(a) | 300 °C inlet stage"
    )
    if case == "fjallborg":
        cp_label = "FDM variable heat capacity" if config.fjallborg_cp == "fdm" else "650 J/(kg K)"
        comparison_title += f"\n{FJALLBORG_HTC_LABELS[config.fjallborg_htc]} | {cp_label}"
    fig.suptitle(comparison_title)
    for i, (ax, (predicted, reference)) in enumerate(zip(axes, plot_series), 1):
        ax.plot(times[observed_window] / length_scale, predicted[observed_window],
                color="#b0322b", lw=1.8, label="Present FDM")
        if reference.size:
            ax.plot(reference[:, 0] / length_scale, reference[:, 1], "o", mfc="white", mec="#244a73",
                    ms=3.5, mew=0.75, label="Experiment")
        ax.set(title=f"({chr(96+i)}) P{i}" if case == "razavi" else f"({chr(96+i)}) {positions[i-1]}",
               xlabel=time_label, xlim=(0.0, limit_s / length_scale))
        ax.grid(True, color="#e0e3e6", lw=0.55)
        ax.tick_params(direction="in")
    axes[0].set_ylabel("Solid temperature (°C)")
    axes[0].legend(frameon=True, loc="best")
    fig.savefig(output / "temperature_comparison.png", dpi=260)
    plt.close(fig)


def compare_terminal_values(config, records, output, plt):
    times = np.array([row["time_s"] for row in records])
    if config.case == "razavi":
        if not config.oxidation or times[-1] < 1800.0 - 1e-8:
            return
        position = int(np.argmin(np.abs(times - 1800.0)))
        rows = []
        for i, (measured, published, uncertainty) in enumerate(RAZAVI_TERMINAL_X, 1):
            probe = f"P{i}"
            predicted = float(records[position][f"{probe}_center_X_magnetite"])
            rows.append(dict(probe=probe, source="Razavi Fig. 3", time_s=float(times[position]),
                             experiment=measured, article_model=published, fdm=predicted,
                             digitized_error_bar=uncertainty, error_percentage_points=100.0 * (predicted - measured)))
        filename = "terminal_conversion_comparison"
        ylabel = "Magnetite conversion fraction"
        comparison_title = "Razavi and Keshavarz Alamdari, Fig. 3"
        ticks = [row["probe"] for row in rows]
    else:
        rows = []
        dp = np.array([row["dp_pellet_Pa"] for row in records])
        for t, (temperature, measured, published) in zip((1800, 3600, 5400), FJALLBORG_PRESSURE_DROP):
            if times[-1] < t - 1e-8:
                continue
            predicted = float(np.interp(t, times, dp)) / 1000.0
            rows.append(dict(inlet_setpoint_C=temperature, source="Fjällborg Table 7", time_s=t,
                             experiment=measured, article_model=published, fdm=predicted,
                             error_kPa=predicted - measured, relative_error_pct=100.0 * (predicted - measured) / measured))
        filename = "pressure_drop_comparison"
        ylabel = "Bed pressure drop (kPa)"
        comparison_title = "Fjällborg et al., Table 7"
        ticks = [f'{row["inlet_setpoint_C"]} °C' for row in rows]
    write_rows(output / f"{filename}.csv", rows)
    if plt is None or not rows:
        return
    fig, ax = plt.subplots(figsize=(7.2, 4.7), layout="constrained")
    fig.suptitle(comparison_title)
    positions = np.arange(len(rows))
    width = 0.25
    for offset, key, label, color in (
        (-1, "experiment", "Experiment", "#4676a2"),
        (0, "article_model", "Published model", "#9fa5a9"),
        (1, "fdm", "Present FDM", "#b0322b"),
    ):
        uncertainty = [row["digitized_error_bar"] for row in rows] if key == "experiment" and config.case == "razavi" else None
        bars = ax.bar(positions + offset * width, [row[key] for row in rows], width,
                      color=color, label=label, yerr=uncertainty, capsize=3)
        ax.bar_label(bars, fmt="%.3f" if config.case == "razavi" else "%.2f", fontsize=8, padding=2)
    ax.set(xticks=positions, xticklabels=ticks, ylabel=ylabel)
    if config.case == "razavi":
        ax.set_ylim(0.0, 1.17)
    else:
        ax.margins(y=0.19)
    ax.tick_params(direction="in")
    ax.grid(axis="y", color="#e0e3e6", lw=0.55)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3)
    fig.savefig(output / f"{filename}.png", dpi=260)
    plt.close(fig)


def write_comparisons(config, records, output, plots=True):
    plt = configure_plots() if plots else None
    compare_temperatures(config, records, output, plt)
    compare_terminal_values(config, records, output, plt)


def main():
    parser = argparse.ArgumentParser(description="二维轴对称焙烧杯气固耦合 FDM 和文献工况对比")
    parser.add_argument("--case", choices=("razavi", "fjallborg", "all", "original"), default="razavi",
                        help="焙烧循环、纯传热实验、两篇文献或原工况，默认 razavi")
    parser.add_argument("--nr", type=int, help="径向网格单元数，文献工况默认 72")
    parser.add_argument("--dz", type=float, help="目标轴向网格尺寸，m，文献工况默认 0.003")
    parser.add_argument("--dt", type=float, help="最大时间步，s，默认 0.5")
    parser.add_argument("--end-time", type=float, help="总过程时间，s，默认用所选工况的时间")
    parser.add_argument("--initial-water", type=float, help="初始湿基含水率，kg/kg，文献工况为零")
    parser.add_argument("--initial-gas-temperature-k", type=float, help="初始气温，K")
    parser.add_argument("--initial-solid-temperature-k", type=float, help="初始固温，K")
    parser.add_argument("--heating-pressure", type=float, help="抽风阶段顶端入口表总压，Pa")
    parser.add_argument("--cooling-pressure", type=float, help="鼓风阶段底端入口表总压，Pa")
    parser.add_argument("--thermal-only", action="store_true", help="关闭相变和化学反应")
    parser.add_argument("--fjallborg-htc", choices=tuple(FJALLBORG_HTC_LABELS),
                        help="Fjällborg 的床层气固对流关联式，默认 wakao")
    parser.add_argument("--fjallborg-cp", choices=FJALLBORG_CP_MODELS,
                        help="Fjällborg 的固相比热，默认 fdm，或以 650 J/(kg·K) 做常比热对照")
    parser.add_argument("--no-plots", action="store_true", help="只输出数值文件")
    parser.add_argument("--no-field-plots", action="store_true", help="保留网格和对比图，跳过每个时刻的云图")
    parser.add_argument("--mesh-only", action="store_true", help="仅输出网格和工况设置")
    parser.add_argument("--solver", choices=("pardiso", "scipy"), default="scipy",
                        help="稀疏求解后端，默认 scipy")
    parser.add_argument("--threads", type=int, default=DEFAULT_PARDISO_THREADS,
                        help=f"PARDISO 请求的线程数，默认 {DEFAULT_PARDISO_THREADS}")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parent / "results_literature_refined",
                        help="结果总目录。Fjällborg 子目录按换热关联式和固相比热命名")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads 必须是正整数")
    fjallborg_options = {
        name: getattr(args, name) for name in ("fjallborg_htc", "fjallborg_cp")
        if getattr(args, name) is not None
    }
    if fjallborg_options and args.case not in ("fjallborg", "all"):
        parser.error("Fjällborg 换热和比热选项需与 --case fjallborg 或 --case all 一起使用。")
    started_at = perf_counter()
    cases = ("razavi", "fjallborg") if args.case == "all" else (args.case,)
    for case in cases:
        base = case_defaults(case)
        options = {name: getattr(args, name) for name in (
            "nr", "dz", "dt", "end_time", "initial_water", "heating_pressure", "cooling_pressure",
            "initial_gas_temperature_k", "initial_solid_temperature_k",
        ) if getattr(args, name) is not None}
        if case == "fjallborg":
            options.update(fjallborg_options)
        if args.thermal_only:
            options.update(drying=False, condensation=False, calcination_ca=False,
                           calcination_mg=False, oxidation=False)
        cfg = replace(base, **options)
        try:
            cfg.validate()
        except ValueError as error:
            parser.error(str(error))
        output = args.output / case
        if case == "fjallborg":
            output /= f"{cfg.fjallborg_htc}_{cfg.fjallborg_cp}"
        print_elapsed(f"Case: {case}", started_at)
        if args.mesh_only:
            model = PackedBed(cfg)
            output.mkdir(parents=True, exist_ok=True)
            write_case_conditions(output, model)
            if not args.no_plots:
                write_mesh(output, model, configure_plots())
            print(f"Grid: {model.grid.r.size} × {model.grid.z.size}. {output.resolve()}")
            continue
        with configured_sparse_solver(args.solver, args.threads, started_at=started_at) as solve_linear:
            records = simulate(cfg, output, not args.no_plots, field_plots=not args.no_field_plots,
                               solve_linear=solve_linear, started_at=started_at)
        if case != "original":
            write_comparisons(cfg, records, output, not args.no_plots)
    elapsed_min = (perf_counter() - started_at) / 60.0
    print(f"总耗时 {elapsed_min:.2f} 分钟", flush=True)


if __name__ == "__main__":
    main()
