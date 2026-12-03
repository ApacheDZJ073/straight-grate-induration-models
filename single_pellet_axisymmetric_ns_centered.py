"""Single-pellet drying and magnetite oxidation

The axisymmetric pellet model uses finite volumes for heat and species
transport. The optional rectangular gas-domain solver uses Q2/Q1 finite
elements for velocity and pressure and finite volumes for scalar transport.
The script also includes a radial drying model and two oxidation models.

References

- Amani H, Alamdari EK, Ale Ebrahim H, Estupinan A, Peters B. 2022.
  Mathematical modeling of thermal behavior of single iron ore pellet during
  heat hardening oxidation. Journal of Thermal Analysis and Calorimetry.
  147(3):2293–2303. https://doi.org/10.1007/s10973-020-10532-1.
- Forsmo SPE, Forsmo SE, Samskog PO, Björkman BMT. 2008. Mechanisms in
  oxidation and sintering of magnetite iron ore green pellets. Powder
  Technology. 183(2):247–259. https://doi.org/10.1016/j.powtec.2007.07.032.
- Liang RQ, Yang S, Yan FS, He JC. 2013. Kinetics of oxidation reaction for
  magnetite pellets. Journal of Iron and Steel Research, International.
  20(9):16–20. https://doi.org/10.1016/S1006-706X(13)60150-8.
- Pu Z, Zhou F, Sun Y, Zhang M, Li BQ. 2021. Modelling and numerical
  simulation of isothermal oxidation of an individual magnetite pellet based
  on computational fluid dynamics. Journal of Iron and Steel Research,
  International. 28(7):799–808. https://doi.org/10.1007/s42243-020-00485-y.
- Ranz WE, Marshall WR Jr. 1952. Evaporation from drops. Chemical Engineering
  Progress. 48(3):141–146 and 48(4):173–180.
- Sandeep Kumar TK, Viswanathan NN, Ahmed H, Dahlin A, Andersson C,
  Björkman B. 2019. Developing the oxidation kinetic model for magnetite
  pellet. Metallurgical and Materials Transactions B. 50(1):162–172.
  https://doi.org/10.1007/s11663-018-1423-4.
- Thurlby JA. 1988. A dynamic mathematical model of the complete grate/kiln
  iron-ore pellet induration process. Metallurgical Transactions B.
  19(1):103–112. https://doi.org/10.1007/BF02666496.
- Tsukerman T, Duchesne C, Hodouin D. 2007. On the drying rates of
  individual iron oxide pellets. International Journal of Mineral
  Processing. 83(3–4):99–115. https://doi.org/10.1016/j.minpro.2007.06.004.

The drying comparisons use digitized curves from Tsukerman et al. The
oxidation comparisons use the Sandeep Kumar et al. curves, Forsmo et al.
measurements reproduced by Amani et al., and Liang et al. measurements
reported by Pu et al. The Thurlby coefficient is used in the shrinking-core
option. The optional --kumar-front-image argument accepts the original
Fig. 4 PNG from Sandeep Kumar et al. for a cropped micrograph comparison.
The image attribution is CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).

Commands

Use Python 3.10 or later.

    python -m pip install numpy scipy matplotlib
    python single_pellet_axisymmetric_ns_centered.py --help
    python single_pellet_axisymmetric_ns_centered.py --mode drying --drying-case C
    python single_pellet_axisymmetric_ns_centered.py --mode oxidation --oxidation-case kumar-973 --no-calibration
    python single_pellet_axisymmetric_ns_centered.py --mode drying --drying-case C --external-domain --threads 8
    python single_pellet_axisymmetric_ns_centered.py --mode drying --drying-case C --external-domain --mesh-only

Use --output PATH to set the results directory. Use --drying-model radial
for radial drying or --oxidation-model scm for shrinking-core oxidation.
Install pypardiso and threadpoolctl to use the optional PARDISO backend.

Outputs

- Drying exports include mass, temperature and moisture histories in CSV,
  pellet fields in NPZ, and drying-front data and figures.
- Oxidation exports include conversion and temperature histories, field
  arrays, oxidation fronts, literature comparisons, and calibration settings
  or fitted parameters in calibration.json.
- External-domain runs can additionally export the gas mesh and velocity
  plots, coupled_fields.npz, coupled_balances.csv, and exterior_domain.json.
  The mesh-only option exports mesh information for the rectangular
  external domain.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter

if __name__ == "__main__":
    for thread_var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                       "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[thread_var] = "1"
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.patches import Circle
from matplotlib.tri import LinearTriInterpolator, Triangulation
from scipy.linalg import solve_banded
from scipy.optimize import least_squares
from scipy.sparse import bmat, coo_matrix, csc_matrix, csr_matrix, diags, issparse
from scipy.sparse.linalg import splu, spsolve
from scipy.interpolate import RegularGridInterpolator
from scipy.integrate import BDF, solve_ivp
from scipy.optimize import brentq


DEFAULT_SOLVER_THREADS = 8
_SOLVER_RESOURCES = ContextVar("solver_resources", default=None)


@dataclass
class SolverResources:
    threads: int
    pool: ThreadPoolExecutor | None
    backend: str
    controller: object | None
    pardiso: object | None
    pardiso_error: type[Exception] | None
    used_pardiso: bool = False

    def uses_pardiso(self, matrix):
        return (self.pardiso is not None and matrix.dtype == np.float64
                and (self.backend == "pardiso" or matrix.shape[0] >= 2500))

    def solve_pardiso(self, matrix, rhs):
        self.used_pardiso = True
        try:
            with self.controller.limit(limits=self.threads):
                result = self.pardiso(matrix, rhs, squeeze=False)
            if not np.isfinite(result).all():
                raise ValueError("PARDISO returned a nonfinite solution.")
            return result.reshape(rhs.shape)
        except (self.pardiso_error, ValueError) as error:
            if self.backend == "pardiso":
                raise RuntimeError(f"PARDISO could not solve this system: {error}") from error
            self.pardiso = None
            print(f"PARDISO failed for a sparse system ({error}). Using SuperLU for subsequent solves.", flush=True)
            return None


@contextmanager
def solver_resources(threads, backend="auto"):
    if threads < 1:
        raise ValueError("--threads must be a positive integer.")
    try:
        from threadpoolctl import ThreadpoolController
    except ImportError:
        ThreadpoolController = None

    pardiso = pardiso_handle = pardiso_error = None
    backend_message = "SciPy SuperLU (serial sparse solve)"
    if backend == "pardiso" or (backend == "auto" and threads > 1):
        try:
            if ThreadpoolController is None:
                raise ImportError("threadpoolctl is required to control MKL threads")
            from pypardiso import spsolve as pardiso
            from pypardiso.pardiso_wrapper import PyPardisoError as pardiso_error
            from pypardiso.scipy_aliases import pypardiso_solver as pardiso_handle
        except (ImportError, OSError) as error:
            if backend == "pardiso":
                raise ValueError(f"PARDISO is unavailable ({error}). Install pypardiso and threadpoolctl.") from error
            pardiso = pardiso_handle = pardiso_error = None
            backend_message += ", install pypardiso and threadpoolctl for parallel sparse solves"

    controller = ThreadpoolController() if ThreadpoolController is not None else None
    if pardiso is not None:
        if any(pool["internal_api"] == "mkl" for pool in controller.info()):
            backend_message = "Intel oneMKL PARDISO for large sparse systems"
        elif backend == "pardiso":
            raise ValueError("The MKL runtime could not be detected for thread control.")
        else:
            pardiso = pardiso_handle = pardiso_error = None
            backend_message += ", MKL thread control unavailable"

    with ExitStack() as stack:
        if controller is not None:
            stack.enter_context(controller.limit(limits=1))
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=threads)) if threads > 1 else None
        resources = SolverResources(threads, pool, backend, controller, pardiso, pardiso_error)
        token = _SOLVER_RESOURCES.set(resources)
        print(f"Solver threads per case: {threads}. Sparse backend: {backend_message}.", flush=True)
        try:
            yield resources
        finally:
            _SOLVER_RESOURCES.reset(token)
            if resources.used_pardiso:
                pardiso_handle.free_memory(everything=True)


def solver_map(function, items):
    resources = _SOLVER_RESOURCES.get()
    if resources is not None and resources.pool is not None and len(items) > 1:
        return list(resources.pool.map(function, items))
    return list(map(function, items))


def solver_sections(size, minimum_per_thread):
    resources = _SOLVER_RESOURCES.get()
    threads = resources.threads if resources is not None else 1
    chunks = min(threads, max(1, size // minimum_per_thread))
    return tuple(slice(i * size // chunks, (i + 1) * size // chunks) for i in range(chunks))


def solve_momentum_system(matrix, rhs):
    resources = _SOLVER_RESOURCES.get()
    if resources is not None and resources.uses_pardiso(matrix):
        solution = resources.solve_pardiso(matrix, rhs)
        if solution is not None:
            return solution
    return spsolve(matrix, rhs, use_umfpack=False)


class CaseBDF(BDF):

    def __init__(self, *args, progress_label=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.progress_label = progress_label
        self.next_progress = perf_counter() + 15.0
        resources = _SOLVER_RESOURCES.get()
        if resources is None or not issparse(self.J) or not resources.uses_pardiso(self.J):
            return

        def factorize(matrix):
            self.nlu += 1
            matrix = matrix.tocsr()
            scipy_factor = None

            def solve(rhs):
                nonlocal scipy_factor
                if resources.uses_pardiso(matrix):
                    solution = resources.solve_pardiso(matrix, rhs)
                    if solution is not None:
                        return solution
                if scipy_factor is None:
                    scipy_factor = splu(matrix.tocsc())
                return scipy_factor.solve(rhs)

            return solve

        self.lu = factorize
        self.solve_lu = lambda solve, rhs: solve(rhs)

    def step(self):
        message = super().step()
        if self.progress_label and self.status == "running" and perf_counter() >= self.next_progress:
            print(f"{self.progress_label}: {self.t:.1f}/{self.t_bound:.1f} s of simulated time.", flush=True)
            self.next_progress = perf_counter() + 15.0
        return message



SCRIPT_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
PELLET_RADIUS_M = 0.006
PELLET_POROSITY = 0.30
PRESSURE_PA = 101325.0
R_GAS = 8.314462618
MW_O2 = 0.031998


def pellet_solid_cp(T_K: float | np.ndarray) -> float | np.ndarray:
    T = np.asarray(T_K, dtype=float)
    cp = np.where(T <= 950.15, 341.6 + 1.324 * T - 4.032e-4 * T**2,
                  np.where(T <= 1050.15, 1111.0, 999.0 + 0.0461 * T))
    return np.maximum(cp, 100.0)


def pellet_solid_k(T_K: float | np.ndarray) -> float | np.ndarray:
    T = np.asarray(T_K, dtype=float)
    k_poly = 19.8 - 4.7e-2 * T + 4.15e-5 * T**2 - 1.23e-8 * T**3
    return np.clip(0.279 * k_poly, 0.05, 20.0)



MW_WATER = 0.01801528
MW_DRY_AIR = 0.0289652
WATER_CRITICAL_K = 647.096
WATER_CRITICAL_PA = 22.064e6
SIGMA_SB = 5.670374419e-8
BED_AIR_GAS_CONSTANT = 287.0

BED_PELLET_MASS_FRACTIONS_RAW = np.array([0.095, 0.148, 0.300, 0.027, 0.1338, 0.117,
                                         0.0092, 0.170, 0.014, 0.0])
BED_PELLET_COMPONENT_DENSITIES = np.array([1000.0, 5220.0, 5170.0, 5240.0, 3965.0,
                                           2600.0, 2960.0, 3580.0, 2710.0, 3340.0])
BED_DRY_PELLET_SPECIFIC_VOLUME = float(
    np.sum(BED_PELLET_MASS_FRACTIONS_RAW[1:] / BED_PELLET_COMPONENT_DENSITIES[1:])
    / BED_PELLET_MASS_FRACTIONS_RAW[1:].sum()
)


def bed_pellet_dry_mass_density(initial_water_wet_fraction: float) -> float:
    water = initial_water_wet_fraction
    dry = 1.0 - water
    wet_specific_volume = water / BED_PELLET_COMPONENT_DENSITIES[0] + dry * BED_DRY_PELLET_SPECIFIC_VOLUME
    return dry / wet_specific_volume


@dataclass(frozen=True)
class DryingConfig:

    diameter_m: float = 2.0 * PELLET_RADIUS_M
    dry_density_kg_m3: float | None = None
    initial_water_wet_fraction: float = 0.08
    initial_temperature_K: float = 298.15
    gas_temperature_K: float = 373.15
    gas_velocity_m_s: float = 1.0
    gas_humidity_ratio: float = 0.010
    pressure_Pa: float = PRESSURE_PA
    porosity: float = PELLET_POROSITY
    critical_water_kg_m3: float | None = None
    transition_end_water_kg_m3: float | None = None
    reynolds: float | None = None
    mass_transfer_alpha: float = 1.0
    diffusion_beta: float = 4.5
    darcy_coefficient_s: float = 3.28e-7
    emissivity: float = 0.0
    radiation_temperature_K: float | None = None
    cells: int = 36
    duration_s: float = 1500.0
    output_step_s: float = 1.0
    max_step_s: float = 5.0

    @property
    def effective_dry_density_kg_m3(self) -> float:
        if self.dry_density_kg_m3 is not None:
            return self.dry_density_kg_m3
        return bed_pellet_dry_mass_density(self.initial_water_wet_fraction)

    @property
    def initial_water_kg_m3(self) -> float:
        f = self.initial_water_wet_fraction
        return self.effective_dry_density_kg_m3 * f / (1.0 - f)

    @property
    def transition(self) -> tuple[float, float]:
        start = self.critical_water_kg_m3
        if start is None:
            start = 0.70 * self.initial_water_kg_m3
        end = self.transition_end_water_kg_m3
        return start, start if end is None else end

    def validate(self) -> None:
        for name, value in vars(self).items():
            if value is not None and not math.isfinite(value):
                raise ValueError(f"{name} must be finite.")
        if not 0 <= self.initial_water_wet_fraction < 1 or not 0 < self.porosity < 1:
            raise ValueError("Use 0 <= initial wet-basis water < 1 and 0 < porosity < 1.")
        if min(self.diameter_m, self.effective_dry_density_kg_m3, self.pressure_Pa,
               self.initial_temperature_K, self.gas_temperature_K, self.mass_transfer_alpha,
               self.diffusion_beta, self.duration_s, self.output_step_s, self.max_step_s) <= 0:
            raise ValueError("Dimensions, absolute temperatures and pressure, factors and times must be positive.")
        if self.cells < 4 or int(self.cells) != self.cells:
            raise ValueError("Use an integer number of radial cells, at least four.")
        if min(self.gas_velocity_m_s, self.gas_humidity_ratio, self.darcy_coefficient_s) < 0:
            raise ValueError("Velocity, humidity ratio and Darcy coefficient must be nonnegative.")
        if self.reynolds is not None and self.reynolds < 0:
            raise ValueError("Reynolds number must be nonnegative.")
        if not 0 <= self.emissivity <= 1:
            raise ValueError("Emissivity must be between 0 and 1.")
        if self.radiation_temperature_K is not None and self.radiation_temperature_K <= 0:
            raise ValueError("Absolute radiation temperature must be positive.")
        start, end = self.transition
        if not 0 <= end <= start or (self.initial_water_kg_m3 > 0 and start == 0):
            raise ValueError("Use 0 <= transition end <= the first critical water concentration, which must be positive for wet pellets.")


@dataclass(frozen=True)
class DryingFrame:
    temperature_rate_K_s: np.ndarray
    water_kg_m3: np.ndarray
    surface_temperature_K: float
    front_temperature_K: float
    wet_radius_m: float
    film_weight: float
    film_rate_kg_s: float
    diffusion_rate_kg_s: float
    darcy_rate_kg_s: float
    heat_in_W: float
    latent_heat_W: float
    vapour_sensible_W: float
    energy_residual_W: float
    gas_temperature_K: float

    @property
    def drying_rate_kg_s(self) -> float:
        return self.film_rate_kg_s + self.diffusion_rate_kg_s + self.darcy_rate_kg_s


@dataclass(frozen=True)
class DryingHistory:
    time_s: np.ndarray
    faces_m: np.ndarray
    centers_m: np.ndarray
    temperature_K: np.ndarray
    water_mass_kg: np.ndarray
    dry_mass_kg: float
    frames: tuple[DryingFrame, ...]


@dataclass(frozen=True)
class DryingGas:
    temperature_K: float
    vapour_density_kg_m3: float
    vapour_cp_J_kg_K: float
    d_eff_m2_s: float
    reynolds: float
    h_area_W_K: float
    k_mass_m_s: float


def water_saturation_pressure_Pa(temperature_K: float | np.ndarray) -> float | np.ndarray:
    reduced_temperature = np.minimum(temperature_K / WATER_CRITICAL_K, 1.0)
    x = 1.0 - reduced_temperature
    exponent = (-7.765 * x + 1.458 * x**1.5 - 2.776 * x**3 - 1.233 * x**6)
    return WATER_CRITICAL_PA * np.exp(exponent / reduced_temperature)


def water_latent_heat_J_kg(temperature_K: float | np.ndarray) -> float | np.ndarray:
    t = np.minimum(temperature_K, WATER_CRITICAL_K)
    return 3.16e6 - 2495.45 * t + 0.29 * t**2


def liquid_water_cp_J_kg_K(temperature_K):
    t = np.clip(temperature_K, 273.15, WATER_CRITICAL_K)
    return (4184.0 / 18.0) * (7.17 + 2.56e-3 * t + 8.0e3 / t**2)


def drying_solid_properties(temperature_K: np.ndarray, water_kg_m3: np.ndarray,
                            dry_density_kg_m3: float):
    t = np.clip(temperature_K, 250.0, 2200.0)
    capacity = dry_density_kg_m3 * pellet_solid_cp(t) + water_kg_m3 * liquid_water_cp_J_kg_K(temperature_K)
    return capacity, pellet_solid_k(t)


def bed_gas_thermal_properties(temperature_K: float, operating_pressure_Pa: float):
    t = np.clip(temperature_K, 250.0, 2200.0)
    density = operating_pressure_Pa / (BED_AIR_GAS_CONSTANT * t)
    viscosity = 1.72e-5 * (t / 273.15)**1.5 * 386.15 / (113.0 + t)
    conductivity = 0.0021 * t**1.5 / (123.6 + t)
    heat_capacity = 881.0 + 0.31 * t - 7.98e-5 * t**2
    return density, viscosity, conductivity, heat_capacity


def pellet_gas_convection(temperature_K, pressure_Pa, diameter_m, gas_velocity_m_s, reynolds=None):
    density, viscosity, conductivity, cp = bed_gas_thermal_properties(temperature_K, pressure_Pa)
    if reynolds is None:
        reynolds = density * gas_velocity_m_s * diameter_m / viscosity
    prandtl = viscosity * cp / conductivity
    nu = 2.0 + 0.6 * math.sqrt(reynolds) * prandtl**(1.0 / 3.0)
    return density, viscosity, reynolds, conductivity * nu / diameter_m


def drying_gas_transfer(config: DryingConfig, t: float, area_m2: float) -> DryingGas:
    x = config.gas_humidity_ratio
    p_vapour = config.pressure_Pa * x / (MW_WATER / MW_DRY_AIR + x)
    vapour_density_kg_m3 = p_vapour * MW_WATER / (R_GAS * t)
    gas_density_kg_m3, gas_mu, reynolds, convection = pellet_gas_convection(
        t, config.pressure_Pa, config.diameter_m, config.gas_velocity_m_s, config.reynolds,
    )
    vapour_cp_J_kg_K = 8314.0 / 18.0 * (3.47 + 1.45e-3 * t + 1.2e4 / t**2)
    d_water_vapour = 2.58e-5 * (t / 300.0)**1.5 * (PRESSURE_PA / config.pressure_Pa)
    sc = gas_mu / (gas_density_kg_m3 * d_water_vapour)
    sh = 2.0 + 0.6 * math.sqrt(reynolds) * sc**(1.0 / 3.0)
    return DryingGas(
        t, vapour_density_kg_m3, vapour_cp_J_kg_K, d_water_vapour / config.diffusion_beta, reynolds,
        area_m2 * convection,
        config.mass_transfer_alpha * d_water_vapour * sh / config.diameter_m,
    )


class DryingPellet:

    def __init__(self, config: DryingConfig, gas_profile: np.ndarray | None = None):
        config.validate()
        self.config = config
        self.radius_m = config.diameter_m / 2.0
        self.faces_m = np.linspace(0.0, self.radius_m, int(config.cells) + 1)
        self.centers_m = 0.5 * (self.faces_m[:-1] + self.faces_m[1:])
        self.dr_m = self.faces_m[1] - self.faces_m[0]
        self.areas_m2 = 4.0 * math.pi * self.faces_m**2
        self.volumes_m3 = (4.0 * math.pi / 3.0) * np.diff(self.faces_m**3)
        self.volume_m3 = float(self.volumes_m3.sum())
        self.dry_density_kg_m3 = config.effective_dry_density_kg_m3
        self.dry_mass_kg = self.volume_m3 * self.dry_density_kg_m3
        self.initial_water_mass_kg = self.volume_m3 * config.initial_water_kg_m3
        self.critical_water, self.transition_end = config.transition
        self.temperature_radii_m = np.r_[self.centers_m, self.radius_m]
        self.gas_profile = drying_gas_profile(gas_profile)
        self.constant_gas = self.gas_transfer(config.gas_temperature_K)
        self.reynolds = self.constant_gas.reynolds
        self.radiation_factor_W_K4 = config.emissivity * SIGMA_SB * self.areas_m2[-1]

    def gas_transfer(self, t: float) -> DryingGas:
        return drying_gas_transfer(self.config, t, self.areas_m2[-1])

    def frame(self, temperature_K: np.ndarray, water_fraction_remaining: float,
              time_s: float = 0.0) -> DryingFrame:
        cfg = self.config
        gas = self.constant_gas
        if self.gas_profile is not None:
            gas = self.gas_transfer(float(np.interp(time_s, self.gas_profile[:, 0], self.gas_profile[:, 1])))
        radiation_K = cfg.radiation_temperature_K
        if radiation_K is None:
            radiation_K = gas.temperature_K
        radius = self.radius_m
        area = self.areas_m2[-1]
        bulk_water = cfg.initial_water_kg_m3 * max(float(water_fraction_remaining), 0.0)
        if bulk_water > 0:
            wet_core_water = max(bulk_water, self.critical_water)
            wet_radius = radius * (bulk_water / wet_core_water)**(1.0 / 3.0)
            wet_fractions = np.diff(np.minimum(self.faces_m, wet_radius)**3) / np.diff(self.faces_m**3)
            water = wet_core_water * wet_fractions
        else:
            wet_radius = 0.0
            water = np.zeros_like(temperature_K)

        if bulk_water <= 0:
            film_weight = 0.0
        elif bulk_water >= self.critical_water:
            film_weight = 1.0
        elif bulk_water <= self.transition_end:
            film_weight = 0.0
        else:
            film_weight = (bulk_water - self.transition_end) / (self.critical_water - self.transition_end)

        heat_capacity, k = drying_solid_properties(temperature_K, water, self.dry_density_kg_m3)
        conductance_s = 2.0 * area * k[-1] / self.dr_m

        def film_rate(surface_K):
            p_vapour = min(water_saturation_pressure_Pa(surface_K), cfg.pressure_Pa)
            saturation_density = p_vapour * MW_WATER / (R_GAS * surface_K)
            return film_weight * area * gas.k_mass_m_s * max(saturation_density - gas.vapour_density_kg_m3, 0.0)

        def boundary_heat(surface_K):
            return (
                gas.h_area_W_K * (gas.temperature_K - surface_K)
                + self.radiation_factor_W_K4 * (radiation_K**4 - surface_K**4)
            )

        if film_weight == 0.0 and self.radiation_factor_W_K4 == 0.0:
            surface_K = (
                conductance_s * temperature_K[-1] + gas.h_area_W_K * gas.temperature_K
            ) / (conductance_s + gas.h_area_W_K)
        else:
            def surface_residual(surface_K):
                return (
                    conductance_s * (temperature_K[-1] - surface_K) + boundary_heat(surface_K)
                    - water_latent_heat_J_kg(surface_K) * film_rate(surface_K)
                )
            upper_K = max(temperature_K[-1], gas.temperature_K, radiation_K) + 1.0
            lower_K = min(200.0, temperature_K[-1] - 1.0, gas.temperature_K - 1.0, radiation_K - 1.0)
            surface_K = brentq(surface_residual, max(1.0, lower_K), upper_K, xtol=1e-9)

        mass_film = film_rate(surface_K) if film_weight > 0.0 else 0.0
        latent_film = mass_film * water_latent_heat_J_kg(surface_K)
        radial_temperatures = np.r_[temperature_K, surface_K]
        front_K = float(np.interp(wet_radius, self.temperature_radii_m, radial_temperatures))
        mass_diffusion = 0.0
        mass_darcy = 0.0
        if 0.0 < wet_radius < radius and film_weight < 1.0:
            dry_shell_factor = radius * (radius - wet_radius) / wet_radius
            resistance = 1.0 / gas.k_mass_m_s + dry_shell_factor / gas.d_eff_m2_s
            p_sat = water_saturation_pressure_Pa(front_K)
            density_sat = min(p_sat, cfg.pressure_Pa) * MW_WATER / (R_GAS * front_K)
            mass_diffusion = (1.0 - film_weight) * area / resistance * max(
                density_sat - gas.vapour_density_kg_m3, 0.0
            )
            mass_darcy = (
                (1.0 - film_weight) * area * cfg.darcy_coefficient_s
                * max(p_sat - cfg.pressure_Pa, 0.0) / dry_shell_factor
            )

        mass_internal = mass_diffusion + mass_darcy
        latent_internal = mass_internal * water_latent_heat_J_kg(front_K)
        flux_W = np.zeros(self.areas_m2.size)
        k_harmonic = 2.0 / (1.0 / k[:-1] + 1.0 / k[1:])
        flux_W[1:-1] = self.areas_m2[1:-1] * k_harmonic * (temperature_K[:-1] - temperature_K[1:]) / self.dr_m
        flux_W[-1] = conductance_s * (temperature_K[-1] - surface_K)
        net_W = flux_W[:-1] - flux_W[1:]

        sensible_vapour_W = 0.0
        if mass_internal > 0.0:
            idx = float(np.clip(wet_radius / self.dr_m - 0.5, 0.0, net_W.size - 1))
            left = int(idx)
            right = min(left + 1, net_W.size - 1)
            net_W[left] -= (1.0 - (idx - left)) * latent_internal
            net_W[right] -= (idx - left) * latent_internal

            dry_face_temperatures = np.interp(
                np.maximum(self.faces_m, wet_radius), self.temperature_radii_m, radial_temperatures
            )
            sensible_by_cell = mass_internal * gas.vapour_cp_J_kg_K * np.diff(dry_face_temperatures)
            net_W -= sensible_by_cell
            sensible_vapour_W = float(sensible_by_cell.sum())

        heat_in = boundary_heat(surface_K)
        latent_total = latent_film + latent_internal
        return DryingFrame(
            net_W / (heat_capacity * self.volumes_m3), water, float(surface_K), front_K, wet_radius,
            film_weight, mass_film, mass_diffusion, mass_darcy, heat_in, latent_total, sensible_vapour_W,
            float(heat_in - latent_total - sensible_vapour_W - net_W.sum()),
            gas.temperature_K,
        )

    def simulate(self) -> DryingHistory:
        cfg = self.config
        sample_times = np.arange(0.0, cfg.duration_s, cfg.output_step_s)
        t_eval = np.r_[sample_times[sample_times < cfg.duration_s], cfg.duration_s]
        temperatures0 = np.full(self.centers_m.size, cfg.initial_temperature_K)
        initial_fraction = float(self.initial_water_mass_kg > 0.0)
        state0 = np.r_[temperatures0, initial_fraction]

        def rhs(time_s, state):
            frame = self.frame(state[:-1], state[-1], time_s)
            water_derivative = (
                -frame.drying_rate_kg_s / self.initial_water_mass_kg if initial_fraction else 0.0
            )
            return np.r_[frame.temperature_rate_K_s, water_derivative]

        solution = solve_ivp(
            rhs, (0.0, cfg.duration_s), state0, method="BDF", t_eval=t_eval,
            max_step=cfg.max_step_s, rtol=1e-6, atol=np.r_[np.full(temperatures0.size, 1e-4), 1e-9],
        )
        if not solution.success:
            raise RuntimeError(f"Drying solver stopped at t={solution.t[-1]:.4g} s. {solution.message}")
        fraction = solution.y[-1]
        if np.min(fraction) < -1e-7 or np.max(np.diff(fraction)) > 1e-7:
            raise RuntimeError("The computed moisture inventory is inconsistent. Reduce the maximum time step.")
        fraction = np.minimum.accumulate(np.clip(fraction, 0.0, 1.0))
        temperatures = solution.y[:-1].T
        frames = tuple(self.frame(temp, f, t) for temp, f, t in zip(temperatures, fraction, solution.t))
        return DryingHistory(
            solution.t, self.faces_m, self.centers_m, temperatures,
            self.initial_water_mass_kg * fraction, self.dry_mass_kg, frames,
        )





@dataclass(frozen=True)
class AxisymmetricDryingOptions:
    angular_cells: int = 12
    transfer_asymmetry: float = 0.25
    liquid_diffusivity_m2_s: float = 1.5e-7
    phase_change_coefficient_s_inv: float = 20.0
    front_water_fraction: float = 0.10
    exterior_transfer: str = "auto"

    def validate(self) -> None:
        if self.angular_cells < 4 or int(self.angular_cells) != self.angular_cells:
            raise ValueError("Use at least four angular cells.")
        if not 0.0 <= self.transfer_asymmetry < 1.0:
            raise ValueError("Transfer asymmetry must be in [0, 1).")
        if not 0.0 < self.front_water_fraction < 1.0:
            raise ValueError("The front water fraction must be between zero and one.")
        if not math.isfinite(self.liquid_diffusivity_m2_s) or self.liquid_diffusivity_m2_s < 0.0:
            raise ValueError("The liquid diffusivity must be finite and nonnegative.")
        if not math.isfinite(self.phase_change_coefficient_s_inv) or self.phase_change_coefficient_s_inv <= 0.0:
            raise ValueError("The phase change coefficient must be finite and positive.")
        if self.exterior_transfer not in ("auto", "reference-film", "resolved"):
            raise ValueError("Invalid drying surface transfer option.")


@dataclass(frozen=True)
class AxisymmetricDryingHistory:
    time_s: np.ndarray
    radial_faces_m: np.ndarray
    radial_centers_m: np.ndarray
    mu_faces: np.ndarray
    mu_centers: np.ndarray
    volumes_m3: np.ndarray
    temperature_K: np.ndarray
    water_kg_m3: np.ndarray
    vapour_density_kg_m3: np.ndarray
    surface_temperature_K: np.ndarray
    gas_temperature_K: np.ndarray
    water_mass_kg: np.ndarray
    vapour_mass_kg: np.ndarray
    outflow_water_kg: np.ndarray
    evaporation_rate_kg_s: np.ndarray
    film_evaporation_rate_kg_s: np.ndarray
    internal_evaporation_rate_kg_s: np.ndarray
    wet_surface_fraction: np.ndarray
    outlet_vapour_rate_kg_s: np.ndarray
    outlet_pressure_rate_kg_s: np.ndarray
    surface_heat_W: np.ndarray
    latent_heat_W: np.ndarray
    energy_residual_W: np.ndarray
    dry_mass_kg: float
    initial_water_kg_m3: float
    config: DryingConfig
    options: AxisymmetricDryingOptions
    gas_direction: str | None = None

    @property
    def upstream_index(self):
        return 0 if self.gas_direction == "up" else -1

    @property
    def mass_balance_residual_kg(self) -> np.ndarray:
        total = self.water_mass_kg + self.vapour_mass_kg
        return total + self.outflow_water_kg - total[0]


def drying_gas_profile(profile: np.ndarray | None) -> np.ndarray | None:
    if profile is None:
        return None
    profile = np.array(profile, dtype=float, copy=True)
    if (profile.ndim != 2 or profile.shape[1] != 2 or len(profile) < 2
            or not np.isfinite(profile).all() or np.any(np.diff(profile[:, 0]) <= 0.0)
            or profile[0, 0] < 0.0 or np.any(profile[:, 1] <= 0.0)):
        raise ValueError("A gas profile needs increasing times in seconds and positive temperatures in kelvin.")
    return profile


def water_sensible_properties(temperature_K):
    t_ref = 273.15
    t_liquid = np.clip(temperature_K, t_ref, WATER_CRITICAL_K)
    factor = 4184.0 / 18.0
    cp_liquid = liquid_water_cp_J_kg_K(t_liquid)
    h_liquid = factor * (
        7.17 * (t_liquid - t_ref)
        + 1.28e-3 * (t_liquid**2 - t_ref**2)
        + 8.0e3 * (1.0 / t_ref - 1.0 / t_liquid)
    ) + cp_liquid * (temperature_K - t_liquid)
    d_latent_d_temperature = np.where(temperature_K < WATER_CRITICAL_K, -2495.45 + 0.58 * temperature_K, 0.0)
    h_vapour = h_liquid + water_latent_heat_J_kg(temperature_K)
    return h_liquid, h_vapour, cp_liquid + d_latent_d_temperature


def positive_pressure_branch(pressure_difference_Pa):
    positive = np.maximum(pressure_difference_Pa, 0.0)
    ramp = np.minimum(positive, 10.0)
    return positive - ramp * (1.0 - ramp / 20.0)


RECTANGULAR_PELLET_RADIAL_CELLS = 48
RECTANGULAR_PELLET_ANGULAR_CELLS = 48
RECTANGULAR_PELLET_RADIAL_STRETCH = math.log(2.0)


def pellet_mu_faces(angular_cells, equal_polar_angle):
    fractions = np.linspace(-1.0, 1.0, int(angular_cells) + 1)
    if equal_polar_angle:
        return np.sin(0.5 * math.pi * fractions)
    return fractions


class AxisymmetricPelletGrid:

    def __init__(self, diameter_m, radial_cells, angular_cells, radial_stretch=0.0, equal_polar_angle=False):
        self.radius_m = 0.5 * diameter_m
        self.equal_polar_angle = equal_polar_angle
        self.radial_faces_m = np.linspace(0.0, self.radius_m, int(radial_cells) + 1)
        if radial_stretch:
            fraction = self.radial_faces_m / self.radius_m
            self.radial_faces_m = self.radius_m * np.expm1(-radial_stretch * fraction) / np.expm1(-radial_stretch)
        self.radial_faces_m[[0, -1]] = 0.0, self.radius_m
        self.radial_centers_m = 0.5 * (self.radial_faces_m[:-1] + self.radial_faces_m[1:])
        thickness = np.diff(self.radial_faces_m)
        if np.any(thickness <= 0.0):
            raise ValueError("Pellet radial cell thickness must be positive.")
        centre_distance = np.diff(self.radial_centers_m)
        self.mu_faces = pellet_mu_faces(angular_cells, equal_polar_angle)
        self.mu_centers = 0.5 * (self.mu_faces[:-1] + self.mu_faces[1:])
        dmu = np.diff(self.mu_faces)
        angular_distance = np.diff(self.mu_centers)
        self.angular_weights = 0.5 * dmu
        self.surface_area_m2 = 2.0 * math.pi * self.radius_m**2 * dmu
        self.surface_distance_m = 0.5 * thickness[-1]
        self.shape = self.radial_centers_m.size, self.mu_centers.size
        self.cell_count = math.prod(self.shape)
        self.volumes_m3 = 2.0 * math.pi / 3.0 * np.diff(self.radial_faces_m**3)[:, None] * dmu
        self.radial_metric_m = (2.0 * math.pi * self.radial_faces_m[1:-1]**2 / centre_distance)[:, None] * dmu
        self.radial_inward_weight = (0.5 * thickness[:-1] / centre_distance)[:, None]
        self.angular_inward_weight = 0.5 * dmu[:-1] / angular_distance
        self.angular_metric_m = (2.0 * math.pi * thickness[:, None]
                                 * (1.0 - self.mu_faces[1:-1]**2) / angular_distance)
        self.volume_m3 = float(self.volumes_m3.sum())

    def _face_conductances(self, coefficient):
        a, b = coefficient[:-1], coefficient[1:]
        w = self.radial_inward_weight
        radial = self.radial_metric_m * (a * b / (w * b + (1.0 - w) * a))
        a, b = coefficient[:, :-1], coefficient[:, 1:]
        w = self.angular_inward_weight
        angular = self.angular_metric_m * (a * b / (w * b + (1.0 - w) * a))
        return radial, angular

    def _conductive_rates(self, field, coefficient=None):
        if coefficient is None:
            radial, angular = self.radial_metric_m, self.angular_metric_m
        else:
            radial, angular = self._face_conductances(coefficient)
        return radial * (field[:-1] - field[1:]), angular * (field[:, :-1] - field[:, 1:])

    def _net_flux(self, radial, angular, surface=0.0):
        result = np.zeros(self.shape)
        result[:-1] -= radial
        result[1:] += radial
        result[:, :-1] -= angular
        result[:, 1:] += angular
        result[-1] -= surface
        return result

    def _surface_energy_balance(self, temperature, conductivity, gas_K, h_conv, radiation_K,
                                emissivity, extra_surface_sink=None):
        h_pellet = conductivity[-1] / self.surface_distance_m
        interior = temperature[-1]
        conductance = h_pellet + h_conv
        t_surface = (h_pellet * interior + h_conv * gas_K) / conductance
        radiation = emissivity * SIGMA_SB

        if extra_surface_sink is not None or radiation:
            for _ in range(10):
                sink = extra_surface_sink(t_surface) if extra_surface_sink is not None else 0.0
                residual = (h_pellet * (t_surface - interior) + h_conv * (t_surface - gas_K)
                            + radiation * (t_surface**4 - radiation_K**4) + sink)
                if np.max(np.abs(residual)) < 1e-7:
                    break
                delta_K = 0.01
                sink_forward = extra_surface_sink(t_surface + delta_K) if extra_surface_sink is not None else 0.0
                slope = conductance + 4.0 * radiation * t_surface**3 + (sink_forward - sink) / delta_K
                t_surface -= np.clip(residual / slope, -0.25 * t_surface, 0.25 * t_surface)

        incoming_heat = (h_conv * (gas_K - t_surface)
                         + radiation * (radiation_K**4 - t_surface**4)) * self.surface_area_m2
        return t_surface, incoming_heat




@dataclass(frozen=True)
class ExteriorFlowOptions:
    radial_cells: int = 44
    angular_refinement: int = 3
    radius_ratio: float = 10.0

    def validate(self):
        if self.radial_cells < 12 or self.angular_refinement < 1:
            raise ValueError("Use at least 12 exterior radial cells and a positive angular refinement.")
        if not math.isfinite(self.radius_ratio) or self.radius_ratio <= 2.0:
            raise ValueError("The outer gas radius must exceed two pellet radii.")


@dataclass(frozen=True)
class GasCylinder:
    tube_radius_m: float
    inlet_radius_m: float
    outlet_radius_m: float
    height_above_m: float
    height_below_m: float
    direction: str
    reference_flow_m3_s: float | None
    flow_reference_K: float | None
    geometry_source: str
    flow_source: str


@dataclass(frozen=True)
class RectangularGasOptions:
    radial_cells: int = 26
    angular_refinement: int = 2
    axial_cells: int | None = None
    tube_radius_m: float | None = None
    inlet_radius_m: float | None = None
    outlet_radius_m: float | None = None
    height_above_m: float | None = None
    height_below_m: float | None = None
    direction: str | None = None
    flow_m3_s: float | None = None
    flow_reference_K: float | None = None
    inlet_velocity_m_s: float | None = None
    case: str = "custom"

    def validate(self):
        if (self.radial_cells < 6 or self.angular_refinement < 1
                or (self.axial_cells is not None and self.axial_cells < 4)):
            raise ValueError("Use at least 6 near-pellet layers, 1 angular subdivision and 4 cells per half length.")
        if self.direction not in (None, "up", "down"):
            raise ValueError("Gas direction must be up or down.")
        for name in ("tube_radius_m", "inlet_radius_m", "outlet_radius_m", "height_above_m",
                     "height_below_m", "flow_reference_K"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value <= 0.0):
                raise ValueError(f"{name} must be finite and positive.")
        for name in ("flow_m3_s", "inlet_velocity_m_s"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value < 0.0):
                raise ValueError(f"{name} must be finite and nonnegative.")
        if self.flow_m3_s is not None and self.inlet_velocity_m_s is not None:
            raise ValueError("Specify an inlet velocity or a volume flow rate.")
        if self.flow_reference_K is not None and self.inlet_velocity_m_s is not None:
            raise ValueError("The gas flow reference temperature applies to a volume flow rate.")

    def geometry(self, radius_m):
        self.validate()
        tube, above, below, direction = 0.060, 0.180, 0.180, "down"
        reference_flow, reference_K = None, None
        source = "User geometry with editable custom defaults"
        flow_source = "Single-pellet configuration inlet velocity"
        if self.case.startswith("pu-"):
            source = "Pu et al. (2021), Fig. 1 and Table 1, with full-section inlet and outlet"
            flow_source = "Pu et al. (2021), Table 1 inlet velocity as printed"
        elif self.case.startswith("kumar-"):
            tube, above, below, direction = 0.0075, 0.150, 0.150, "up"
            reference_flow, reference_K = 300e-6 / 60, 298.15
            source = ("Kumar et al. (2019) TGA tube with centred pellet, full-section openings and "
                      "upward flow used in this calculation")
            flow_source = "Kumar et al. (2019), 300 mL/min referenced to 298.15 K"
        elif self.case.startswith("forsmo-"):
            tube, above, below, direction = 0.020, 0.100, 0.100, "up"
            source = "Forsmo et al. (2008) pellet with equivalent TGA tube geometry and upward flow"
            flow_source = "Existing Forsmo single-pellet inlet velocity estimate"
        elif self.case in ("A", "B", "C"):
            above, below, direction = 0.065, 0.065, "up"
            reference_flow = {"A": 40.0, "B": 60.0, "C": 80.0}[self.case] * 1e-3 / 60
            source = ("Tsukerman et al. (2007) for pellet size and flow; equivalent centred chamber "
                      "with full-section end openings as modelled here")
            flow_source = "Tsukerman et al. (2007), Table 1 suction flow applied at the model inlet conditions"

        tube = self.tube_radius_m if self.tube_radius_m is not None else tube
        inlet = self.inlet_radius_m if self.inlet_radius_m is not None else tube
        outlet = self.outlet_radius_m if self.outlet_radius_m is not None else tube
        above = self.height_above_m if self.height_above_m is not None else above
        below = self.height_below_m if self.height_below_m is not None else below
        direction = self.direction or direction
        if max(inlet, outlet) > tube:
            raise ValueError("Inlet and outlet radii must be at most the chamber radius.")
        if min(tube, above, below) <= radius_m:
            raise ValueError("The chamber radius and both centre-to-end heights must exceed the pellet radius.")
        if any(value is not None for value in (self.tube_radius_m, self.inlet_radius_m, self.outlet_radius_m,
                                               self.height_above_m, self.height_below_m, self.direction)):
            source += ". Includes user geometry overrides"
        if self.inlet_velocity_m_s is not None:
            reference_flow, reference_K = self.inlet_velocity_m_s * math.pi * inlet**2, None
            flow_source = "User inlet mean velocity and opening area"
        elif self.flow_m3_s is not None:
            reference_flow, reference_K = self.flow_m3_s, self.flow_reference_K
            flow_source = "User volume flow"
        elif self.flow_reference_K is not None:
            if reference_flow is None:
                raise ValueError("Provide a volume flow when setting its reference temperature.")
            reference_K = self.flow_reference_K
            flow_source += ". Uses the specified reference temperature"
        return GasCylinder(tube, inlet, outlet, above, below, direction, reference_flow, reference_K,
                           source, flow_source)


class RectangularGasMesh:

    def __init__(self, pellet, options):
        radius = pellet.radius_m
        self.geometry = geom = options.geometry(radius)
        self.pellet_radius_m = radius
        tube = geom.tube_radius_m
        tolerance = 1e-12 * max(tube, geom.height_above_m, geom.height_below_m)
        self.build_blocks(pellet, options)
        quads = self.quads
        xy = self.nodes_m[quads]
        edges = np.roll(xy, -1, axis=1) - xy
        reverse = self.cross(edges[:, 0], edges[:, 1]) < 0.0
        quads[reverse] = quads[reverse][:, [0, 3, 2, 1]]
        xy = self.nodes_m[quads]
        edges = np.roll(xy, -1, axis=1) - xy
        turns = self.cross(edges, np.roll(edges, -1, axis=1))
        if np.any(turns <= 0.0):
            raise ValueError("The gas mesh contains a folded or degenerate quadrilateral.")
        self.cell_vertices_m = xy
        orthogonal = self.cell_region == "orthogonal"
        if not np.all(np.any(edges[orthogonal] == 0.0, axis=2)):
            raise ValueError("An edge in the orthogonal gas blocks is not parallel to r or z.")
        self.cell_centres_m = xy.mean(axis=1)
        d1 = self.cross(xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0])
        d2 = self.cross(xy[:, 2] - xy[:, 0], xy[:, 3] - xy[:, 0])
        self.volumes_m3 = math.pi / 3.0 * (d1 * xy[:, [0, 1, 2], 0].sum(axis=1)
                                             + d2 * xy[:, [0, 2, 3], 0].sum(axis=1))
        self.shape = (len(quads),)
        edge_length = np.linalg.norm(edges, axis=2)
        sine = turns / (edge_length * np.roll(edge_length, -1, axis=1))
        self.minimum_corner_angle_deg = math.degrees(math.asin(float(np.clip(sine.min(), 0.0, 1.0))))

        local_faces = np.stack((quads, np.roll(quads, -1, axis=1)), axis=2)
        oriented = local_faces.reshape(-1, 2)
        faces, first, face_ids, counts = np.unique(np.sort(oriented, axis=1), axis=0, return_index=True,
                                                   return_inverse=True, return_counts=True)
        face_ids = face_ids.ravel()
        if np.any(counts > 2):
            raise ValueError("Gas mesh contains a non-manifold face.")
        self.faces = faces
        self.cell_faces = face_ids.reshape(-1, 4)
        self.owner = first // 4
        self.neighbour = np.full(len(faces), -1, dtype=int)
        other = first[face_ids] != np.arange(oriented.shape[0])
        self.neighbour[face_ids[other]] = np.flatnonzero(other) // 4
        edge_nodes = self.nodes_m[oriented[first]]
        tangent = edge_nodes[:, 1] - edge_nodes[:, 0]
        self.face_lengths_m = np.linalg.norm(tangent, axis=1)
        self.face_normals = np.column_stack((tangent[:, 1], -tangent[:, 0])) / self.face_lengths_m[:, None]
        face_centres = edge_nodes.mean(axis=1)
        self.face_area_m2 = 2.0 * math.pi * face_centres[:, 0] * self.face_lengths_m

        self.internal = interior = self.neighbour >= 0
        boundary = ~interior
        bottom_boundary = np.all(np.abs(edge_nodes[:, :, 1] + geom.height_below_m) <= tolerance, axis=1)
        top_boundary = np.all(np.abs(edge_nodes[:, :, 1] - geom.height_above_m) <= tolerance, axis=1)
        inlet_end, outlet_end = (top_boundary, bottom_boundary) if geom.direction == "down" else (bottom_boundary, top_boundary)
        r_high = edge_nodes[:, :, 0].max(axis=1)
        inlet = boundary & inlet_end & (r_high <= geom.inlet_radius_m + tolerance)
        outlet = boundary & outlet_end & (r_high <= geom.outlet_radius_m + tolerance)
        axis = boundary & (r_high <= tolerance)
        pellet_surface = boundary & np.all(np.abs(np.linalg.norm(edge_nodes, axis=2) - radius) <= tolerance, axis=1)
        side_wall = boundary & np.all(np.abs(edge_nodes[:, :, 0] - tube) <= tolerance, axis=1)
        wall = side_wall | (boundary & (top_boundary | bottom_boundary) & ~(inlet | outlet))
        if not np.all(interior | inlet | outlet | axis | pellet_surface | wall):
            raise ValueError("Unclassified boundary in the rectangular gas mesh.")
        if not (np.any(inlet) and np.any(outlet) and np.any(pellet_surface)):
            raise ValueError("Gas mesh must contain inlet, outlet and pellet boundary faces.")
        self.inlet, self.outlet, self.axis, self.wall, self.pellet_surface = inlet, outlet, axis, wall, pellet_surface
        for mask, opening in ((inlet, geom.inlet_radius_m), (outlet, geom.outlet_radius_m)):
            if not math.isclose(self.face_area_m2[mask].sum(), math.pi * opening**2, rel_tol=1e-9):
                raise ValueError("Discretized opening area differs from the specified circular opening area.")

        offset = face_centres - self.cell_centres_m[self.owner]
        offset[interior] = self.cell_centres_m[self.neighbour[interior]] - self.cell_centres_m[self.owner[interior]]
        self.normal_distance_m = np.sum(offset * self.face_normals, axis=1)
        if np.any(self.normal_distance_m <= 0.0):
            raise ValueError("Nonpositive normal distance in the rectangular gas mesh.")

        mu_ends = np.sort(edge_nodes[pellet_surface, :, 1] / radius, axis=1)
        overlap = (np.minimum(mu_ends[:, 1, None], pellet.mu_faces[None, 1:])
                   - np.maximum(mu_ends[:, 0, None], pellet.mu_faces[None, :-1]))
        area = 2.0 * math.pi * radius**2 * np.maximum(overlap, 0.0)
        self.surface_patch_area_m2 = area.sum(axis=1)
        if not np.allclose(area.sum(axis=0), pellet.surface_area_m2, rtol=1e-10, atol=0.0):
            raise ValueError("Gas-to-pellet surface mapping does not cover the pellet.")
        if np.any(self.surface_patch_area_m2 <= 0.0):
            raise ValueError("Invalid surface patch area in the rectangular gas mesh.")
        self.angular_projection = area / self.surface_patch_area_m2[:, None]
        self.surface_distribution = area / pellet.surface_area_m2
        self.first = self.owner[pellet_surface]
        self.boundary_labels = np.select((interior, inlet, outlet, axis, pellet_surface),
                                         ("interior", "inlet", "outlet", "axis", "pellet"), default="wall")

    def mesh_metadata(self, pellet_faces, pellet_mu_faces):
        def end_grid(face_mask):
            radial_width = self.face_lengths_m[face_mask]
            axial_depth = np.ptp(self.cell_vertices_m[self.owner[face_mask], :, 1], axis=1)
            return {
                "faces": int(face_mask.sum()),
                "radial_width_range_m": [float(radial_width.min()), float(radial_width.max())],
                "adjacent_axial_depth_range_m": [float(axial_depth.min()), float(axial_depth.max())],
            }

        def spacing_stats(spacing):
            adjacent = spacing[1:] / spacing[:-1]
            return {
                "spacing_range_m": [float(spacing.min()), float(spacing.max())],
                "adjacent_spacing_ratio_max": float(np.maximum(adjacent, 1.0 / adjacent).max(initial=1.0)),
            }

        transition = self.cell_region == "transition"
        between = self.internal & (transition[self.owner] | transition[self.neighbour])
        local = self.cell_vertices_m - self.cell_vertices_m[:, :1]
        area = 0.5 * self.cross(local, np.roll(local, -1, axis=1)).sum(axis=1)
        ratios = area[self.owner[between]] / area[self.neighbour[between]]
        ratios = np.maximum(ratios, 1.0 / ratios)
        return {
            "gas_mesh_topology": "One-to-one O-grid and geometry-adaptive orthogonal background",
            "gas_transition_layout": self.transition_layout,
            "gas_quadrilaterals": self.shape[0],
            "gas_vertices": len(self.nodes_m),
            "gas_smoothed_vertices": 0,
            "gas_shell_radius_m": self.shell_radius_m,
            "gas_shell_radius_range_m": [self.shell_radius_m, self.shell_radius_max_m],
            "gas_background_radial_cells": self.background_shape[0],
            "gas_background_axial_cells": self.background_shape[1],
            "gas_background_radial_grid": spacing_stats(self.background_spacing_m[0]),
            "gas_background_axial_grid": spacing_stats(self.background_spacing_m[1]),
            "gas_body_fitted_patch_r_max_m": self.patch_extent_m[0],
            "gas_body_fitted_patch_z_range_m": list(self.patch_extent_m[1:]),
            "gas_minimum_corner_angle_deg": self.minimum_corner_angle_deg,
            "gas_transition_adjacent_cell_area_ratio_max": float(ratios.max(initial=1.0)),
            "gas_cells_by_region": {name: int(np.count_nonzero(self.cell_region == name))
                                    for name in ("spherical_shell", "transition", "orthogonal")},
            "pellet_radial_cells": len(pellet_faces) - 1,
            "pellet_angular_cells": len(pellet_mu_faces) - 1,
            "pellet_max_sector_angle_deg": float(np.max(np.diff(np.arccos(pellet_mu_faces[::-1]))) * 180 / math.pi),
            "pellet_surface_cell_thickness_m": float(pellet_faces[-1] - pellet_faces[-2]),
            "pellet_axial_offset_from_chamber_midpoint_m": (
                0.5 * (self.geometry.height_below_m - self.geometry.height_above_m)
            ),
            "inlet_area_m2": float(self.face_area_m2[self.inlet].sum()),
            "outlet_area_m2": float(self.face_area_m2[self.outlet].sum()),
            "inlet_grid": end_grid(self.inlet),
            "outlet_grid": end_grid(self.outlet),
        }

    @staticmethod
    def graded_fraction(cells, strength):
        return np.expm1(strength * np.linspace(0.0, 1.0, cells + 1)) / np.expm1(strength)

    @staticmethod
    def quadrilaterals(ids):
        a, b = ids[:-1, :-1].ravel(), ids[1:, :-1].ravel()
        c, d = ids[1:, 1:].ravel(), ids[:-1, 1:].ravel()
        return np.column_stack((a, b, c, d))

    @staticmethod
    def cross(a, b):
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

    @staticmethod
    def background_axis(limit, patch, near_step, far_step, anchors=(), cells=None):
        growth = math.log(1.15)
        ramp_width = (far_step - near_step) / growth
        patch_measure = patch / near_step
        ramp_measure = math.log(far_step / near_step) / growth

        cuts = np.unique([0.0, patch, limit, *anchors])
        offset = np.maximum(cuts - patch, 0.0)
        measure = (np.minimum(cuts, patch) / near_step
                   + np.log1p(growth * np.minimum(offset, ramp_width) / near_step) / growth
                   + np.maximum(offset - ramp_width, 0.0) / far_step)
        counts = np.maximum(1, np.rint(np.diff(measure)).astype(int))
        if cells is not None:
            if len(counts) == 1:
                counts[0] = cells
            else:
                counts[0] = np.clip(round(cells * measure[1] / measure[-1]), 1, cells - 1)
                counts[1] = cells - counts[0]

        levels = [0.0]
        for k, count in enumerate(counts):
            m = np.linspace(measure[k], measure[k + 1], count + 1)[1:]
            excess = np.maximum(m - patch_measure, 0.0)
            x = (near_step * np.minimum(m, patch_measure)
                 + near_step * np.expm1(growth * np.minimum(excess, ramp_measure)) / growth
                 + far_step * np.maximum(excess - ramp_measure, 0.0))
            x[-1] = cuts[k + 1]
            levels.extend(x)
        return np.asarray(levels)

    def build_blocks(self, pellet, options):
        geom = self.geometry
        radius = pellet.radius_m
        tube, above, below = geom.tube_radius_m, geom.height_above_m, geom.height_below_m
        openings = np.unique([geom.inlet_radius_m, geom.outlet_radius_m])
        right_extent, top_extent, bottom_extent = [
            radius + min(0.72 * radius, 0.70 * (limit - radius))
            for limit in (tube, above, below)
        ]
        target = max(24, pellet.shape[1] * options.angular_refinement)
        near_step = (2.0 * right_extent + top_extent + bottom_extent) / target

        if tube - right_extent < 3.0 * near_step:
            right_extent = tube
        if above - top_extent < 3.0 * near_step:
            top_extent = above
        if below - bottom_extent < 3.0 * near_step:
            bottom_extent = below
        closest_opening = openings[np.argmin(abs(openings - right_extent))]
        if (right_extent < tube and closest_opening > radius
                and abs(closest_opening - right_extent) < 0.5 * near_step):
            right_extent = float(closest_opening)

        near_step = (2.0 * right_extent + top_extent + bottom_extent) / target
        length = above + below
        r_far_step = max(tube / 96.0, near_step, min(2.65 * near_step, tube / 40.0))
        z_far_step = max(length / 320.0, near_step, min(3.0 * near_step, length / 84.0))
        r = self.background_axis(tube, right_extent, near_step, r_far_step, openings)
        positive = self.background_axis(above, top_extent, near_step, z_far_step, cells=options.axial_cells)
        negative = self.background_axis(below, bottom_extent, near_step, z_far_step, cells=options.axial_cells)
        z = np.r_[-negative[:0:-1], positive]
        right = np.searchsorted(r, right_extent)
        lower, upper = np.searchsorted(z, [-bottom_extent, top_extent])
        self.background_shape = (r.size - 1, z.size - 1)
        self.background_spacing_m = (np.diff(r), np.diff(z))
        self.patch_extent_m = (float(r[right]), float(z[lower]), float(z[upper]))

        background = np.stack(np.meshgrid(r, z), axis=-1)
        background_ids = np.arange(r.size * z.size).reshape(background.shape[:2])
        seam = np.r_[background_ids[upper, :right + 1], background_ids[upper - 1:lower:-1, right],
                     background_ids[lower, right::-1]]
        keep = np.ones((z.size - 1, r.size - 1), dtype=bool)
        keep[lower:upper, :right] = False
        outer_quads = self.quadrilaterals(background_ids)[keep.ravel()]
        points = background.reshape(-1, 2)
        box = points[seam]
        ray_radius = np.linalg.norm(box, axis=1)
        direction = box / ray_radius[:, None]

        clearance = min(right_extent, top_extent, bottom_extent) - radius
        shell_depth = min(0.22 * radius, 0.35 * clearance)
        local_depth = np.minimum(0.22 * radius, 0.35 * (ray_radius - radius))
        shell_layers = max(2, round(0.42 * options.radial_cells))
        fraction = self.graded_fraction(shell_layers, 0.75)[:, None]
        shell = radius + fraction * (shell_depth + fraction**2 * (local_depth - shell_depth))
        shell[0], shell[-1] = radius, radius + local_depth
        shell_points = shell[:, :, None] * direction[None, :, :]
        self.shell_radius_m = float(shell[-1].min())
        self.shell_radius_max_m = float(shell[-1].max())

        seam_widths = (
            z[upper + 1] - z[upper] if upper < z.size - 1 else None,
            r[right + 1] - r[right] if right < r.size - 1 else None,
            z[lower] - z[lower - 1] if lower > 0 else None,
        )
        transition_points = self.transition_rings(shell_points[-2:], box, seam_widths,
                                                   options.radial_cells - shell_layers, near_step)
        rings = np.concatenate((shell_points, transition_points[1:-1]))
        ring_ids = len(points) + np.arange(np.prod(rings.shape[:2])).reshape(rings.shape[:2])
        fitted_quads = self.quadrilaterals(np.vstack((ring_ids, seam)))
        quads = np.concatenate((fitted_quads, outer_quads))

        used, inverse = np.unique(quads.ravel(), return_inverse=True)
        self.nodes_m = np.concatenate((points, rings.reshape(-1, 2)))[used]
        self.quads = inverse.reshape(quads.shape)
        self.shell_boundary_nodes = np.searchsorted(used, ring_ids[shell_layers])
        self.h_seam_nodes = np.searchsorted(used, seam)
        shell_quads = shell_layers * (len(seam) - 1)
        self.cell_region = np.repeat(("spherical_shell", "transition", "orthogonal"),
                                     (shell_quads, len(fitted_quads) - shell_quads, len(outer_quads)))

    def transition_rings(self, inner_rows, box, seam_widths, layers, near_step):
        inner, shell = inner_rows
        shift = box - shell
        distance = np.linalg.norm(shift, axis=1)
        on_side = box[:, 0] == box[:, 0].max()
        on_top = box[:, 1] == box[0, 1]
        angles = np.arctan2(box[:, 0], box[:, 1])
        corners = angles[np.flatnonzero(on_side)[[0, -1]]]
        fade = np.clip(np.min(abs(angles[:, None] - corners), axis=1) / (math.pi / 10.0), 0.0, 1.0)
        fade = fade**2 * (3.0 - 2.0 * fade)

        tangent = shift.copy()
        tangent[on_side, 0] = 0.0
        tangent[~on_side, 1] = 0.0
        widths = [near_step if width is None else width for width in seam_widths]
        end_depth = np.select((on_side, on_top), (widths[1], widths[0]), default=widths[2])
        isotropic_depth = np.minimum(near_step, 1.6 * distance / layers)
        at_wall = np.select((on_side, on_top),
                            (seam_widths[1] is None, seam_widths[0] is None),
                            default=seam_widths[2] is None)
        end_depth = isotropic_depth + fade * np.where(at_wall, 0.0, end_depth - isotropic_depth)
        segments_per_side = (
            np.count_nonzero(on_top) - 1, np.count_nonzero(on_side) - 1,
            np.count_nonzero(box[:, 1] == box[-1, 1]) - 1,
        )
        outside_area = np.linalg.norm(np.diff(box, axis=0), axis=1) * np.repeat(widths, segments_per_side)
        has_outside = np.repeat([width is not None for width in seam_widths], segments_per_side)

        start_slope = layers * np.linalg.norm(shell - inner, axis=1) / distance
        t = np.linspace(0.0, 1.0, layers + 1)[:, None]
        best_score = math.inf
        best = None
        for bend in (0.0, 0.55, 0.85, 1.0):
            turn = bend * fade[:, None] * tangent
            end_slope = layers * end_depth / np.linalg.norm(shift - turn, axis=1)
            scale = np.minimum(1.0, 3.0 / (start_slope + end_slope))
            for grading in (0.0, 0.65, 1.0):
                a = 1.0 + grading * (start_slope * scale - 1.0)
                b = 1.0 + grading * (end_slope * scale - 1.0)
                x = t**2 * (3.0 - 2.0 * t) + a * t * (1.0 - t)**2 - b * t**2 * (1.0 - t)
                fraction = x[:, :, None]
                rings = shell + fraction * shift + fraction**2 * (1.0 - fraction) * turn
                rings[0], rings[-1] = shell, box
                score = self.transition_quality(np.concatenate((inner[None], rings)), outside_area, has_outside)
                if score < best_score:
                    best, best_score = rings, score
                    self.transition_layout = f"One-to-one O-grid, bend {bend:g}, grading {grading:g}"
        if best is None:
            raise ValueError("Could not form a convex transition for the specified gas mesh.")
        return best

    @classmethod
    def transition_quality(cls, rings, outside_area, has_outside):
        ids = np.arange(np.prod(rings.shape[:2])).reshape(rings.shape[:2])
        cells = rings.reshape(-1, 2)[cls.quadrilaterals(ids)[:, ::-1]]
        edges = np.roll(cells, -1, axis=1) - cells
        turns = cls.cross(edges, np.roll(edges, -1, axis=1))
        if np.any(turns <= 0.0):
            return math.inf
        lengths = np.linalg.norm(edges, axis=2)
        min_sine = np.min(turns / (lengths * np.roll(lengths, -1, axis=1)))
        offsets = cells - cells[:, :1]
        areas = (0.5 * cls.cross(offsets, np.roll(offsets, -1, axis=1)).sum(axis=1)).reshape(
            len(rings) - 1, -1,
        )
        ratio = np.r_[(areas[1:] / areas[:-1]).ravel(), (areas[:, 1:] / areas[:, :-1]).ravel(),
                      (outside_area[has_outside] / areas[-1, has_outside])]
        return float(np.maximum(ratio, 1.0 / ratio).max() / min_sine**0.65)

    def scalar_operator(self, face_flow, diffusivity, advected_capacity):
        internal = self.internal
        owner, neighbour = self.owner[internal], self.neighbour[internal]
        diffusion = diffusivity * self.face_area_m2 / self.normal_distance_m
        q = advected_capacity * face_flow
        out = np.maximum(q[internal], 0.0)
        into = np.minimum(q[internal], 0.0)
        d = diffusion[internal]
        values = np.r_[d + out, d - into, -d + into, -d - out]
        n = self.shape[0]
        matrix = coo_matrix((values, (np.r_[owner, neighbour, owner, neighbour],
                                      np.r_[owner, neighbour, neighbour, owner])), shape=(n, n)).tocsc()
        open_faces = self.inlet | self.outlet
        boundary = np.bincount(self.owner[open_faces],
                               weights=np.maximum(q[open_faces], 0.0) + diffusion[open_faces] * self.inlet[open_faces],
                               minlength=n)
        half_cell = diffusivity * self.surface_patch_area_m2 / self.normal_distance_m[self.pellet_surface]
        return matrix + diags(boundary, format="csc"), half_cell


class AxisymmetricNavierStokes:

    def __init__(self, mesh, radius_m):
        self.mesh = mesh
        self.radius_m = radius_m
        nodes, quads = mesh.nodes_m / radius_m, mesh.quads
        n_faces, n_cells = len(mesh.faces), len(quads)
        self.n_pressure = len(nodes)
        self.n_velocity = self.n_pressure + n_faces + n_cells
        self.velocity_nodes = np.vstack((nodes, nodes[mesh.faces].mean(axis=1), nodes[quads].mean(axis=1)))
        self.velocity_cells = np.column_stack((quads, self.n_pressure + mesh.cell_faces,
                                               self.n_pressure + n_faces + np.arange(n_cells)))
        self.velocity_faces = np.column_stack((mesh.faces, self.n_pressure + np.arange(n_faces)))

        points, weights = np.polynomial.legendre.leggauss(4)
        xi, eta = (v.ravel() for v in np.meshgrid(points, points, indexing="ij"))
        quadrature = np.outer(weights, weights).ravel()
        i_corner = np.array([0, 1, 1, 0])
        j_corner = np.array([0, 0, 1, 1])
        q1_x, q1_y = (np.column_stack((1.0 - v, 1.0 + v)) / 2.0 for v in (xi, eta))
        dq1 = np.array([-0.5, 0.5])
        q1 = q1_x[:, i_corner] * q1_y[:, j_corner]
        ref_grad_q1 = np.stack((dq1[i_corner] * q1_y[:, j_corner], q1_x[:, i_corner] * dq1[j_corner]), axis=-1)
        vertices = nodes[quads]
        jac = np.einsum("tim,qiD->tqmD", vertices, ref_grad_q1, optimize=True)
        determinant = np.linalg.det(jac)
        if np.any(determinant <= 0.0):
            raise ValueError("Nonpositive quadrilateral mapping in the axisymmetric flow discretization.")
        inverse_jac = np.linalg.inv(jac)
        self.grad_q1 = np.einsum("qiD,tqDm->tqim", ref_grad_q1, inverse_jac, optimize=True)
        r = vertices[:, :, 0] @ q1.T
        self.weight = determinant * quadrature[None, :] * (2.0 * math.pi * r)

        i_velocity = np.r_[i_corner, 2, 1, 2, 0, 2]
        j_velocity = np.r_[j_corner, 0, 2, 1, 2, 2]
        q2_x, q2_y = (np.column_stack((0.5*v*(v - 1.0), 0.5*v*(v + 1.0), 1.0 - v*v))
                       for v in (xi, eta))
        dq2_x, dq2_y = (np.column_stack((v - 0.5, v + 0.5, -2.0*v)) for v in (xi, eta))
        self.basis = q2_x[:, i_velocity] * q2_y[:, j_velocity]
        ref_grad_q2 = np.stack((dq2_x[:, i_velocity] * q2_y[:, j_velocity],
                               q2_x[:, i_velocity] * dq2_y[:, j_velocity]), axis=-1)
        self.gradient = np.einsum("qiD,tqDm->tqim", ref_grad_q2, inverse_jac, optimize=True)
        nr, nz = self.gradient[:, :, :, 0], self.gradient[:, :, :, 1]
        shape = (n_cells, len(quadrature))
        self.q2 = np.broadcast_to(self.basis, (*shape, 9))
        pressure_basis = np.broadcast_to(q1, (*shape, 4))
        hoop = self.q2 / r[:, :, None]
        self.element_sections = solver_sections(n_cells, 120)

        def element_integrals(section):
            weight = self.weight[section]
            radial, axial = nr[section], nz[section]
            circumferential, pressure = hoop[section], pressure_basis[section]

            def integrate(left, right):
                return np.einsum("tqi,tq,tqj->tij", left, weight, right, optimize=True)

            rr = integrate(radial, radial)
            zz = integrate(axial, axial)
            return (2.0 * rr + zz + 2.0 * integrate(circumferential, circumferential),
                    rr + 2.0 * zz, integrate(axial, radial),
                    integrate(pressure, radial + circumferential), integrate(pressure, axial))

        blocks = solver_map(element_integrals, self.element_sections)
        rr, zz, rz, br, bz = (np.concatenate(values, axis=0) for values in zip(*blocks))
        self.rr = self.velocity_matrix(rr)
        self.zz = self.velocity_matrix(zz)
        self.rz = self.velocity_matrix(rz)
        divergence_shape = (self.n_pressure, self.n_velocity)
        self.br = self.assemble(br, quads, self.velocity_cells, divergence_shape)
        self.bz = self.assemble(bz, quads, self.velocity_cells, divergence_shape)

    @staticmethod
    def assemble(values, row_nodes, column_nodes, shape):
        rows = np.broadcast_to(row_nodes[:, :, None], values.shape)
        cols = np.broadcast_to(column_nodes[:, None, :], values.shape)
        return coo_matrix((values.ravel(), (rows.ravel(), cols.ravel())), shape=shape).tocsc()

    def velocity_matrix(self, values):
        return self.assemble(values, self.velocity_cells, self.velocity_cells, (self.n_velocity, self.n_velocity))

    def face_flow(self, velocity_m_s):
        edge_velocity = velocity_m_s[self.velocity_faces]
        edge_r = self.radius_m * self.velocity_nodes[self.velocity_faces, 0]
        weights = edge_r * np.array([1.0, 1.0, 4.0])
        integrated = (2.0 * math.pi / 6.0) * self.mesh.face_lengths_m[:, None] * np.einsum(
            "ei,eij->ej", weights, edge_velocity,
        )
        return np.sum(integrated * self.mesh.face_normals, axis=1)

    def convection_matrix(self, state, reynolds):
        n = self.n_velocity
        velocity = np.column_stack((state[:n], state[n:2*n]))

        def convection_block(section):
            local_u = velocity[self.velocity_cells[section]]
            weight = self.weight[section]
            u = np.einsum("qi,tik->tqk", self.basis, local_u, optimize=True)
            along = np.einsum("tqik,tqk->tqi", self.gradient[section], u, optimize=True)
            gal = np.einsum("tqi,tq,tqj->tij", self.q2[section], weight, along, optimize=True)

            q1_along = np.einsum("tqik,tqk->tqi", self.grad_q1[section], u, optimize=True)
            inverse_time = np.maximum(np.sum(np.abs(q1_along), axis=2), 1e-20)
            peclet = reynolds * np.sum(u*u, axis=2) / inverse_time
            tau = np.maximum(0.0, 1.0 - 1.0 / np.maximum(peclet, 1.0)) / inverse_time
            streamline = np.einsum("tqi,tq,tqj->tij", along, weight * tau, along, optimize=True)
            return gal + streamline

        contributions = np.concatenate(solver_map(convection_block, self.element_sections), axis=0)
        return reynolds * self.velocity_matrix(contributions)

    def solve(self, volume_flow_m3_s, density, viscosity):
        mesh = self.mesh
        if volume_flow_m3_s == 0.0:
            return np.zeros((mesh.shape[0], 2)), np.zeros(mesh.shape), np.zeros(len(mesh.faces)), 0.0
        started = perf_counter()

        n, m = self.n_velocity, self.n_pressure
        inlet_area = mesh.face_area_m2[mesh.inlet].sum()
        outlet_area = mesh.face_area_m2[mesh.outlet].sum()
        speed_scale = volume_flow_m3_s / min(inlet_area, outlet_area)
        reynolds = density * speed_scale * self.radius_m / viscosity
        no_slip = np.unique(self.velocity_faces[mesh.wall | mesh.pellet_surface].ravel())
        inlet = np.unique(self.velocity_faces[mesh.inlet].ravel())
        axis = np.unique(self.velocity_faces[mesh.axis].ravel())
        fixed_z = np.union1d(no_slip, inlet)
        fixed_r = np.union1d(fixed_z, axis)
        fixed = np.r_[fixed_r, n + fixed_z]
        free = np.setdiff1d(np.arange(2*n + m), fixed)

        boundary_velocity = np.zeros((n, 2))
        boundary_velocity[inlet, 1] = -1.0 if mesh.geometry.direction == "down" else 1.0
        boundary_velocity[no_slip] = 0.0
        flow_shape = -self.face_flow(boundary_velocity)[mesh.inlet].sum()
        if not flow_shape > 0.0:
            raise ValueError("The inlet requires a velocity degree of freedom inside the opening rim.")
        prescribed = np.zeros(2*n + m)
        prescribed[n:2*n] = boundary_velocity[:, 1] * (volume_flow_m3_s / (speed_scale * flow_shape))

        stokes = bmat([[self.rr, self.rz, -self.br.T],
                       [self.rz.T, self.zz, -self.bz.T],
                       [self.br, self.bz, None]], format="csc")

        def linear_solution(matrix):
            candidate = prescribed.copy()
            rhs = -matrix[free][:, fixed] @ prescribed[fixed]
            candidate[free] = solve_momentum_system(matrix[free][:, free], rhs)
            if not np.isfinite(candidate).all():
                raise RuntimeError("Non-finite velocity or pressure in the rectangular gas momentum equations.")
            return candidate

        state = linear_solution(stokes)
        steps = 1 + max(0, math.ceil(math.log(max(1.0, reynolds / 12.0), 1.7)))
        for stage_number, stage in enumerate(np.geomspace(min(12.0, reynolds), reynolds, steps), 1):
            relaxation = 1.0 if stage < 5.0 else 0.65
            last_error = math.inf
            for iteration in range(1, 101):
                c = self.convection_matrix(state, stage)
                adv = bmat([[c, None, None], [None, c, None],
                            [None, None, csc_matrix((m, m))]], format="csc")
                candidate = linear_solution(stokes + adv)
                error = float(np.max(np.abs(candidate[:2*n] - state[:2*n])))
                scale = max(1.0, float(np.max(np.abs(candidate[:2*n]))))
                if error <= 4e-7 * scale:
                    state = candidate
                    break
                if error > 1.25 * last_error:
                    relaxation = max(0.20, 0.7 * relaxation)
                state += relaxation * (candidate - state)
                last_error = error
            else:
                raise RuntimeError(f"Rectangular steady Navier–Stokes iteration did not converge at Re={stage:g}.")
            print(f"Gas N–S stage {stage_number}/{steps}: {iteration} iterations, "
                  f"{perf_counter() - started:.1f} s elapsed.", flush=True)

        velocity = speed_scale * np.column_stack((state[:n], state[n:2*n]))
        pressure = (viscosity * speed_scale / self.radius_m) * state[2*n:]
        cell_velocity = velocity[self.velocity_cells[:, -1]]
        face_flow = self.face_flow(velocity)
        face_flow[~(mesh.internal | mesh.inlet | mesh.outlet)] = 0.0
        corrected_flow, raw_error = self.conservative_flux(face_flow)
        return cell_velocity, pressure[mesh.quads].mean(axis=1), corrected_flow, raw_error

    def conservative_flux(self, face_flow):
        mesh = self.mesh
        columns = np.arange(len(mesh.faces))
        internal = mesh.internal
        incidence = coo_matrix((np.r_[np.ones(columns.size), -np.ones(internal.sum())],
                                (np.r_[mesh.owner, mesh.neighbour[internal]], np.r_[columns, columns[internal]])),
                               shape=(mesh.shape[0], columns.size)).tocsc()
        residual = incidence @ face_flow
        active = internal | mesh.outlet
        b = incidence[:, active]
        metric = mesh.face_area_m2[active] / mesh.normal_distance_m[active]
        potential = spsolve(b @ diags(metric) @ b.T, -residual)
        corrected = face_flow.copy()
        corrected[active] += metric * (b.T @ potential)
        return corrected, float(np.max(np.abs(residual)))


class AxisymmetricExteriorGrid:

    def __init__(self, options, pellet_angular_cells):
        options.validate()
        self.subdivisions = options.angular_refinement
        self.n_mu = pellet_angular_cells * self.subdivisions
        t = np.linspace(0.0, 1.0, options.radial_cells + 1)
        self.faces = 1.0 + (options.radius_ratio - 1.0) * np.expm1(4.5 * t) / np.expm1(4.5)
        self.centers = (self.faces[:-1] + self.faces[1:]) / 2.0
        self.mu_faces = np.linspace(-1.0, 1.0, self.n_mu + 1)
        self.mu = (self.mu_faces[:-1] + self.mu_faces[1:]) / 2.0
        self.dmu = 2.0 / self.n_mu
        self.shape = self.centers.size, self.n_mu
        self.indices = np.arange(math.prod(self.shape)).reshape(self.shape)
        self.first, self.last = self.indices[0], self.indices[-1]
        self.lower = np.r_[self.indices[:-1].ravel(), self.indices[:, :-1].ravel()]
        self.upper = np.r_[self.indices[1:].ravel(), self.indices[:, 1:].ravel()]
        self.volumes = np.broadcast_to(
            2.0 * math.pi * self.dmu * np.diff(self.faces**3)[:, None] / 3.0, self.shape,
        )
        self.radial_area = 2.0 * math.pi * self.dmu * self.faces[:, None]**2
        self.angular_area = (math.pi * np.diff(self.faces**2)[:, None]
                             * np.sqrt(np.maximum(0.0, 1.0 - self.mu_faces**2))[None, :])
        self.wall_distance = self.centers[0] - 1.0
        self.far_distance = self.faces[-1] - self.centers[-1]
        self.angular_projection = np.repeat(np.eye(pellet_angular_cells), self.subdivisions, axis=0)

    def _assemble(self, diffusion, flux, boundary):
        left, right = self.lower, self.upper
        inward = np.minimum(flux, 0.0)
        outward = np.maximum(flux, 0.0)
        values = np.r_[diffusion + outward, diffusion - inward, -diffusion + inward, -diffusion - outward]
        n = self.indices.size
        matrix = coo_matrix((values, (np.r_[left, right, left, right], np.r_[left, right, right, left])),
                            shape=(n, n)).tocsc()
        return matrix + diags(boundary, format="csc")

    def _edge_values(self, radial, angular):
        return np.r_[np.broadcast_to(radial, (self.shape[0] - 1, self.n_mu)).ravel(), angular.ravel()]

    def streamfunction_fluxes(self, normalized_psi):
        radial_phi = np.vstack((np.zeros(self.n_mu), (normalized_psi[:-1] + normalized_psi[1:]) / 2.0,
                                -np.full(self.n_mu, 0.5)))
        psi = np.zeros((len(self.faces), self.n_mu + 1))
        psi[:, 1:-1] = ((radial_phi[:, :-1] + radial_phi[:, 1:]) / 2.0
                         * self.faces[:, None]**2 * (1.0 - self.mu_faces[None, 1:-1]**2))
        return -2.0 * math.pi * np.diff(psi, axis=1), 2.0 * math.pi * np.diff(psi, axis=0)

    def flow(self, reynolds):
        if reynolds == 0:
            return np.zeros((self.shape[0] + 1, self.n_mu)), np.zeros((self.shape[0], self.n_mu + 1))

        n = self.indices.size
        w_mu = np.diff(self.mu_faces - self.mu_faces**3 / 3.0)
        w_volume = (np.diff(self.faces**5)[:, None] / 5.0 * w_mu).ravel()
        radial_diffusion = (self.faces[1:-1]**4 / np.diff(self.centers))[:, None] * w_mu
        angular_diffusion = (np.diff(self.faces**3)[:, None] / 3.0
                             * (1.0 - self.mu_faces[None, 1:-1]**2)**2 / self.dmu)
        wall = w_mu / self.wall_distance
        far = w_mu * self.faces[-1]**4 / self.far_distance
        face_diffusion = self._edge_values(radial_diffusion, angular_diffusion)
        boundary = np.zeros(n)
        boundary[self.first], boundary[self.last] = wall, far
        viscous = diags(1.0 / w_volume) @ self._assemble(face_diffusion, np.zeros_like(face_diffusion), boundary)
        coupling = np.zeros(n)
        coupling[self.first] = 2.0 * wall / (w_volume[self.first] * self.wall_distance**2)
        no_slip = diags(coupling, format="csc")
        minus_identity = -diags(np.ones(n), format="csc")
        load = np.zeros(2 * n)
        load[self.last] = -0.5 * far / w_volume[self.last]

        phi = spsolve(bmat([[viscous, minus_identity], [no_slip, viscous]], format="csc"), load)[:n]
        re_radius = 0.5 * reynolds
        stages = np.geomspace(min(12.0, re_radius), re_radius,
                               max(2, int(math.ceil(math.log(max(1.0, re_radius / 12.0), 1.65))) + 1))
        inverse_volume = diags(1.0 / self.volumes.ravel(), format="csc")
        for stage in np.unique(stages):
            relaxation = 0.65 if stage < 150.0 else 0.45
            for iteration in range(200):
                flux_r, flux_mu = self.streamfunction_fluxes(phi.reshape(self.shape))
                face_flux = self._edge_values(flux_r[1:-1], flux_mu[:, 1:-1])
                boundary[:] = 0.0
                boundary[self.last] = np.maximum(flux_r[-1], 0.0)
                convection = inverse_volume @ self._assemble(np.zeros_like(face_flux), face_flux, boundary)
                transport = viscous + stage * convection
                candidate = spsolve(bmat([[viscous, minus_identity], [no_slip, transport]], format="csc"), load)[:n]
                error = float(np.max(np.abs(candidate - phi)))
                if error <= 3.0e-7:
                    phi = candidate
                    break
                phi += relaxation * (candidate - phi)
                if iteration == 59:
                    relaxation *= 0.5
            else:
                raise RuntimeError(f"Steady exterior flow did not converge at Re={2.0 * stage:.5g}.")
        return self.streamfunction_fluxes(phi.reshape(self.shape))

    def scalar_operator(self, radius_m, radial_flux, angular_flux, diffusivity, advected_capacity=1.0):
        radial_diffusion = self.radial_area[1:-1] / np.diff(self.centers)[:, None]
        angular_diffusion = np.diff(self.faces)[:, None] * (2.0 * math.pi / self.dmu) * (
            1.0 - self.mu_faces[None, 1:-1]**2
        )
        face_diffusion = diffusivity * radius_m * self._edge_values(radial_diffusion, angular_diffusion)
        face_flux = advected_capacity * self._edge_values(radial_flux[1:-1], angular_flux[:, 1:-1])
        far_flux = advected_capacity * radial_flux[-1]
        prescribed_far = far_flux < 0.0 if np.any(far_flux != 0.0) else np.ones(self.n_mu, dtype=bool)
        outer_diffusion = diffusivity * radius_m * self.radial_area[-1, 0] / self.far_distance
        boundary = np.zeros(self.indices.size)
        boundary[self.last] = np.maximum(far_flux, 0.0) + prescribed_far * outer_diffusion
        return self._assemble(face_diffusion, face_flux, boundary)

    def velocity_components(self, radial_flux, angular_flux, radius_m):
        radial_velocity = radial_flux / (self.radial_area * radius_m**2)
        angular_velocity = np.divide(angular_flux, self.angular_area * radius_m**2,
                                     out=np.zeros_like(angular_flux), where=self.angular_area > 0.0)
        u_s = (radial_velocity[:-1] + radial_velocity[1:]) / 2.0
        u_mu = (angular_velocity[:, :-1] + angular_velocity[:, 1:]) / 2.0
        sin_theta = np.sqrt(1.0 - self.mu**2)
        return u_s * sin_theta - u_mu * self.mu, u_s * self.mu + u_mu * sin_theta


class ExteriorScalarTransport:

    def __init__(self, grid, operator, half_cell_conductance):
        self.grid = grid
        self.operator = operator
        self.factor = splu(self.operator.tocsc())
        count = grid.first.size
        source = np.zeros((self.operator.shape[0], count))
        source[grid.first, np.arange(count)] = 1.0
        self.first_cell_response = self.factor.solve(source)[grid.first, :]
        self.half_cell_conductance = half_cell_conductance
        resistance = self.first_cell_response + np.eye(count) / half_cell_conductance
        projection = grid.angular_projection
        self.surface_response = np.linalg.solve(resistance, projection)
        self.pellet_conductance = projection.T @ self.surface_response

    def surface_flux(self, interface, far_value):
        return self.surface_response @ (interface - far_value)

    def field(self, outward_flux, far_value):
        rhs = np.zeros(self.operator.shape[0])
        np.add.at(rhs, self.grid.first, outward_flux)
        delta = self.factor.solve(rhs)
        boundary_outflow = float(np.sum(self.operator @ delta))
        return (delta + far_value).reshape(self.grid.shape), boundary_outflow - float(np.sum(outward_flux))


class ExteriorGasDomain:

    def __init__(self, config, pellet, options, drying):
        self.radius_m = pellet.radius_m
        self.reference_K = config.gas_temperature_K
        self.pressure_Pa = config.pressure_Pa
        density, viscosity, conductivity, cp = bed_gas_thermal_properties(self.reference_K, config.pressure_Pa)
        fallback_velocity = config.gas_velocity_m_s
        if drying and config.reynolds is not None:
            fallback_velocity = config.reynolds * viscosity / (density * config.diameter_m)
        self.inlet_velocity_m_s = fallback_velocity
        self.inlet_at_top = True

        if isinstance(options, RectangularGasOptions):
            self.grid = grid = RectangularGasMesh(pellet, options)
            geometry = grid.geometry
            flow = geometry.reference_flow_m3_s
            if flow is None:
                flow = fallback_velocity * math.pi * geometry.inlet_radius_m**2
            elif geometry.flow_reference_K is not None:
                flow *= self.reference_K / geometry.flow_reference_K
            self.inlet_at_top = geometry.direction == "down"
            self.inlet_velocity_m_s = flow / (math.pi * geometry.inlet_radius_m**2)
            print(f"Axisymmetric gas N–S: {grid.shape[0]} cells, {geometry.direction} flow, "
                  f"Q={60e3 * flow:.6g} L/min at {self.reference_K:.2f} K. "
                  f"{geometry.geometry_source}.", flush=True)
            ns = AxisymmetricNavierStokes(grid, self.radius_m)
            velocity, self.pressure_gauge_Pa, self.face_flow_m3_s, self.raw_cell_flow_residual_m3_s = ns.solve(
                flow, density, viscosity,
            )
            self.velocity_radial_m_s, self.velocity_axial_m_s = velocity.T
            regular_faces = grid.internal
            imbalance = (np.bincount(grid.owner, weights=self.face_flow_m3_s, minlength=grid.shape[0])
                         - np.bincount(grid.neighbour[regular_faces], weights=self.face_flow_m3_s[regular_faces],
                                       minlength=grid.shape[0]))
            self.inlet_flow_m3_s = float(-self.face_flow_m3_s[grid.inlet].sum())
            self.outlet_flow_m3_s = float(self.face_flow_m3_s[grid.outlet].sum())
            step_error = max(np.max(np.abs(imbalance)), abs(self.inlet_flow_m3_s - flow),
                             abs(self.outlet_flow_m3_s - flow))
            if not math.isfinite(step_error) or step_error > max(1e-16, 1e-8 * flow):
                raise RuntimeError(f"Rectangular gas flow fails the volume balance, residual {step_error:.3e} m³/s.")
            self.external_patch_area_m2 = grid.surface_patch_area_m2
            self.surface_flux_distribution = grid.surface_distribution

            def scalar(diffusivity, capacity):
                return grid.scalar_operator(self.face_flow_m3_s, diffusivity, capacity)
        else:
            self.grid = grid = AxisymmetricExteriorGrid(options, pellet.shape[1])
            reynolds = density * fallback_velocity * config.diameter_m / viscosity
            flux_r, flux_mu = grid.flow(reynolds)
            flux_scale = fallback_velocity * self.radius_m**2
            self.radial_flux_m3_s = flux_scale * flux_r
            self.angular_flux_m3_s = flux_scale * flux_mu
            self.velocity_radial_m_s, self.velocity_axial_m_s = grid.velocity_components(
                self.radial_flux_m3_s, self.angular_flux_m3_s, self.radius_m,
            )
            imbalance = np.diff(self.radial_flux_m3_s, axis=0) + np.diff(self.angular_flux_m3_s, axis=1)
            self.external_patch_area_m2 = np.repeat(pellet.surface_area_m2, grid.subdivisions) / grid.subdivisions
            self.surface_flux_distribution = grid.angular_projection / grid.subdivisions

            def scalar(diffusivity, capacity):
                operator = grid.scalar_operator(self.radius_m, self.radial_flux_m3_s, self.angular_flux_m3_s,
                                                diffusivity, capacity)
                half_cell = diffusivity * self.radius_m * grid.radial_area[0, 0] / grid.wall_distance
                return operator, half_cell

        self.reynolds = density * self.inlet_velocity_m_s * config.diameter_m / viscosity
        self.max_cell_flow_residual_m3_s = float(np.max(np.abs(imbalance)))
        if drying:
            diffusivity = 2.58e-5 * (self.reference_K / 300.0)**1.5 * (PRESSURE_PA / config.pressure_Pa)
        else:
            diffusivity = bed_oxygen_molecular_diffusivity(self.reference_K, config.pressure_Pa)

        def build_transport(coefficients):
            return ExteriorScalarTransport(grid, *scalar(*coefficients))

        self.heat, self.species = solver_map(build_transport, ((conductivity, density * cp), (diffusivity, 1.0)))
        self.surface_distance_m = pellet.surface_distance_m
        self.surface_area_m2 = pellet.surface_area_m2

    def surface_energy(self, cell_K, k_s, far_K, radiation_K, emissivity, evaporate=None):
        solid = k_s * self.surface_area_m2 / self.surface_distance_m
        gas = self.heat.pellet_conductance
        radiation = emissivity * SIGMA_SB * self.surface_area_m2
        surface_K = np.linalg.solve(gas + np.diag(solid), gas @ np.full(len(solid), far_K) + solid * cell_K)

        if evaporate is not None or emissivity > 0.0:
            for _ in range(24):
                film, film_jacobian = evaporate(surface_K) if evaporate is not None else (0.0, 0.0)
                latent_heat = water_latent_heat_J_kg(surface_K)
                heat_in = gas @ (far_K - surface_K) + radiation * (radiation_K**4 - surface_K**4)
                residual = heat_in - solid * (surface_K - cell_K) - film * latent_heat
                if np.max(np.abs(residual)) < 1.0e-9:
                    break
                latent_slope = (water_latent_heat_J_kg(surface_K + 0.01) - latent_heat) / 0.01
                jacobian = (gas + np.diag(solid + 4.0 * radiation * surface_K**3 + film * latent_slope)
                            + latent_heat[:, None] * film_jacobian)
                update = np.linalg.solve(jacobian, residual)
                surface_K += np.clip(update, -0.15 * surface_K, 0.15 * surface_K)
            else:
                raise RuntimeError("The coupled gas-pellet surface energy balance did not converge.")
        return surface_K, gas @ (far_K - surface_K) + radiation * (radiation_K**4 - surface_K**4)

    def drying_surface(self, cell_K, k_s, far_K, radiation_K, emissivity, wet_fraction, pore_pressure,
                       pore_diffusivity, pressure_out, far_vapour_pressure):
        projection = self.grid.angular_projection
        wet = projection @ wet_fraction
        to_mass = MW_WATER / (R_GAS * self.reference_K)
        far_value = far_vapour_pressure * to_mass
        pore_value = projection @ pore_pressure * to_mass
        pore_diffusivity = projection @ (pore_diffusivity * self.reference_K / cell_K)
        response = self.species.first_cell_response
        gas_resistance = 1.0 / self.species.half_cell_conductance
        wet_conductance = wet / gas_resistance
        dry_conductance = (1.0 - wet) / (gas_resistance + self.surface_distance_m /
                                        (pore_diffusivity * self.external_patch_area_m2))
        pressure_flux = self.surface_flux_distribution @ pressure_out
        identity = np.eye(projection.shape[0])

        def moisture(surface_K, jacobian):
            saturation = np.minimum(water_saturation_pressure_Pa(surface_K), self.pressure_Pa) * to_mass
            saturation_on_patches = projection @ saturation
            active = wet_conductance > 0.0
            for _ in range(projection.shape[0] + 1):
                wet_g = wet_conductance * active
                system = identity + (dry_conductance + wet_g)[:, None] * response
                load = ((pore_value - far_value) * dry_conductance + pressure_flux
                        + (saturation_on_patches - far_value) * wet_g)
                flux = np.linalg.solve(system, load)
                near_vapour = far_value + response @ flux
                drive = saturation_on_patches - near_vapour
                new_active = (drive > 0.0) & (wet_conductance > 0.0)
                if np.array_equal(active, new_active):
                    break
                active = new_active
            else:
                raise RuntimeError("The wet-surface vapour boundary did not converge.")
            film = wet_g * drive
            if not jacobian:
                return projection.T @ film, projection.T @ (flux - film), flux
            sat_slope = (np.minimum(water_saturation_pressure_Pa(surface_K + 0.01), self.pressure_Pa)
                         * to_mass - saturation) / 0.01
            local_jac = wet_g[:, None] * projection * sat_slope
            flux_jac = np.linalg.solve(system, local_jac)
            film_jac = local_jac - wet_g[:, None] * (response @ flux_jac)
            return projection.T @ film, projection.T @ film_jac

        evaporation = (lambda ts: moisture(ts, True)) if np.any(wet_conductance > 0.0) else None
        surface_K, heat = self.surface_energy(cell_K, k_s, far_K, radiation_K, emissivity, evaporation)
        film, pore, patch_flux = moisture(surface_K, False)
        return surface_K, heat, film, pore, patch_flux, far_value


class AxisymmetricDryingPellet(AxisymmetricPelletGrid):

    def __init__(self, config: DryingConfig, options: AxisymmetricDryingOptions,
                 gas_profile: np.ndarray | None = None,
                 exterior: ExteriorFlowOptions | RectangularGasOptions | None = None, *, build_exterior: bool = True):
        config.validate()
        options.validate()
        self.config = config
        self.options = options
        self.gas_profile = drying_gas_profile(gas_profile)
        rectangular = isinstance(exterior, RectangularGasOptions)
        radial_stretch = RECTANGULAR_PELLET_RADIAL_STRETCH if rectangular else 0.0
        super().__init__(config.diameter_m, config.cells, options.angular_cells, radial_stretch,
                         equal_polar_angle=rectangular)
        self.dry_density_kg_m3 = config.effective_dry_density_kg_m3
        self.dry_mass_kg = self.volume_m3 * self.dry_density_kg_m3
        self.critical_water, self.transition_end = config.transition
        self.radial_volume_weights = self.volumes_m3[:, 0] / self.volumes_m3[:, 0].sum()
        self.film_span = self.critical_water - self.transition_end
        if self.film_span == 0.0:
            self.film_span = 0.02 * self.critical_water or 1.0
        self.film_transition_end = max(self.critical_water - self.film_span, 0.0)
        self.liquid_capacity_kg_m3 = 1000.0 * config.porosity
        self.initial_water_kg_m3 = config.initial_water_kg_m3
        self.water_availability_kg_m3 = max(0.02 * self.initial_water_kg_m3, 1e-3)
        self.total_area_m2 = 4.0 * math.pi * self.radius_m**2
        self.constant_gas = drying_gas_transfer(config, config.gas_temperature_K, self.total_area_m2)
        self.reynolds = self.constant_gas.reynolds
        humidity = config.gas_humidity_ratio
        self.gas_vapour_pressure_Pa = config.pressure_Pa * humidity / (MW_WATER / MW_DRY_AIR + humidity)
        if options.exterior_transfer == "resolved" and exterior is None:
            raise ValueError("Resolved drying transfer requires an exterior gas domain.")
        self.use_resolved_exterior = exterior is not None and (
            options.exterior_transfer == "resolved"
            or (options.exterior_transfer == "auto" and isinstance(exterior, ExteriorFlowOptions))
        )
        needs_exterior = exterior is not None and (build_exterior or self.use_resolved_exterior or not rectangular)
        self.exterior = ExteriorGasDomain(config, self, exterior, drying=True) if needs_exterior else None
        inlet_at_top, moving_gas = True, False
        if self.exterior is not None:
            inlet_at_top = self.exterior.inlet_at_top
            moving_gas = self.exterior.inlet_velocity_m_s > 0.0
        elif rectangular:
            geometry = exterior.geometry(self.radius_m)
            inlet_at_top = geometry.direction == "down"
            flow = geometry.reference_flow_m3_s
            moving_gas = self.reynolds > 0.0 if flow is None else flow > 0.0
        asymmetry = options.transfer_asymmetry if self.reynolds > 0.0 else 0.0
        if not inlet_at_top:
            asymmetry = -asymmetry
        self.surface_transfer_factor = 1.0 + asymmetry * self.mu_centers
        if exterior is None:
            self.gas_direction = "down" if np.ptp(self.surface_transfer_factor) > 0.0 else None
        else:
            self.gas_direction = ("down" if inlet_at_top else "up") if moving_gas else None
        self.local_jacobian_pattern = self._jacobian_sparsity()
        self.local_jacobian_columns = np.repeat(
            np.arange(self.local_jacobian_pattern.shape[1]), np.diff(self.local_jacobian_pattern.indptr)
        )
        i, j = np.indices(self.shape)
        colors = (i + 2 * j).ravel() % 5
        self.jacobian_colors = np.r_[colors, colors + 5, colors + 10]
        if self.use_resolved_exterior:
            outer = np.arange(self.cell_count).reshape(self.shape)[-1]
            outer = np.concatenate([outer + k * self.cell_count for k in range(3)])
            self.jacobian_colors[outer] = 15 + np.arange(outer.size)
        self.jacobian_groups = tuple(np.flatnonzero(self.jacobian_colors == color)
                                     for color in range(1 + int(self.jacobian_colors.max())))
        self.jacobian_step_floor = np.repeat([1.0, 0.02, 1e-4], self.cell_count)

    def _jacobian_sparsity(self):
        cells = np.arange(self.cell_count).reshape(self.shape)
        left = np.r_[cells[:-1].ravel(), cells[:, :-1].ravel()]
        right = np.r_[cells[1:].ravel(), cells[:, 1:].ravel()]
        diagonal = cells.ravel()
        rows = np.r_[diagonal, left, right]
        cols = np.r_[diagonal, right, left]
        local = coo_matrix((np.ones(rows.size, dtype=bool), (rows, cols)),
                           shape=(self.cell_count, self.cell_count)).tocsr()
        sectors = self.shape[1]
        accumulator_rows = csr_matrix(
            (np.ones(sectors, dtype=bool), (np.arange(sectors), cells[-1])),
            shape=(sectors, self.cell_count),
        )
        pattern = bmat([
            [local, local, local, None],
            [local, local, local, None],
            [local, local, local, None],
            [accumulator_rows, accumulator_rows, accumulator_rows, csr_matrix((sectors, sectors), dtype=bool)],
        ], format="csc")
        if not self.use_resolved_exterior:
            return pattern
        n = self.cell_count
        outer = np.concatenate([cells[-1] + k * n for k in range(3)])
        surface_rows = np.r_[outer, 3 * n + np.arange(self.shape[1])]
        rows = np.r_[np.repeat(surface_rows, outer.size), np.arange(3 * n)]
        cols = np.r_[np.tile(outer, surface_rows.size), np.tile(cells[-1] + n, 3 * self.shape[0])]
        return pattern + coo_matrix((np.ones(rows.size, dtype=bool), (rows, cols)), shape=pattern.shape).tocsc()

    def _jacobian(self, time_s, state):
        n = self.cell_count
        water = state[n:2 * n].reshape(self.shape)
        average = self.radial_volume_weights @ np.maximum(water, 0.0)
        coverage = self._ring_coverage(average)
        reference = self._evaluate(time_s, state, coverage)[0]
        physical = state[:3 * n]
        scale = np.maximum(np.abs(physical), self.jacobian_step_floor)
        direction = np.where(reference[:3 * n] >= 0.0, 1.0, -1.0)
        direction[n:2 * n] = 1.0
        perturbation = np.sqrt(np.finfo(float).eps) * scale * direction
        step = physical + perturbation - physical
        def color_difference(group):
            trial = state.copy()
            trial[group] += step[group]
            return self._evaluate(time_s, trial, coverage)[0] - reference

        evaluate = solver_map if self.use_resolved_exterior or n >= 1500 else map
        differences = np.asarray(list(evaluate(color_difference, self.jacobian_groups)))

        pattern = self.local_jacobian_pattern
        col = self.local_jacobian_columns
        values = differences[self.jacobian_colors[col], pattern.indices] / step[col]
        jacobian = csc_matrix((values, pattern.indices, pattern.indptr), shape=pattern.shape)

        transitioning = (coverage > 0.0) & (coverage < 1.0)
        if not np.any(transitioning):
            return jacobian
        if self.use_resolved_exterior:
            def coverage_difference(sector):
                shifted = coverage.copy()
                shifted[sector] = min(1.0, shifted[sector] + 1e-6)
                return (self._evaluate(time_s, state, shifted)[0] - reference) / (
                    shifted[sector] - coverage[sector]
                )

            sectors = np.flatnonzero(transitioning)
            for sector, sensitivity in zip(sectors, solver_map(coverage_difference, sectors)):
                rows = np.flatnonzero(sensitivity)
                cols = n + sector + self.shape[1] * np.arange(self.shape[0])
                weights = self.radial_volume_weights * (water[:, sector] >= 0.0) / self.film_span
                jacobian += coo_matrix(((sensitivity[rows, None] * weights).ravel(),
                                        (np.repeat(rows, cols.size), np.tile(cols, rows.size))),
                                       shape=jacobian.shape).tocsc()
            return jacobian
        coverage_step = 1e-6 * transitioning
        sensitivity = (self._evaluate(time_s, state, coverage + coverage_step)[0] - reference) / 1e-6
        rows = np.flatnonzero(sensitivity)
        sector = rows % self.shape[1]
        weights = self.radial_volume_weights * (water[:, sector].T >= 0.0)
        values = sensitivity[rows, None] * weights / self.film_span
        cols = n + sector[:, None] + self.shape[1] * np.arange(self.shape[0])
        chain = coo_matrix(
            (values.ravel(), (np.repeat(rows, self.shape[0]), cols.ravel())), shape=pattern.shape
        )
        return jacobian + chain.tocsc()

    def _enthalpy_flux(self, mass_radial, mass_angular, enthalpy, surface=0.0):
        radial = mass_radial * np.where(mass_radial >= 0.0, enthalpy[:-1], enthalpy[1:])
        angular = mass_angular * np.where(mass_angular >= 0.0, enthalpy[:, :-1], enthalpy[:, 1:])
        return self._net_flux(radial, angular, surface)

    def _capillary_potential(self, water):
        capacity = self.liquid_capacity_kg_m3
        saturation = np.minimum(water / capacity, 1.0)
        return self.options.liquid_diffusivity_m2_s * (
            0.25 * capacity * saturation**4 + np.maximum(water - capacity, 0.0)
        )

    def _ring_coverage(self, bulk_water):
        return np.clip((bulk_water - self.film_transition_end) / self.film_span, 0.0, 1.0)

    def _wet_surface_fraction(self, water, ring_coverage=None):
        if ring_coverage is None:
            ring_coverage = self._ring_coverage(self.radial_volume_weights @ water)
        surface_availability = np.minimum(water[-1] / self.water_availability_kg_m3, 1.0)
        return ring_coverage * surface_availability

    def _gas_pore_factor(self, water):
        return np.maximum(1.0 - water / self.liquid_capacity_kg_m3, 0.10)**2

    def _surface_exchange(self, temperature, conductivity, gas, film_mass_transfer):
        cfg = self.config
        h_conv = self.surface_transfer_factor * gas.h_area_W_K / self.total_area_m2
        film_active = np.any(film_mass_transfer > 0.0)

        def film_flux(surface_K):
            p_sat = np.minimum(water_saturation_pressure_Pa(surface_K), cfg.pressure_Pa)
            vapour_sat = p_sat * MW_WATER / (R_GAS * surface_K)
            return film_mass_transfer * np.maximum(vapour_sat - gas.vapour_density_kg_m3, 0.0)

        def film_heat(surface_K):
            return film_flux(surface_K) * water_latent_heat_J_kg(surface_K)

        t_surface, incoming_heat = self._surface_energy_balance(
            temperature, conductivity, gas.temperature_K, h_conv,
            cfg.radiation_temperature_K or gas.temperature_K, cfg.emissivity,
            film_heat if film_active else None,
        )
        film_rate = film_flux(t_surface) * self.surface_area_m2 if film_active else np.zeros_like(t_surface)
        return t_surface, incoming_heat, film_rate

    def _evaluate(self, time_s, state, ring_coverage=None, export_boundary=False):
        cfg = self.config
        temperature, water, vapour = state[:3 * self.cell_count].reshape(3, *self.shape)
        water_available = np.maximum(water, 0.0)
        gas = self.constant_gas
        if self.gas_profile is not None:
            gas_K = float(np.interp(time_s, self.gas_profile[:, 0], self.gas_profile[:, 1]))
            gas = drying_gas_transfer(cfg, gas_K, self.total_area_m2)

        capacity, conductivity = drying_solid_properties(temperature, water_available, self.dry_density_kg_m3)
        wet_fraction = self._wet_surface_fraction(water_available, ring_coverage)
        pore_fraction = 1.0 - wet_fraction
        gas_constant_vapour = R_GAS / MW_WATER
        f_vapour = gas_constant_vapour * temperature
        p_vapour = vapour * f_vapour
        p_saturation = water_saturation_pressure_Pa(temperature)
        if not cfg.darcy_coefficient_s:
            p_saturation = np.minimum(p_saturation, cfg.pressure_Pa)
        dry_driving_force = positive_pressure_branch(p_saturation - p_vapour) / f_vapour
        evaporation = (
            self.options.phase_change_coefficient_s_inv * pore_fraction * dry_driving_force
            * water_available / (water_available + self.water_availability_kg_m3)
        ) * self.volumes_m3

        liquid_radial, liquid_angular = self._conductive_rates(self._capillary_potential(water_available))
        gas_pore_factor = self._gas_pore_factor(water_available)
        vapour_diffusivity = gas.d_eff_m2_s * (temperature / gas.temperature_K)**1.5 * gas_pore_factor
        p_excess = positive_pressure_branch(p_vapour - cfg.pressure_Pa)
        p_diffusion = p_vapour - p_excess
        vapour_radial, vapour_angular = self._conductive_rates(p_diffusion, vapour_diffusivity / f_vapour)

        pressure_out = np.zeros_like(pore_fraction)
        if cfg.darcy_coefficient_s:
            permeability = cfg.darcy_coefficient_s * gas_pore_factor
            pressure_radial, pressure_angular = self._conductive_rates(p_excess, permeability)
            vapour_radial += pressure_radial
            vapour_angular += pressure_angular
            pressure_out = (
                pore_fraction * self.surface_area_m2 * permeability[-1] * p_excess[-1] / self.surface_distance_m
            )
        if not self.use_resolved_exterior:
            mass_film = self.surface_transfer_factor * gas.k_mass_m_s
            surface_K, surface_heat, film_evaporation = self._surface_exchange(
                temperature, conductivity, gas, wet_fraction * mass_film,
            )
            resistance = self.surface_distance_m / vapour_diffusivity[-1] + 1.0 / mass_film
            vapour_out = (
                pore_fraction * self.surface_area_m2 * (p_diffusion[-1] - self.gas_vapour_pressure_Pa)
                / (resistance * gas_constant_vapour * surface_K)
            ) + pressure_out
        else:
            surface_K, surface_heat, film_evaporation, vapour_out, patch_flux, far_vapour = (
                self.exterior.drying_surface(
                    temperature[-1], conductivity[-1], gas.temperature_K,
                    cfg.radiation_temperature_K or gas.temperature_K, cfg.emissivity,
                    wet_fraction, p_diffusion[-1], vapour_diffusivity[-1], pressure_out, self.gas_vapour_pressure_Pa,
                )
            )

        if export_boundary:
            if self.exterior is None:
                raise ValueError("Gas field export requires an exterior domain.")
            if self.use_resolved_exterior:
                patch_heat = self.exterior.heat.surface_flux(surface_K, gas.temperature_K)
            else:
                distribute = self.exterior.surface_flux_distribution
                film_conductance = self.surface_area_m2 * self.surface_transfer_factor * gas.h_area_W_K / self.total_area_m2
                patch_heat = distribute @ (film_conductance * (surface_K - gas.temperature_K))
                patch_flux = distribute @ (film_evaporation + vapour_out)
                far_vapour = self.gas_vapour_pressure_Pa * MW_WATER / (R_GAS * self.exterior.reference_K)
            return gas.temperature_K, patch_heat, patch_flux, far_vapour

        liquid_transport = self._net_flux(liquid_radial, liquid_angular, film_evaporation)
        vapour_transport = self._net_flux(vapour_radial, vapour_angular, vapour_out)
        liquid_net = liquid_transport - evaporation
        vapour_net = vapour_transport + evaporation

        heat_radial, heat_angular = self._conductive_rates(temperature, conductivity)
        latent_film = water_latent_heat_J_kg(surface_K) * film_evaporation
        heat_conduction = self._net_flux(heat_radial, heat_angular, latent_film - surface_heat)
        h_liquid, h_vapour, cp_vapour = water_sensible_properties(temperature)
        capacity += cfg.porosity * np.maximum(vapour, 0.0) * cp_vapour
        surface_liquid_enthalpy, surface_vapour_enthalpy, _ = water_sensible_properties(surface_K)
        boundary_enthalpy = vapour_out * np.where(vapour_out >= 0.0, h_vapour[-1], surface_vapour_enthalpy)
        liquid_enthalpy_net = self._enthalpy_flux(
            liquid_radial, liquid_angular, h_liquid, film_evaporation * surface_liquid_enthalpy
        )
        vapour_enthalpy_net = self._enthalpy_flux(vapour_radial, vapour_angular, h_vapour, boundary_enthalpy)
        latent = (h_vapour - h_liquid) * evaporation
        thermal_net = (
            heat_conduction + liquid_enthalpy_net + vapour_enthalpy_net
            - h_liquid * liquid_transport - h_vapour * vapour_transport - latent
        )

        water_out = vapour_out + film_evaporation
        total_out = float(water_out.sum())
        rate = np.r_[
            (thermal_net / (capacity * self.volumes_m3)).ravel(),
            (liquid_net / self.volumes_m3).ravel(),
            (vapour_net / (cfg.porosity * self.volumes_m3)).ravel(),
            water_out,
        ]
        energy_residual = (
            float((thermal_net + h_liquid * liquid_net + h_vapour * vapour_net).sum())
            - (surface_heat.sum() - boundary_enthalpy.sum() - (film_evaporation * surface_vapour_enthalpy).sum())
        )
        diagnostics = (
            gas.temperature_K, film_evaporation.sum(), evaporation.sum(),
            wet_fraction @ self.angular_weights, total_out,
            pressure_out.sum(), surface_heat.sum(), latent.sum() + latent_film.sum(), energy_residual,
        )
        return rate, surface_K, diagnostics

    def simulate(self, *, progress_label: str | None = None) -> AxisymmetricDryingHistory:
        cfg = self.config
        sample_times = np.arange(0.0, cfg.duration_s, cfg.output_step_s)
        time = np.r_[sample_times[sample_times < cfg.duration_s], cfg.duration_s]
        n = self.cell_count
        initial_vapour = self.gas_vapour_pressure_Pa * MW_WATER / (R_GAS * cfg.initial_temperature_K)
        state = np.r_[
            np.full(n, cfg.initial_temperature_K), np.full(n, self.initial_water_kg_m3),
            np.full(n, initial_vapour), np.zeros(self.shape[1]),
        ]
        atol = np.r_[np.full(n, 2e-4), np.full(n, 2e-5), np.full(n, 2e-9), np.full(self.shape[1], 2e-12)]
        started = perf_counter()
        if progress_label:
            print(f"{progress_label}: integrating to {cfg.duration_s:g} s on a "
                  f"{self.shape[0]} x {self.shape[1]} pellet grid.", flush=True)

        def integrate(method, max_step_s: float):
            progress = {"progress_label": progress_label} if method is CaseBDF else {}
            return solve_ivp(
                lambda t, y: self._evaluate(t, y)[0], (0.0, cfg.duration_s), state, method=method,
                t_eval=time, jac=self._jacobian, max_step=max_step_s, rtol=5e-6, atol=atol, **progress,
            )

        try:
            result = integrate(CaseBDF, cfg.max_step_s)
        except RuntimeError as error:
            if "Factor is exactly singular" not in str(error):
                raise
            result = integrate("Radau", 0.5 * cfg.max_step_s)
        if not result.success:
            raise RuntimeError(f"Axisymmetric drying stopped at t={result.t[-1]:.5g} s. {result.message}")
        if progress_label:
            print(f"{progress_label}: time integration complete in {perf_counter() - started:.1f} s. "
                  "Evaluating output snapshots.", flush=True)
        fields = result.y[:3 * n].T.reshape(len(time), 3, *self.shape)
        temperature, water, vapour = fields.transpose(1, 0, 2, 3)
        if not np.isfinite(result.y).all():
            raise RuntimeError("Non-finite values in the drying solution. Reduce --max-step-s.")
        if np.min(water) < -0.01 or np.min(vapour) < -1e-6:
            raise RuntimeError(
                f"Negative moisture exceeded solver tolerance (liquid {water.min():.3g}, "
                f"vapour {vapour.min():.3g} kg/m³). Reduce --max-step-s."
            )
        surface_temperature = np.empty((time.size, self.shape[1]))
        diagnostics = np.empty((time.size, 9))
        for i, (t, current) in enumerate(zip(time, result.y.T)):
            _, surface_temperature[i], diagnostics[i] = self._evaluate(t, current)

        gas_temperature, film, internal, wet_fraction, out_rate, pressure_rate, heat, latent, residual = diagnostics.T
        water = np.maximum(water, 0.0)
        vapour = np.maximum(vapour, 0.0)
        water_mass = np.sum(water * self.volumes_m3, axis=(1, 2))
        vapour_mass = cfg.porosity * np.sum(vapour * self.volumes_m3, axis=(1, 2))
        outflow_water = result.y[3 * n:].sum(axis=0)
        inventory = water_mass + vapour_mass
        balance_error = np.max(np.abs(inventory + outflow_water - inventory[0]))
        if balance_error > max(1e-10, 1e-6 * inventory[0]):
            raise RuntimeError(f"Water balance error {balance_error:.3g} kg exceeds solver tolerance.")
        return AxisymmetricDryingHistory(
            time, self.radial_faces_m, self.radial_centers_m, self.mu_faces, self.mu_centers,
            self.volumes_m3, temperature, water, vapour, surface_temperature, gas_temperature,
            water_mass, vapour_mass, outflow_water, film + internal, film, internal, wet_fraction,
            out_rate, pressure_rate, heat, latent,
            residual, self.dry_mass_kg, self.initial_water_kg_m3, cfg, self.options, self.gas_direction,
        )


def simulate_drying(config: DryingConfig, options: AxisymmetricDryingOptions | None,
                    gas_profile: np.ndarray | None = None,
                    exterior: ExteriorFlowOptions | RectangularGasOptions | None = None, *,
                    build_exterior: bool = True, progress_label: str | None = None,
                    ) -> DryingHistory | AxisymmetricDryingHistory:
    if options is None:
        if exterior is not None:
            raise ValueError("The exterior gas domain requires axisymmetric drying.")
        return DryingPellet(config, gas_profile).simulate()
    model = AxisymmetricDryingPellet(config, options, gas_profile, exterior, build_exterior=build_exterior)
    return model.simulate(progress_label=progress_label)



DRYING_WEIGHED_MASS_G = {"A": (54.36, 50.73), "B": (55.50, 51.62), "C": (55.17, 51.33)}

DRYING_CASE_PARAMETERS = {
    "A": (30.0, 60.0, 176.0, 20.0, 4.5, 1100.0, 0.596, 13000.0, 290.0),
    "B": (32.0, 100.0, 183.0, 38.9, 4.6, 1510.0, 0.461, 6000.0, 300.0),
    "C": (30.0, 150.0, 222.0, 138.0, 2.5, 2200.0, 0.381, 3000.0, 293.0),
}

DRYING_TEMPERATURE_SPECIMENS = {"A": (30.0, 55.9), "B": (30.0, 47.0), "C": (28.0, 44.6)}
PAPER_CASE_FIGURES = {"A": (2, 4), "B": (5,), "C": (6,)}


LITERATURE_SERIES = {
    (2, 'mass', 'measurements'): """
        0.0 54.390   49.9 54.362   176.9 54.340   292.9 54.275   398.3 54.197
        520.3 54.118   634.5 54.046   749.3 53.945   864.3 53.859   977.5 53.773
        1092.5 53.687   1208.0 53.587   1323.4 53.501   1441.6 53.415   1554.5 53.329
        1668.6 53.228   1783.6 53.142   1898.2 53.063   2013.7 52.984   2128.3 52.898
        2244.4 52.812   2354.7 52.726   2470.6 52.654   2583.2 52.568   2700.7 52.496
        2738.5 52.609   2818.6 52.425   2933.6 52.418   3048.7 52.296   3163.7 52.238
        3278.8 52.181   3396.5 52.123   3505.4 52.066   3623.9 52.023   3738.9 51.973
        3854.0 51.915   3970.3 51.865   4084.1 51.829   4199.1 51.786   4313.4 51.722
        4431.6 51.686   4544.2 51.650   4658.1 51.607   4775.6 51.578   4890.2 51.535
        5003.2 51.506   5121.0 51.478   5232.5 51.435   5348.3 51.406   5463.4 51.377
        5578.4 51.349   5693.5 51.320   5810.1 51.291   5925.2 51.263   6037.1 51.241
        6154.9 51.220   6271.1 51.191   6383.6 51.162   6500.0 51.148   6617.7 51.126
        6728.3 51.105   6843.6 51.090   6958.3 51.062   7077.0 51.047   7193.5 51.033
        7302.1 51.004   7421.3 50.990   7536.9 50.976   7650.4 50.961   7767.7 50.940
        7876.5 50.933   7999.6 50.904   8107.0 50.897   8228.3 50.890   8337.5 50.875
        8461.1 50.861   8570.8 50.846   8689.0 50.825   8798.6 50.818   8912.6 50.803
        9033.2 50.789   9146.0 50.782   9261.1 50.782   9373.8 50.760   9491.2 50.753
        9606.2 50.753   9717.9 50.746   9771.6 50.829   9836.3 50.732   9951.3 50.732
        10055.6 50.725   10181.4 50.717   10253.3 50.796   10307.6 50.703   10411.5 50.703
        10520.8 50.703   10612.8 50.775   10641.6 50.689   10727.9 50.775   10756.6 50.689
        10842.9 50.775   10871.7 50.689   10958.0 50.775   10986.7 50.689   11073.0 50.775
        11101.8 50.689   11188.1 50.689   11196.7 50.775   11307.0 50.760   11418.1 50.760
        11533.2 50.760   11648.2 50.760   11763.3 50.760   11881.6 50.760   11993.4 50.746
        12101.2 50.710   12223.5 50.674   12341.8 50.674   12434.4 50.703
    """,
    (2, 'mass', 'published_model'): """
        14.4 54.419   43.1 54.412   71.9 54.412   100.7 54.412   129.4 54.405
        158.2 54.397   186.9 54.390   215.7 54.376   244.5 54.369   273.2 54.354
        302.0 54.340   330.8 54.326   359.5 54.311   388.3 54.297   417.0 54.275
        445.8 54.261   474.6 54.240   503.3 54.218   532.1 54.204   560.8 54.182
        589.6 54.161   618.4 54.146   647.1 54.125   675.9 54.103   704.6 54.089
        733.4 54.067   762.2 54.046   790.9 54.024   819.7 54.003   848.5 53.981
        877.2 53.960   906.0 53.931   934.7 53.917   963.5 53.902   992.3 53.874
        1021.0 53.845   1049.8 53.831   1078.5 53.816   1107.3 53.788   1136.1 53.766
        1164.8 53.752   1193.6 53.723   1222.3 53.702   1251.1 53.680   1279.9 53.659
        1308.6 53.630   1337.4 53.615   1366.2 53.601   1394.9 53.572   1423.7 53.544
        1452.4 53.529   1481.2 53.515   1510.0 53.486   1538.7 53.465   1567.5 53.443
        1596.2 53.429   1625.0 53.400   1653.8 53.379   1682.5 53.350   1711.3 53.329
        1740.0 53.300   1768.8 53.271   1797.6 53.257   1826.3 53.242   1855.1 53.214
        1883.8 53.185   1912.6 53.171   1941.4 53.156   1970.1 53.128   1998.9 53.106
        2027.7 53.085   2056.4 53.063   2085.2 53.042   2113.9 53.027   2142.7 52.999
        2171.5 52.977   2200.2 52.956   2229.0 52.941   2257.7 52.912   2286.5 52.891
        2315.3 52.869   2344.0 52.855   2372.8 52.826   2401.5 52.805   2430.3 52.783
        2459.1 52.769   2487.8 52.740   2516.6 52.726   2545.4 52.697   2574.1 52.669
        2602.9 52.647   2631.6 52.626   2660.4 52.604   2689.2 52.575   2717.9 52.554
        2746.7 52.539   2775.4 52.525   2804.2 52.504   2833.0 52.475   2861.7 52.461
        2890.5 52.439   2919.2 52.425   2948.0 52.410   2976.8 52.396   3005.5 52.382
        3034.3 52.367   3063.1 52.353   3091.8 52.339   3120.6 52.331   3149.3 52.310
        3178.1 52.296   3206.9 52.281   3235.6 52.267   3264.4 52.253   3293.1 52.238
        3321.9 52.231   3350.7 52.209   3379.4 52.202   3408.2 52.202   3436.9 52.195
        3465.7 52.181   3494.5 52.166   3523.2 52.152   3552.0 52.145   3580.8 52.131
        3609.5 52.116   3638.3 52.102   3667.0 52.088   3695.8 52.080   3724.6 52.073
        3753.3 52.066   3782.1 52.052   3810.8 52.037   3839.6 52.023   3868.4 52.009
        3897.1 51.994   3925.9 51.980   3954.6 51.973   3983.4 51.973   4012.2 51.966
        4040.9 51.951   4069.7 51.937   4098.5 51.923   4127.2 51.908   4156.0 51.901
        4184.7 51.894   4213.5 51.887   4242.3 51.872   4271.0 51.858   4299.8 51.844
        4328.5 51.829   4357.3 51.815   4386.1 51.808   4414.8 51.793   4443.6 51.786
        4472.3 51.779   4501.1 51.772   4529.9 51.750   4558.6 51.750   4587.4 51.736
        4616.2 51.736   4644.9 51.729   4673.7 51.714   4702.4 51.693   4731.2 51.693
        4760.0 51.679   4788.7 51.679   4817.5 51.671   4846.2 51.664   4875.0 51.650
        4903.8 51.643   4932.5 51.636   4961.3 51.621   4990.0 51.614   5018.8 51.607
        5047.6 51.607   5076.3 51.593   5105.1 51.585   5133.8 51.578   5162.6 51.571
        5191.4 51.564   5220.1 51.549   5248.9 51.542   5277.7 51.535   5306.4 51.521
        5335.2 51.514   5363.9 51.506   5392.7 51.506   5421.5 51.492   5450.2 51.485
        5479.0 51.478   5507.7 51.478   5536.5 51.463   5565.3 51.463   5594.0 51.449
        5622.8 51.442   5651.5 51.435   5680.3 51.428   5709.1 51.420   5737.8 51.413
        5766.6 51.406   5795.4 51.406   5824.1 51.392   5852.9 51.385   5881.6 51.377
        5910.4 51.370   5939.2 51.363   5967.9 51.363   5996.7 51.349   6025.4 51.341
        6054.2 51.341   6083.0 51.341   6111.7 51.334   6140.5 51.327   6169.2 51.320
        6198.0 51.313   6226.8 51.306   6255.5 51.291   6284.3 51.291   6313.1 51.277
        6341.8 51.277   6370.6 51.277   6399.3 51.270   6428.1 51.263   6456.9 51.263
        6485.6 51.248   6514.4 51.248   6543.1 51.241   6571.9 51.234   6600.7 51.227
        6629.4 51.220   6658.2 51.212   6686.9 51.212   6715.7 51.205   6744.5 51.205
        6773.2 51.191   6802.0 51.191   6830.8 51.176   6859.5 51.176   6888.3 51.169
        6917.0 51.162   6945.8 51.162   6974.6 51.155   7003.3 51.148   7032.1 51.148
        7060.8 51.141   7089.6 51.141   7118.4 51.133   7147.1 51.133   7175.9 51.119
        7204.6 51.112   7233.4 51.112   7262.2 51.112   7290.9 51.105   7319.7 51.098
        7348.5 51.090   7377.2 51.083   7406.0 51.083   7434.7 51.083   7463.5 51.076
        7492.3 51.069   7521.0 51.062   7549.8 51.062   7578.5 51.062   7607.3 51.047
        7636.1 51.047   7664.8 51.040   7693.6 51.040   7722.3 51.033   7751.1 51.033
        7779.9 51.019   7808.6 51.011   7837.4 51.011   7866.2 51.011   7894.9 51.004
        7923.7 50.990   7952.4 50.990   7981.2 50.983   8010.0 50.983   8038.7 50.983
        8067.5 50.983   8096.2 50.976   8125.0 50.976   8153.8 50.968   8182.5 50.961
        8211.3 50.961   8240.0 50.961   8268.8 50.954   8297.6 50.954   8326.3 50.947
        8355.1 50.940   8383.8 50.940   8412.6 50.940   8441.4 50.940   8470.1 50.940
        8498.9 50.933   8527.7 50.918   8556.4 50.911   8585.2 50.911   8613.9 50.911
        8642.7 50.904   8671.5 50.897   8700.2 50.890   8729.0 50.882   8757.7 50.882
        8786.5 50.882   8815.3 50.882   8844.0 50.882   8872.8 50.875   8901.5 50.861
        8930.3 50.861   8959.1 50.861   8987.8 50.861   9016.6 50.861   9045.4 50.861
        9074.1 50.861   9102.9 50.854   9131.6 50.846   9160.4 50.839   9189.2 50.839
        9217.9 50.839   9246.7 50.839   9275.4 50.839   9304.2 50.839   9333.0 50.839
        9361.7 50.839   9390.5 50.832   9419.2 50.825   9448.0 50.818   9476.8 50.811
        9505.5 50.811   9534.3 50.811   9563.1 50.811   9591.8 50.811   9620.6 50.811
        9649.3 50.811   9678.1 50.811   9706.9 50.803   9735.6 50.796   9764.4 50.782
        9793.1 50.782   9821.9 50.782   9850.7 50.782   9879.4 50.782   9908.2 50.782
        9936.9 50.782   9965.7 50.782   9994.5 50.782   10023.2 50.782   10052.0 50.782
        10080.8 50.775   10109.5 50.768   10138.3 50.760   10167.0 50.760   10195.8 50.760
        10224.6 50.760   10253.3 50.760   10282.1 50.760   10310.8 50.760   10339.6 50.760
        10368.4 50.760   10397.1 50.760   10425.9 50.760   10454.6 50.760   10483.4 50.760
        10512.2 50.753   10540.9 50.746   10569.7 50.739   10598.5 50.732   10627.2 50.732
        10656.0 50.732   10684.7 50.732   10713.5 50.732   10742.3 50.732   10771.0 50.732
        10799.8 50.732   10828.5 50.732   10857.3 50.732   10886.1 50.732   10914.8 50.732
        10943.6 50.732   10972.3 50.732   11001.1 50.732   11029.9 50.732   11058.6 50.732
        11087.4 50.732   11116.2 50.732   11144.9 50.732   11173.7 50.732   11202.4 50.732
        11231.2 50.725   11260.0 50.717   11288.7 50.710   11317.5 50.703   11346.2 50.703
        11375.0 50.703   11403.8 50.703   11432.5 50.703   11461.3 50.703   11490.0 50.703
        11518.8 50.703   11547.6 50.703   11576.3 50.703   11605.1 50.703   11633.8 50.703
        11662.6 50.703   11691.4 50.703   11720.1 50.703   11748.9 50.703   11777.7 50.703
        11806.4 50.703   11835.2 50.703   11863.9 50.703   11892.7 50.703   11921.5 50.703
        11950.2 50.703   11979.0 50.703   12007.7 50.703   12036.5 50.703   12065.3 50.703
        12094.0 50.703   12122.8 50.703   12151.5 50.703   12180.3 50.703   12209.1 50.703
        12237.8 50.703   12266.6 50.703   12295.4 50.703   12324.1 50.703   12352.9 50.703
        12381.6 50.717
    """,
    (2, 'surface', 'measurements'): """
        0.0 292.486   54.9 295.393   83.3 297.322   141.8 299.340   271.3 300.880
        285.7 297.185   409.6 302.419   552.0 303.240   693.4 304.062   839.8 304.677
        978.4 304.883   1126.5 305.293   1264.1 305.293   1414.1 305.601   1553.6 305.806
        1697.4 306.114   1837.2 306.525   1982.1 306.730   2125.5 308.270   2259.7 308.988
        2413.5 309.194   2550.2 309.501   2696.4 310.015   2839.7 310.630   2983.0 311.246
        3122.1 312.273   3263.7 313.504   3408.0 314.531   3549.7 315.557   3699.0 316.584
        3830.8 317.815   3982.1 316.789   3986.1 318.636   4125.0 319.457   4232.1 318.226
        4273.3 320.279   4410.7 321.100   4554.7 321.921   4696.4 322.639   4839.3 323.460
        4983.4 323.974   5126.6 324.795   5263.7 325.616   5412.0 326.026   5554.0 326.642
        5694.5 327.463   5837.9 327.874   5980.3 328.387   6125.0 328.900   6271.4 329.516
        6412.5 329.927   6551.8 330.543   6694.5 330.953   6837.2 331.364   6985.5 331.774
        7126.4 332.185   7265.6 332.595   7410.7 332.903   7553.6 333.314   7697.0 333.622
        7837.8 334.032   7980.6 334.443   8123.5 334.648   8269.4 334.853   8410.7 335.264
        8553.6 335.674   8696.4 335.777   8839.3 335.982   8982.7 336.290   9121.4 336.496
        9265.8 336.701   9414.5 337.111   9555.2 337.317   9694.8 337.522   9835.9 337.830
        9983.7 338.138   10121.0 338.343   10271.4 338.343   10401.8 338.343   10557.1 338.754
        10676.3 338.651   10738.1 339.541   10845.2 338.856   10935.7 340.150   10985.4 339.164
        11071.4 338.959   11132.7 340.088   11253.2 339.314   11288.1 340.396   11403.6 340.396
        11556.4 340.191   11698.4 340.191   11841.1 340.191   11980.5 340.396   12125.0 340.601
        12267.9 340.601   12413.9 340.806   12553.6 340.601   12676.3 340.909   12841.3 340.601
        12982.1 340.601   13125.0 340.601   13267.9 340.601   13408.7 340.601   13558.8 340.806
        13696.4 340.704   13837.2 340.806   13982.1 340.806   14128.6 340.601   14267.9 340.601
        14410.7 340.601   14553.6 340.601   14696.4 340.601   14839.3 340.601   14982.1 340.601
        15125.0 340.601   15265.9 340.601   15357.1 340.499
    """,
    (2, 'surface', 'published_model'): """
        0.0 291.334   35.7 291.642   71.4 292.669   107.1 293.695   142.9 295.029
        178.6 295.850   214.3 296.569   250.0 297.698   285.7 298.724   321.4 299.135
        357.1 299.545   392.9 300.059   428.6 300.367   464.3 300.777   500.0 301.085
        535.7 301.393   571.4 301.496   607.1 301.598   642.9 301.701   678.6 301.906
        714.3 302.111   750.0 302.214   785.7 302.214   821.4 302.214   857.1 302.214
        892.9 302.214   928.6 302.214   964.3 302.214   1000.0 302.214   1035.7 302.214
        1071.4 302.214   1107.1 302.214   1142.9 302.214   1178.6 302.214   1214.3 302.214
        1250.0 302.317   1285.7 302.419   1321.4 302.522   1357.1 302.522   1392.9 302.522
        1428.6 302.522   1464.3 302.522   1500.0 302.522   1535.7 302.522   1571.4 302.522
        1607.1 302.522   1642.9 302.522   1678.6 302.522   1714.3 302.522   1750.0 302.522
        1785.7 302.522   1821.4 302.522   1857.1 302.522   1892.9 302.522   1928.6 302.522
        1964.3 302.522   2000.0 302.522   2035.7 302.522   2071.4 302.625   2107.1 302.830
        2142.9 303.240   2178.6 303.343   2214.3 303.651   2250.0 303.754   2285.7 303.651
        2321.4 303.446   2357.1 303.240   2392.9 303.138   2428.6 302.933   2464.3 303.035
        2500.0 303.035   2535.7 303.138   2571.4 303.240   2607.1 303.548   2642.9 304.062
        2678.6 304.267   2714.3 304.677   2750.0 304.985   2785.7 305.704   2821.4 306.114
        2857.1 306.320   2892.9 306.935   2928.6 307.346   2964.3 307.757   3000.0 308.167
        3035.7 308.680   3071.4 309.091   3107.1 309.604   3142.9 310.015   3178.6 310.323
        3214.3 310.836   3250.0 311.144   3285.7 311.657   3321.4 312.273   3357.1 312.478
        3392.9 312.786   3428.6 312.889   3464.3 313.504   3500.0 313.710   3535.7 313.915
        3571.4 314.326   3607.1 314.531   3642.9 314.736   3678.6 314.941   3714.3 315.352
        3750.0 315.455   3785.7 315.762   3821.4 316.070   3857.1 316.584   3892.9 316.686
        3928.6 316.789   3964.3 317.507   4000.0 317.610   4035.7 317.713   4071.4 317.918
        4107.1 318.021   4142.9 318.431   4178.6 318.636   4214.3 319.047   4250.0 319.150
        4285.7 319.150   4321.4 319.252   4357.1 319.560   4392.9 319.765   4428.6 319.868
        4464.3 320.073   4500.0 320.176   4535.7 320.279   4571.4 320.381   4607.1 320.689
        4642.9 320.792   4678.6 320.997   4714.3 321.305   4750.0 321.305   4785.7 321.510
        4821.4 321.613   4857.1 321.921   4892.9 322.126   4928.6 322.229   4964.3 322.434
        5000.0 322.434   5035.7 322.639   5071.4 322.845   5107.1 322.947   5142.9 323.152
        5178.6 323.255   5214.3 323.358   5250.0 323.460   5285.7 323.666   5321.4 323.871
        5357.1 324.076   5392.9 324.179   5428.6 324.282   5464.3 324.384   5500.0 324.487
        5535.7 324.589   5571.4 324.795   5607.1 324.795   5642.9 325.000   5678.6 325.000
        5714.3 325.103   5750.0 325.205   5785.7 325.308   5821.4 325.411   5857.1 325.513
        5892.9 325.616   5928.6 325.718   5964.3 325.821   6000.0 326.026   6035.7 326.026
        6071.4 326.232   6107.1 326.232   6142.9 326.437   6178.6 326.437   6214.3 326.540
        6250.0 326.642   6285.7 326.848   6321.4 326.848   6357.1 327.053   6392.9 327.053
        6428.6 327.155   6464.3 327.155   6500.0 327.258   6535.7 327.258   6571.4 327.361
        6607.1 327.463   6642.9 327.669   6678.6 327.669   6714.3 327.874   6750.0 327.874
        6785.7 328.079   6821.4 328.079   6857.1 328.284   6892.9 328.284   6928.6 328.490
        6964.3 328.490   7000.0 328.592   7035.7 328.695   7071.4 328.798   7107.1 328.900
        7142.9 329.003   7178.6 329.003   7214.3 329.106   7250.0 329.208   7285.7 329.311
        7321.4 329.311   7357.1 329.311   7392.9 329.413   7428.6 329.516   7464.3 329.516
        7500.0 329.721   7535.7 329.824   7571.4 329.927   7607.1 330.029   7642.9 330.029
        7678.6 330.132   7714.3 330.132   7750.0 330.235   7785.7 330.337   7821.4 330.440
        7857.1 330.440   7892.9 330.440   7928.6 330.440   7964.3 330.543   8000.0 330.645
        8035.7 330.748   8071.4 330.748   8107.1 330.850   8142.9 330.850   8178.6 330.748
        8214.3 330.850   8250.0 330.953   8285.7 331.158   8321.4 331.158   8357.1 331.261
        8392.9 331.364   8428.6 331.466   8464.3 331.466   8500.0 331.466   8535.7 331.569
        8571.4 331.774   8607.1 331.774   8642.9 331.877   8678.6 331.877   8714.3 331.877
        8750.0 331.877   8785.7 331.979   8821.4 332.082   8857.1 332.185   8892.9 332.185
        8928.6 332.185   8964.3 332.287   9000.0 332.390   9035.7 332.493   9071.4 332.493
        9107.1 332.493   9142.9 332.595   9178.6 332.698   9214.3 332.801   9250.0 332.903
        9285.7 332.903   9321.4 333.006   9357.1 333.109   9392.9 333.211   9428.6 333.314
        9464.3 333.314   9500.0 333.314   9535.7 333.314   9571.4 333.416   9607.1 333.416
        9642.9 333.519   9678.6 333.622   9714.3 333.622   9750.0 333.724   9785.7 333.827
        9821.4 333.827   9857.1 334.032   9892.9 334.032   9928.6 334.032   9964.3 334.032
        10000.0 334.032   10035.7 334.135   10071.4 334.238   10107.1 334.340   10142.9 334.340
        10178.6 334.340   10214.3 334.340   10250.0 334.340   10285.7 334.443   10321.4 334.545
        10357.1 334.648   10392.9 334.751   10428.6 334.751   10464.3 334.853   10500.0 334.853
        10535.7 335.059   10571.4 335.059   10607.1 335.161   10642.9 335.161   10678.6 335.161
        10714.3 335.161   10750.0 335.161   10785.7 335.264   10821.4 335.264   10857.1 335.367
        10892.9 335.367   10928.6 335.367   10964.3 335.367   11000.0 335.469   11035.7 335.572
        11071.4 335.572   11107.1 335.674   11142.9 335.880   11178.6 335.982   11214.3 336.188
        11250.0 336.393   11285.7 336.598   11321.4 336.701   11357.1 336.906   11392.9 337.009
        11428.6 337.111   11464.3 337.214   11500.0 337.419   11535.7 337.522   11571.4 337.625
        11607.1 337.625   11642.9 337.625   11678.6 337.727   11714.3 337.933   11750.0 337.933
        11785.7 338.138   11821.4 338.138   11857.1 338.240   11892.9 338.343   11928.6 338.343
        11964.3 338.343   12000.0 338.548   12035.7 338.548   12071.4 338.651   12107.1 338.548
        12142.9 338.548   12178.6 338.651   12214.3 338.651   12250.0 338.651   12285.7 338.651
        12321.4 338.651   12357.1 338.754   12392.9 338.959   12428.6 338.959   12500.0 339.267
        12535.7 339.164   12571.4 339.267   12607.1 339.267   12642.9 338.754   12678.6 338.959
        12714.3 339.062   12750.0 339.062   12785.7 338.959   12821.4 338.959   12857.1 338.959
        12892.9 338.959   12928.6 339.164   13035.7 338.959   13071.4 338.856   13107.1 339.164
        13142.9 339.164   13178.6 339.472   13214.3 339.677   13250.0 339.780   13285.7 339.267
        13321.4 339.164   13357.1 339.164   13392.9 339.472   13428.6 339.164   13464.3 339.267
        13535.7 339.677   13571.4 339.575   13607.1 339.780   13642.9 339.164   13678.6 339.164
        13714.3 339.062   13750.0 339.062   13785.7 339.164   13821.4 339.677   13857.1 339.677
        13892.9 339.164   13928.6 339.164   14000.0 339.677   14035.7 339.472   14071.4 339.164
        14107.1 339.267   14178.6 339.677   14214.3 339.472   14285.7 339.370   14321.4 339.164
        14357.1 339.677   14392.9 339.677   14428.6 339.575   14464.3 339.677   14500.0 339.575
        14535.7 339.575   14571.4 339.780   14607.1 339.164   14678.6 339.677   14714.3 339.677
        14750.0 339.780   14785.7 339.164   14821.4 339.267   14857.1 339.472   14892.9 339.677
        14928.6 339.472   14964.3 339.472   15000.0 339.472   15035.7 339.472   15071.4 339.370
        15107.1 339.472   15142.9 339.472   15178.6 339.677   15214.3 339.164   15250.0 339.164
    """,
    (2, 'surface', 'gas'): """
        71.4 329.619   107.1 335.469   142.9 342.757   178.6 344.194   214.3 341.935
        250.0 339.985   285.7 337.933   321.4 337.830   357.1 339.164   392.9 340.396
        428.6 341.012   464.3 340.191   500.0 339.985   535.7 340.088   571.4 339.985
        607.1 339.883   642.9 339.985   678.6 339.985   714.3 339.985   750.0 339.985
        785.7 339.677   821.4 339.575   857.1 339.780   892.9 340.088   928.6 340.396
        964.3 340.396   1000.0 340.499   1035.7 340.293   1071.4 340.293   1107.1 340.396
        1142.9 340.088   1178.6 339.472   1214.3 339.267   1250.0 339.575   1285.7 339.883
        1321.4 340.088   1357.1 339.883   1392.9 339.677   1428.6 339.575   1464.3 339.883
        1500.0 339.985   1535.7 339.677   1571.4 339.472   1607.1 339.472   1642.9 339.677
        1678.6 340.191   1714.3 340.704   1750.0 340.499   1785.7 339.985   1821.4 339.575
        1857.1 339.677   1892.9 339.677   1928.6 339.472   1964.3 339.575   2000.0 339.677
        2035.7 339.575   2071.4 339.164   2107.1 340.293   2142.9 346.760   2178.6 351.481
        2214.3 346.041   2250.0 342.757   2285.7 338.138   2321.4 335.264   2357.1 332.082
        2392.9 333.314   2428.6 340.704   2464.3 342.654   2500.0 341.217   2535.7 338.651
        2571.4 336.804   2607.1 336.804   2642.9 338.446   2678.6 339.985   2714.3 340.806
        2750.0 339.985   2785.7 339.164   2821.4 338.856   2857.1 338.959   2892.9 339.370
        2928.6 339.883   2964.3 339.883   3000.0 339.575   3035.7 339.267   3071.4 339.164
        3107.1 339.267   3142.9 339.164   3178.6 339.267   3214.3 339.267   3250.0 339.370
        3285.7 339.164   3321.4 339.062   3357.1 339.062   3392.9 339.062   3428.6 339.062
        3464.3 338.856   3500.0 338.959   3535.7 339.267   3571.4 339.267   3607.1 338.754
        3642.9 338.754   3678.6 339.472   3714.3 339.267   3750.0 339.062   3785.7 339.267
        3821.4 339.370   3857.1 339.267   3892.9 339.267   3928.6 339.267   3964.3 339.062
        4000.0 339.062   4035.7 339.267   4071.4 339.575   4107.1 339.780   4142.9 339.575
        4178.6 338.959   4214.3 338.856   4250.0 339.062   4285.7 339.062   4321.4 339.062
        4357.1 339.062   4392.9 339.062   4428.6 339.164   4464.3 338.856   4500.0 338.856
        4535.7 338.856   4571.4 338.959   4607.1 338.856   4642.9 338.856   4678.6 338.959
        4714.3 339.164   4750.0 339.370   4785.7 339.575   4821.4 339.677   4857.1 339.472
        4892.9 339.267   4928.6 339.575   4964.3 339.677   5000.0 339.472   5035.7 339.472
        5071.4 339.472   5107.1 339.267   5142.9 339.370   5178.6 339.883   5214.3 339.985
        5250.0 339.883   5285.7 339.985   5321.4 339.985   5357.1 339.575   5392.9 339.370
        5428.6 340.088   5464.3 340.088   5500.0 339.472   5535.7 339.164   5571.4 339.370
        5607.1 339.472   5642.9 339.472   5678.6 339.472   5714.3 339.575   5750.0 339.883
        5785.7 339.677   5821.4 339.267   5857.1 339.164   5892.9 339.267   5928.6 339.267
        5964.3 339.575   6000.0 339.677   6035.7 339.677   6071.4 339.575   6107.1 339.677
        6142.9 339.780   6178.6 339.883   6214.3 339.985   6250.0 339.677   6285.7 339.472
        6321.4 339.472   6357.1 339.677   6392.9 339.575   6428.6 340.088   6464.3 339.883
        6500.0 339.370   6535.7 339.164   6571.4 339.677   6607.1 340.088   6642.9 339.985
        6678.6 339.575   6714.3 339.370   6750.0 339.780   6785.7 340.293   6821.4 340.499
        6857.1 340.191   6892.9 339.472   6928.6 339.164   6964.3 339.062   7000.0 339.062
        7035.7 339.370   7071.4 340.088   7107.1 339.985   7142.9 339.370   7178.6 339.575
        7214.3 339.985   7250.0 340.088   7285.7 339.883   7321.4 339.985   7357.1 339.985
        7392.9 339.677   7428.6 339.883   7464.3 340.191   7500.0 340.396   7535.7 340.396
        7571.4 339.575   7607.1 339.472   7642.9 339.575   7678.6 339.575   7714.3 339.472
        7750.0 339.472   7785.7 339.472   7821.4 339.472   7857.1 339.472   7892.9 339.472
        7928.6 339.472   7964.3 339.472   8000.0 339.677   8035.7 339.575   8071.4 339.267
        8107.1 339.062   8142.9 339.062   8178.6 339.267   8214.3 339.267   8250.0 338.754
        8285.7 338.651   8321.4 339.164   8357.1 339.267   8392.9 339.164   8428.6 339.472
        8464.3 339.677   8500.0 339.575   8535.7 339.780   8571.4 339.985   8607.1 339.985
        8642.9 339.472   8678.6 339.575   8714.3 339.677   8750.0 339.780   8785.7 339.883
        8821.4 339.780   8857.1 339.780   8892.9 339.472   8928.6 339.267   8964.3 339.062
        9000.0 339.062   9035.7 339.164   9071.4 339.575   9107.1 339.677   9142.9 339.472
        9178.6 339.472   9214.3 339.472   9250.0 339.267   9285.7 339.164   9321.4 339.472
        9357.1 339.575   9392.9 339.677   9428.6 339.780   9464.3 339.677   9500.0 339.575
        9535.7 339.370   9571.4 339.164   9607.1 339.472   9642.9 340.293   9678.6 340.293
        9714.3 339.985   9750.0 339.985   9785.7 339.883   9821.4 339.575   9857.1 339.164
        9892.9 339.062   9928.6 339.370   9964.3 339.677   10000.0 339.677   10035.7 339.472
        10071.4 339.677   10107.1 339.575   10142.9 339.370   10178.6 339.267   10214.3 339.370
        10250.0 339.267   10285.7 339.472   10321.4 339.677   10357.1 339.677   10392.9 338.959
        10428.6 338.959   10464.3 339.472   10500.0 339.677   10535.7 339.780   10571.4 339.780
        10607.1 339.985   10642.9 340.088   10678.6 340.088   10714.3 338.959   10750.0 338.959
        10785.7 340.088   10821.4 340.191   10857.1 340.088   10892.9 339.575   10928.6 339.575
        10964.3 339.780   11000.0 340.499   11035.7 340.601   11107.1 339.062   11142.9 339.267
        11178.6 339.575   11214.3 339.985   11250.0 339.985   11285.7 339.780   11321.4 339.575
        11357.1 339.370   11392.9 339.370   11428.6 339.370   11500.0 340.396   11535.7 340.293
        11607.1 339.370   11642.9 339.370   11678.6 339.164   11714.3 338.959   11750.0 338.959
        11785.7 339.267   11821.4 339.164   11857.1 339.062   11892.9 339.267   11928.6 339.370
        11964.3 339.370   12000.0 339.370   12035.7 339.472   12071.4 339.267   12107.1 339.164
        12142.9 339.164   12178.6 339.370   12214.3 339.575   12250.0 339.575   12285.7 339.267
        12321.4 339.370   12357.1 339.677   12392.9 340.191   12428.6 339.985   12464.3 339.370
        12500.0 338.856   12535.7 338.959   12571.4 338.754   12607.1 338.754   12642.9 339.370
        12678.6 339.677   12714.3 340.293   12750.0 340.293   12785.7 339.677   12821.4 339.472
        12857.1 339.472   12892.9 339.472   12928.6 339.267   12964.3 338.754   13000.0 339.267
        13035.7 339.267   13071.4 339.370   13107.1 339.677   13142.9 339.575   13178.6 339.370
        13214.3 339.062   13250.0 339.164   13285.7 339.677   13321.4 339.677   13392.9 339.370
        13464.3 339.780   13500.0 339.883   13535.7 338.959   13571.4 338.856   13607.1 339.370
        13642.9 339.677   13678.6 339.780   13714.3 339.575   13750.0 339.677   13821.4 339.370
        13857.1 339.164   13892.9 339.677   13928.6 339.883   13964.3 339.062   14000.0 338.959
        14035.7 339.370   14071.4 339.780   14107.1 339.883   14142.9 339.780   14178.6 339.062
        14214.3 338.959   14250.0 339.370   14285.7 339.780   14321.4 339.575   14357.1 339.062
        14392.9 339.370   14428.6 339.370   14464.3 339.164   14500.0 338.959   14535.7 338.959
        14571.4 339.164   14607.1 339.677   14678.6 339.062   14714.3 339.164   14750.0 339.164
        14785.7 339.677   14821.4 339.677   14857.1 339.370   14892.9 338.856   14928.6 338.754
        14964.3 338.651   15000.0 338.651   15035.7 338.446   15071.4 338.446   15107.1 338.446
        15142.9 338.651   15178.6 338.856   15250.0 339.575
    """,
    (2, 'center', 'measurements'): """
        3.5 290.519   35.4 293.026   106.2 295.043   146.0 297.161   187.2 298.977
        230.1 292.824   325.3 300.389   349.6 297.161   454.3 302.003   604.5 302.810
        745.4 303.314   885.0 303.516   1024.2 303.818   1171.9 304.020   1306.0 304.020
        1451.3 304.424   1592.9 304.625   1736.0 304.827   1876.1 305.231   2021.8 305.634
        2164.7 306.643   2294.2 307.651   2445.4 307.853   2582.3 308.256   2725.2 308.660
        2869.0 309.265   3007.5 309.669   3148.9 310.677   3288.9 311.888   3430.5 312.896
        3575.2 314.107   3646.0 312.695   3705.6 315.115   3787.6 313.703   3929.2 314.712
        3972.2 316.729   4070.8 315.519   4106.2 317.536   4206.5 316.427   4244.8 318.545
        4354.0 317.133   4394.2 319.150   4502.7 318.141   4534.9 320.159   4615.0 318.746
        4673.2 320.764   4816.5 321.369   4955.3 322.176   5098.7 322.781   5238.9 323.588
        5379.2 323.991   5523.4 324.597   5663.3 325.202   5803.4 326.009   5950.3 326.412
        6089.9 327.017   6232.0 327.421   6366.5 327.824   6516.1 328.329   6653.5 328.631
        6796.5 329.236   6934.7 329.640   7081.1 330.043   7219.8 330.447   7361.3 330.648
        7504.4 331.052   7644.5 331.455   7790.6 331.657   7925.9 332.061   8074.1 332.363
        8210.2 332.666   8354.0 332.867   8497.7 333.069   8638.7 333.271   8780.4 333.674
        8916.6 333.876   9065.3 334.179   9201.9 334.280   9346.6 334.481   9486.7 334.784
        9628.3 334.885   9771.5 335.086   9911.5 335.490   10053.1 335.893   10193.2 336.095
        10336.3 336.297   10476.4 336.700   10619.5 336.902   10761.1 337.104   10904.3 337.305
        11042.2 337.507   11187.9 337.709   11325.6 337.911   11468.4 337.911   11607.1 338.415
        11752.2 338.516   11893.8 338.818   11964.6 337.709   12010.6 338.919   12123.9 337.709
        12247.8 337.911   12393.5 337.911   12525.9 338.314   12672.6 338.314   12814.2 338.314
        12955.8 338.314   13104.6 338.516   13238.9 338.516   13380.5 338.516   13513.3 338.415
        13663.7 338.516   13805.3 338.516   13946.9 338.415   14088.5 338.516   14230.1 338.516
        14371.7 338.516   14513.3 338.516   14654.9 338.516   14796.5 338.516   14920.4 338.314
        15056.0 338.751   15079.6 338.112   15226.1 338.617   15309.7 338.617
    """,
    (2, 'center', 'published_model'): """
        17.7 291.210   53.1 291.614   88.5 292.118   123.9 292.723   159.3 293.631
        194.7 295.447   230.1 296.052   265.5 296.960   300.9 297.464   336.3 298.775
        371.7 299.380   407.1 299.683   442.5 300.187   477.9 300.490   513.3 300.793
        548.7 301.095   584.1 301.599   619.5 301.599   654.9 301.700   690.3 301.801
        725.7 301.902   761.1 302.003   796.5 302.104   831.9 302.104   867.3 302.104
        902.7 302.104   938.1 302.205   973.5 302.205   1008.8 302.406   1044.2 302.406
        1079.6 302.406   1115.0 302.406   1150.4 302.406   1185.8 302.406   1221.2 302.406
        1256.6 302.406   1292.0 302.406   1327.4 302.406   1362.8 302.406   1398.2 302.406
        1433.6 302.406   1469.0 302.406   1504.4 302.406   1539.8 302.406   1575.2 302.406
        1610.6 302.406   1646.0 302.406   1681.4 302.406   1716.8 302.406   1752.2 302.406
        1787.6 302.406   1823.0 302.406   1858.4 302.406   1893.8 302.406   1929.2 302.507
        1964.6 302.507   2000.0 302.406   2035.4 302.406   2070.8 302.406   2106.2 302.507
        2141.6 302.709   2177.0 303.213   2212.4 303.314   2247.8 303.516   2283.2 303.617
        2318.6 303.617   2354.0 303.415   2389.4 303.112   2424.8 302.911   2460.2 302.810
        2495.6 302.810   2531.0 302.810   2566.4 302.810   2601.8 302.911   2637.2 303.112
        2672.6 303.617   2708.0 303.919   2743.4 304.121   2778.8 304.524   2814.2 305.029
        2849.6 305.533   2885.0 305.937   2920.4 306.441   2955.8 306.844   2991.2 307.248
        3026.5 307.651   3061.9 308.156   3097.3 308.458   3132.7 308.761   3168.1 309.063
        3203.5 309.366   3238.9 309.669   3274.3 310.173   3309.7 310.476   3345.1 310.879
        3380.5 311.383   3415.9 311.585   3451.3 311.888   3486.7 312.392   3522.1 312.493
        3557.5 312.896   3592.9 313.098   3628.3 313.501   3663.7 313.703   3699.1 313.905
        3734.5 314.207   3769.9 314.510   3805.3 314.712   3840.7 315.014   3876.1 315.418
        3911.5 315.620   3946.9 315.720   3982.3 315.922   4017.7 316.124   4053.1 316.326
        4088.5 316.527   4123.9 316.729   4159.3 316.931   4194.7 317.133   4230.1 317.334
        4265.5 317.738   4300.9 317.839   4336.3 317.939   4371.7 318.141   4407.1 318.343
        4442.5 318.545   4477.9 318.746   4513.3 318.948   4548.7 319.150   4584.1 319.352
        4619.5 319.452   4654.9 319.452   4690.3 319.452   4725.7 319.553   4761.1 319.755
        4796.5 319.957   4831.9 320.058   4867.3 320.259   4902.7 320.360   4938.1 320.461
        4973.5 320.663   5008.8 320.865   5044.2 320.965   5079.6 321.066   5115.0 321.268
        5150.4 321.369   5185.8 321.571   5221.2 321.772   5256.6 321.873   5292.0 322.075
        5327.4 322.176   5362.8 322.277   5398.2 322.378   5433.6 322.579   5469.0 322.579
        5504.4 322.781   5539.8 322.781   5575.2 322.882   5610.6 322.983   5646.0 323.084
        5681.4 323.184   5716.8 323.285   5752.2 323.386   5787.6 323.487   5823.0 323.588
        5858.4 323.689   5893.8 323.790   5929.2 323.890   5964.6 323.991   6000.0 323.991
        6035.4 324.193   6070.8 324.193   6106.2 324.294   6141.6 324.395   6177.0 324.496
        6212.4 324.597   6247.8 324.697   6283.2 324.798   6318.6 324.899   6354.0 325.000
        6389.4 325.101   6424.8 325.202   6460.2 325.303   6495.6 325.403   6531.0 325.504
        6566.4 325.605   6601.8 325.706   6637.2 325.807   6672.6 325.908   6708.0 326.009
        6743.4 326.110   6778.8 326.210   6814.2 326.311   6849.6 326.412   6885.0 326.513
        6920.4 326.614   6955.8 326.715   6991.2 326.816   7026.5 326.816   7061.9 326.916
        7097.3 327.017   7132.7 327.017   7168.1 327.118   7203.5 327.219   7238.9 327.219
        7274.3 327.320   7309.7 327.421   7345.1 327.522   7380.5 327.622   7415.9 327.622
        7451.3 327.723   7486.7 327.824   7522.1 327.824   7557.5 327.925   7592.9 328.026
        7628.3 328.026   7663.7 328.127   7699.1 328.127   7734.5 328.127   7769.9 328.127
        7805.3 328.228   7840.7 328.228   7876.1 328.329   7911.5 328.329   7946.9 328.329
        7982.3 328.329   8017.7 328.429   8053.1 328.429   8088.5 328.530   8123.9 328.530
        8159.3 328.530   8194.7 328.530   8230.1 328.631   8265.5 328.631   8300.9 328.732
        8336.3 328.732   8371.7 328.732   8407.1 328.833   8442.5 328.934   8477.9 328.934
        8513.3 329.035   8548.7 329.035   8584.1 329.135   8619.5 329.135   8654.9 329.236
        8690.3 329.337   8725.7 329.337   8761.1 329.438   8796.5 329.539   8831.9 329.539
        8867.3 329.640   8902.7 329.640   8938.1 329.741   8973.5 329.741   9008.8 329.841
        9044.2 329.841   9079.6 329.942   9115.0 329.942   9150.4 330.043   9185.8 330.043
        9221.2 330.144   9256.6 330.144   9292.0 330.144   9327.4 330.245   9362.8 330.346
        9398.2 330.346   9433.6 330.346   9469.0 330.447   9504.4 330.447   9539.8 330.548
        9575.2 330.548   9610.6 330.648   9646.0 330.648   9681.4 330.749   9716.8 330.749
        9752.2 330.850   9787.6 330.850   9823.0 330.951   9858.4 330.951   9893.8 331.052
        9929.2 331.052   9964.6 331.153   10000.0 331.153   10035.4 331.153   10070.8 331.254
        10106.2 331.254   10141.6 331.354   10177.0 331.354   10212.4 331.354   10247.8 331.354
        10283.2 331.354   10318.6 331.455   10354.0 331.455   10389.4 331.556   10424.8 331.556
        10460.2 331.556   10495.6 331.556   10531.0 331.455   10566.4 331.455   10601.8 331.354
        10637.2 331.354   10672.6 331.354   10708.0 331.354   10743.4 331.254   10778.8 331.254
        10814.2 331.354   10849.6 331.556   10885.0 331.960   10920.4 332.262   10955.8 332.666
        10991.2 333.069   11026.5 333.473   11061.9 334.280   11097.3 334.582   11132.7 334.885
        11168.1 335.187   11203.5 335.389   11238.9 335.893   11274.3 335.994   11309.7 336.196
        11345.1 336.297   11380.5 336.499   11415.9 336.599   11451.3 336.700   11486.7 336.801
        11522.1 336.902   11557.5 337.104   11592.9 337.305   11628.3 337.507   11663.7 337.608
        11699.1 337.608   11734.5 337.608   11769.9 337.709   11805.3 337.810   11840.7 338.012
        11876.1 338.213   11911.5 338.213   11946.9 338.314   11982.3 338.213   12017.7 338.213
        12053.1 338.213   12088.5 338.415   12123.9 338.415   12159.3 338.617   12194.7 338.617
        12230.1 338.617   12265.5 338.516   12300.9 338.617   12336.3 338.617   12371.7 338.718
        12407.1 338.718   12477.9 339.222   12513.3 339.020   12548.7 339.020   12584.1 339.222
        12654.9 338.919   12690.3 339.020   12725.7 339.020   12761.1 338.919   12796.5 338.919
        12831.9 338.919   12867.3 338.919   12902.7 338.919   12973.5 338.718   13008.8 338.919
        13044.2 339.323   13079.6 339.625   13115.0 339.121   13150.4 339.222   13185.8 339.726
        13221.2 339.625   13256.6 339.625   13327.4 339.222   13362.8 339.424   13398.2 339.121
        13433.6 339.222   13469.0 339.323   13504.4 339.222   13539.8 339.726   13575.2 339.524
        13610.6 339.625   13646.0 339.121   13681.4 339.121   13716.8 339.222   13752.2 339.222
        13787.6 339.121   13823.0 339.625   13858.4 339.625   13964.6 339.625   14000.0 339.726
        14035.4 339.222   14070.8 339.323   14106.2 339.323   14141.6 339.222   14177.0 339.726
        14212.4 339.726   14247.8 339.222   14283.2 339.323   14318.6 339.121   14354.0 339.726
        14389.4 339.625   14424.8 339.625   14460.2 339.625   14495.6 339.524   14531.0 339.524
        14566.4 339.625   14601.8 339.121   14637.2 339.121   14672.6 339.726   14708.0 339.625
        14743.4 339.625   14814.2 339.222   14849.6 339.424   14885.0 339.625   14920.4 339.524
        14955.8 339.424   14991.2 339.424   15026.5 339.424   15061.9 339.424   15097.3 339.424
        15132.7 339.424
    """,
    (2, 'center', 'gas'): """
        88.5 331.153   123.9 336.095   159.3 343.156   194.7 344.971   230.1 342.651
        265.5 341.643   300.9 337.709   336.3 337.911   371.7 339.424   407.1 340.634
        442.5 341.542   477.9 340.836   513.3 340.432   548.7 340.029   584.1 339.928
        619.5 339.827   654.9 339.827   690.3 340.029   725.7 339.928   761.1 339.827
        796.5 339.625   831.9 339.524   867.3 339.726   902.7 340.029   938.1 340.331
        973.5 340.331   1008.8 340.331   1044.2 340.231   1079.6 340.231   1115.0 340.231
        1150.4 339.928   1185.8 339.424   1221.2 339.222   1256.6 339.524   1292.0 340.130
        1327.4 340.231   1362.8 340.130   1398.2 339.726   1433.6 339.424   1469.0 339.726
        1504.4 339.726   1539.8 339.625   1575.2 339.424   1610.6 339.524   1646.0 339.827
        1681.4 340.231   1716.8 340.634   1752.2 340.432   1787.6 340.029   1823.0 339.827
        1858.4 339.928   1893.8 339.827   1929.2 339.524   1964.6 339.625   2000.0 339.625
        2035.4 339.323   2070.8 339.020   2106.2 341.037   2141.6 347.392   2177.0 352.032
        2212.4 349.006   2247.8 345.980   2283.2 337.709   2318.6 334.885   2354.0 332.262
        2389.4 333.674   2424.8 338.818   2460.2 342.954   2495.6 342.550   2531.0 338.213
        2566.4 336.499   2601.8 337.003   2637.2 338.617   2672.6 339.928   2708.0 340.634
        2743.4 340.331   2778.8 339.121   2814.2 338.818   2849.6 339.020   2885.0 339.424
        2920.4 339.827   2955.8 339.928   2991.2 339.625   3026.5 339.222   3061.9 339.121
        3097.3 339.222   3132.7 339.121   3168.1 338.818   3203.5 339.222   3238.9 339.524
        3274.3 339.424   3309.7 339.222   3345.1 339.222   3380.5 339.222   3415.9 339.020
        3451.3 339.020   3486.7 339.020   3522.1 339.424   3557.5 339.323   3592.9 338.718
        3628.3 338.516   3663.7 339.020   3699.1 339.424   3734.5 339.323   3769.9 339.222
        3805.3 339.121   3840.7 338.919   3876.1 339.121   3911.5 339.424   3946.9 339.424
        3982.3 339.121   4017.7 339.222   4053.1 339.625   4088.5 340.130   4123.9 340.130
        4159.3 339.524   4194.7 339.020   4230.1 338.818   4265.5 339.020   4300.9 339.121
        4336.3 338.818   4371.7 338.919   4407.1 339.121   4442.5 339.222   4477.9 339.020
        4513.3 338.919   4548.7 339.020   4584.1 339.121   4619.5 338.919   4654.9 338.818
        4690.3 338.818   4725.7 339.020   4761.1 339.323   4796.5 339.524   4831.9 339.524
        4867.3 339.424   4902.7 339.424   4938.1 339.524   4973.5 339.625   5008.8 339.524
        5044.2 339.323   5079.6 339.121   5115.0 339.121   5150.4 339.323   5185.8 339.625
        5221.2 339.928   5256.6 340.029   5292.0 340.029   5327.4 339.625   5362.8 339.121
        5398.2 339.121   5433.6 339.625   5469.0 340.029   5504.4 339.726   5539.8 339.323
        5575.2 339.625   5610.6 339.625   5646.0 339.424   5681.4 339.424   5716.8 339.424
        5752.2 339.524   5787.6 339.524   5823.0 339.323   5858.4 339.222   5893.8 339.121
        5929.2 339.121   5964.6 339.323   6000.0 339.524   6035.4 339.524   6070.8 339.827
        6106.2 339.928   6141.6 339.524   6177.0 339.524   6212.4 339.928   6247.8 339.827
        6283.2 339.524   6318.6 339.222   6354.0 339.323   6389.4 339.726   6424.8 340.029
        6460.2 340.029   6495.6 339.524   6531.0 339.222   6566.4 339.222   6601.8 339.726
        6637.2 340.029   6672.6 339.726   6708.0 339.323   6743.4 339.424   6778.8 339.928
        6814.2 340.432   6849.6 340.331   6885.0 339.827   6920.4 339.524   6955.8 339.222
        6991.2 339.020   7026.5 339.222   7061.9 339.524   7097.3 340.130   7132.7 339.726
        7168.1 339.625   7203.5 340.130   7238.9 340.331   7274.3 340.130   7309.7 340.130
        7345.1 340.029   7380.5 339.928   7415.9 339.625   7451.3 339.928   7486.7 340.231
        7522.1 340.432   7557.5 340.231   7592.9 339.424   7628.3 339.323   7663.7 339.524
        7699.1 339.424   7734.5 339.424   7769.9 339.323   7805.3 339.323   7840.7 339.323
        7876.1 339.524   7911.5 339.424   7946.9 339.424   7982.3 339.524   8017.7 339.625
        8053.1 339.424   8088.5 339.121   8123.9 339.020   8159.3 339.020   8194.7 339.222
        8230.1 338.919   8265.5 338.617   8300.9 338.718   8336.3 339.121   8371.7 339.424
        8407.1 339.424   8442.5 339.625   8477.9 339.625   8513.3 339.524   8548.7 339.827
        8584.1 339.928   8619.5 339.827   8654.9 339.424   8690.3 339.625   8725.7 339.726
        8761.1 339.827   8796.5 339.827   8831.9 339.726   8867.3 339.524   8902.7 339.524
        8938.1 339.323   8973.5 339.020   9008.8 339.020   9044.2 339.323   9079.6 339.726
        9115.0 339.726   9150.4 339.424   9185.8 339.424   9221.2 339.222   9256.6 339.121
        9292.0 339.121   9327.4 339.424   9362.8 339.625   9398.2 339.726   9433.6 339.827
        9469.0 339.625   9504.4 339.424   9539.8 339.222   9575.2 339.020   9610.6 339.222
        9646.0 340.029   9681.4 340.130   9716.8 339.827   9752.2 340.029   9787.6 340.231
        9823.0 340.331   9858.4 339.726   9893.8 339.323   9929.2 339.424   9964.6 339.726
        10000.0 339.827   10035.4 339.625   10070.8 339.424   10106.2 339.524   10141.6 339.323
        10177.0 339.222   10212.4 339.222   10247.8 339.020   10283.2 339.020   10318.6 339.323
        10354.0 339.424   10389.4 339.323   10424.8 339.424   10460.2 339.726   10495.6 339.827
        10531.0 339.827   10566.4 339.827   10601.8 339.827   10637.2 339.726   10672.6 339.323
        10708.0 338.818   10743.4 338.919   10778.8 339.323   10814.2 339.726   10849.6 340.029
        10885.0 339.726   10920.4 339.625   10955.8 339.928   10991.2 340.331   11026.5 340.634
        11061.9 340.432   11097.3 339.827   11132.7 339.424   11168.1 339.625   11203.5 340.029
        11238.9 340.029   11274.3 340.029   11309.7 339.827   11345.1 339.625   11380.5 339.524
        11415.9 339.928   11451.3 340.331   11486.7 340.432   11522.1 340.432   11557.5 340.432
        11592.9 339.928   11628.3 339.524   11663.7 339.222   11699.1 338.919   11734.5 339.222
        11769.9 339.323   11805.3 339.625   11840.7 339.625   11876.1 339.524   11911.5 339.424
        11946.9 339.424   11982.3 339.424   12017.7 339.424   12053.1 339.424   12088.5 339.323
        12123.9 339.222   12159.3 339.323   12194.7 339.524   12230.1 339.323   12265.5 339.222
        12300.9 339.323   12336.3 339.424   12371.7 340.130   12407.1 340.029   12442.5 339.222
        12477.9 338.919   12513.3 338.919   12548.7 338.919   12584.1 338.919   12619.5 339.222
        12654.9 340.029   12690.3 340.331   12725.7 340.130   12761.1 339.726   12796.5 339.524
        12831.9 339.524   12867.3 339.524   12902.7 339.424   12938.1 339.222   12973.5 339.524
        13008.8 339.625   13079.6 339.222   13115.0 339.524   13150.4 339.524   13185.8 339.323
        13221.2 339.121   13256.6 339.121   13292.0 339.524   13327.4 339.625   13362.8 339.524
        13398.2 339.524   13433.6 339.726   13469.0 340.029   13504.4 339.928   13539.8 339.121
        13575.2 339.020   13610.6 339.121   13646.0 339.524   13681.4 339.625   13716.8 339.625
        13752.2 339.625   13787.6 339.524   13823.0 339.323   13858.4 339.121   13893.8 339.222
        13929.2 339.424   13964.6 339.020   14000.0 339.323   14035.4 339.524   14070.8 339.827
        14106.2 340.029   14141.6 339.928   14177.0 339.222   14212.4 339.323   14247.8 339.726
        14283.2 339.827   14318.6 339.726   14354.0 339.121   14389.4 339.121   14424.8 339.323
        14566.4 339.121   14601.8 339.524   14637.2 339.524   14672.6 339.222   14708.0 339.121
        14743.4 339.121   14814.2 339.625   14849.6 339.524   14885.0 339.323   14920.4 338.818
        14955.8 338.718   14991.2 338.314   15026.5 338.314   15061.9 338.314   15097.3 338.314
        15132.7 338.516   15203.5 339.524
    """,
    (2, 'middle', 'measurements'): """
        6.1 290.233   129.3 292.581   168.3 294.463   173.9 297.867   329.6 298.372
        458.7 300.793   602.9 301.801   736.4 302.810   882.7 303.314   1035.1 303.415
        1169.4 303.617   1312.8 303.617   1452.9 303.818   1598.4 304.020   1736.4 304.323
        1878.8 304.625   2024.4 305.029   2162.4 306.441   2298.2 307.046   2445.2 307.248
        2585.5 307.651   2729.1 308.256   2869.0 308.862   3014.0 309.467   3158.7 310.476
        3284.4 311.686   3435.5 312.089   3582.5 312.291   3714.4 313.098   3869.5 313.905
        4005.0 315.115   4138.4 315.922   4209.5 318.084   4294.5 316.729   4431.6 317.738
        4570.9 318.948   4711.1 320.562   4854.9 321.369   4997.2 321.974   5143.9 322.781
        5278.6 323.386   5423.7 323.790   5560.8 324.395   5708.1 325.000   5845.2 325.403
        5988.9 326.009   6132.6 326.614   6272.4 327.017   6412.7 327.421   6557.8 327.824
        6697.7 328.429   6840.9 328.833   6979.7 329.236   7121.4 329.640   7266.3 329.841
        7404.9 330.245   7548.2 330.648   7689.4 330.850   7831.7 331.153   7972.9 331.455
        8113.3 331.859   8253.8 332.061   8402.7 332.262   8540.4 332.666   8681.7 332.867
        8822.4 333.069   8967.9 333.271   9104.1 333.573   9252.9 333.876   9390.9 334.078
        9534.8 334.481   9672.6 334.683   9818.3 334.885   9957.9 335.086   10099.7 335.490
        10239.3 335.793   10384.7 336.095   10524.9 336.196   10665.1 336.297   10812.2 336.700
        10948.1 336.700   11094.0 337.104   11232.0 337.305   11370.5 337.709   11513.6 338.112
        11679.4 338.112   11793.1 337.709   11946.5 337.507   12077.6 337.709   12225.9 337.709
        12370.2 337.709   12509.4 337.911   12653.0 337.911   12791.1 337.911   12936.5 337.911
        13077.9 338.112   13218.2 338.112   13359.9 338.112   13493.7 338.112   13647.5 338.314
        13785.2 338.314   13925.4 338.213   14068.7 338.314   14211.1 338.314   14351.5 338.314
        14495.2 338.213   14634.1 338.112   14777.4 338.012   14913.3 337.911   15060.9 337.709
        15204.6 337.911   15291.3 337.911
    """,
    (2, 'middle', 'published_model'): """
        17.7 291.311   53.2 291.513   88.6 292.017   124.0 293.127   159.5 294.841
        194.9 295.648   230.3 296.153   265.8 296.960   301.2 299.078   336.7 299.280
        372.1 299.582   407.5 299.885   443.0 299.986   478.4 300.389   513.8 301.297
        549.3 301.297   584.7 301.398   691.0 302.003   726.5 302.104   761.9 302.104
        797.3 302.104   832.8 302.104   868.2 302.205   903.7 302.205   939.1 302.406
        974.5 302.406   1010.0 302.406   1045.4 302.406   1116.3 302.305   1151.7 302.507
        1187.2 302.406   1222.6 302.507   1258.0 302.406   1293.5 302.406   1364.3 302.406
        1399.8 302.507   1435.2 302.406   1470.7 302.406   1506.1 302.406   1541.5 302.406
        1577.0 302.406   1612.4 302.406   1647.8 302.507   1683.3 302.507   1718.7 302.507
        1754.2 302.507   1789.6 302.507   1860.5 302.406   1895.9 302.507   1931.3 302.406
        1966.8 302.406   2002.2 302.507   2037.7 302.406   2108.5 302.810   2144.0 303.012
        2179.4 303.213   2214.8 303.415   2250.3 303.617   2285.7 303.818   2321.2 303.919
        2356.6 303.314   2392.0 302.911   2427.5 302.810   2462.9 302.810   2498.3 302.810
        2533.8 302.810   2569.2 303.012   2604.7 303.112   2640.1 303.314   2675.5 303.818
        2711.0 303.919   2746.4 304.020   2781.8 304.424   2817.3 305.735   2852.7 305.634
        2888.2 305.735   2923.6 307.046   2959.0 307.349   2994.5 307.450   3029.9 307.651
        3065.3 308.156   3100.8 308.357   3136.2 309.265   3171.7 309.265   3207.1 309.366
        3242.5 310.375   3278.0 310.677   3313.4 310.778   3348.8 310.980   3384.3 311.484
        3419.7 311.585   3455.1 311.686   3490.6 312.997   3526.0 312.896   3561.5 312.896
        3632.3 313.905   3667.8 313.905   3703.2 314.207   3738.6 314.510   3774.1 314.712
        3809.5 314.914   3845.0 315.014   3880.4 315.317   3915.8 316.023   3951.3 316.023
        3986.7 316.124   4022.1 316.225   4057.6 316.326   4093.0 316.326   4128.5 317.032
        4163.9 317.133   4199.3 317.233   4234.8 317.435   4270.2 317.637   4305.6 317.939
        4341.1 318.040   4376.5 318.343   4412.0 318.545   4447.4 318.646   4482.8 318.746
        4518.3 318.847   4553.7 319.452   4589.1 319.452   4624.6 319.452   4660.0 319.452
        4695.5 319.452   4730.9 319.553   4766.3 319.755   4801.8 319.957   4837.2 320.159
        4872.6 320.360   4908.1 320.562   4943.5 320.562   4979.0 320.663   5049.8 321.167
        5085.3 321.268   5120.7 321.369   5156.1 321.470   5191.6 321.671   5227.0 321.772
        5262.5 321.873   5297.9 322.075   5333.3 322.176   5368.8 322.277   5404.2 322.277
        5439.6 322.277   5475.1 322.277   5510.5 322.277   5546.0 322.983   5581.4 323.084
        5616.8 323.084   5652.3 323.184   5687.7 323.285   5723.1 323.386   5758.6 323.588
        5794.0 323.689   5829.5 323.790   5864.9 323.689   5900.3 323.790   5935.8 324.395
        5971.2 324.395   6006.6 324.395   6042.1 324.395   6077.5 324.395   6148.4 324.496
        6183.8 324.496   6219.3 324.597   6254.7 324.697   6290.1 324.798   6325.6 324.798
        6361.0 324.798   6396.5 324.899   6431.9 325.000   6467.3 325.000   6502.8 325.101
        6538.2 325.202   6609.1 325.504   6644.5 325.605   6680.0 325.605   6715.4 325.706
        6750.8 325.706   6786.3 326.210   6821.7 326.311   6857.1 326.412   6892.6 326.412
        6928.0 326.412   6963.5 326.311   6998.9 326.311   7034.3 326.412   7069.8 326.412
        7105.2 326.513   7140.6 326.614   7211.5 326.916   7247.0 326.916   7282.4 327.017
        7317.8 327.118   7353.3 327.219   7388.7 327.320   7424.1 327.320   7459.6 327.421
        7495.0 327.522   7530.5 327.622   7565.9 327.622   7601.3 327.723   7636.8 327.723
        7672.2 327.622   7707.6 327.622   7743.1 327.723   7778.5 327.925   7814.0 327.925
        7849.4 327.925   7884.8 327.925   7920.3 328.026   7955.7 328.127   7991.1 328.127
        8026.6 328.228   8062.0 328.329   8097.5 328.329   8132.9 328.329   8168.3 328.329
        8203.8 328.329   8239.2 328.934   8274.6 328.934   8310.1 329.035   8345.5 329.035
        8381.0 329.135   8451.8 329.640   8487.3 329.539   8522.7 329.438   8558.1 329.640
        8593.6 329.741   8629.0 329.741   8664.5 329.741   8699.9 329.741   8735.3 329.741
        8770.8 329.841   8806.2 329.741   8841.6 329.741   8877.1 330.548   8912.5 330.447
        8948.0 330.447   8983.4 330.447   9018.8 330.548   9054.3 330.548   9089.7 330.749
        9125.1 330.850   9160.6 330.850   9196.0 330.850   9231.5 331.052   9266.9 331.052
        9302.3 331.254   9337.8 331.354   9373.2 331.455   9408.6 331.556   9444.1 331.455
        9515.0 331.960   9550.4 331.960   9585.8 331.960   9621.3 331.859   9656.7 331.960
        9692.1 331.960   9727.6 332.262   9763.0 332.161   9798.4 332.161   9833.9 332.262
        9869.3 332.262   9904.8 332.464   9940.2 332.464   9975.6 332.666   10011.1 332.666
        10046.5 332.767   10081.9 332.867   10117.4 332.968   10152.8 333.271   10188.3 333.271
        10223.7 332.968   10259.1 333.069   10294.6 332.968   10330.0 333.069   10365.4 333.674
        10400.9 333.674   10436.3 333.674   10471.8 333.674   10507.2 333.674   10542.6 333.674
        10578.1 333.775   10613.5 333.876   10648.9 333.977   10684.4 333.977   10719.8 333.977
        10755.3 333.977   10826.1 334.078   10861.6 334.078   10897.0 334.078   10932.4 334.078
        10967.9 334.078   11003.3 334.481   11038.8 334.481   11074.2 334.784   11109.6 334.986
        11145.1 335.288   11180.5 335.591   11215.9 335.793   11251.4 335.793   11286.8 335.893
        11322.3 336.499   11357.7 336.499   11393.1 336.499   11428.6 336.700   11464.0 336.902
        11499.4 337.104   11534.9 337.205   11570.3 337.305   11605.8 337.305   11641.2 337.507
        11676.6 337.608   11712.1 337.608   11747.5 337.608   11818.4 338.314   11853.8 338.314
        11889.3 338.314   11924.7 338.314   11960.1 338.314   11995.6 338.213   12066.4 338.617
        12101.9 338.617   12137.3 338.516   12172.8 338.617   12208.2 338.617   12243.6 338.617
        12279.1 338.617   12314.5 338.617   12349.9 338.617   12385.4 338.617   12420.8 338.516
        12527.1 339.020   12562.6 339.020   12598.0 339.323   12668.9 339.020   12775.2 339.020
        12810.6 338.919   12846.1 338.919   12881.5 338.919   12952.4 339.524   12987.8 338.919
        13023.3 339.121   13058.7 339.625   13094.1 339.726   13129.6 339.121   13200.4 339.524
        13235.9 339.625   13271.3 339.726   13306.8 339.121   13342.2 339.222   13377.6 339.121
        13448.5 339.323   13483.9 339.323   13554.8 339.625   13590.3 339.524   13625.7 339.726
        13661.1 339.121   13696.6 339.121   13732.0 339.222   13767.4 339.222   13802.9 339.424
        13838.3 339.625   13873.8 339.524   13980.1 339.625   14015.5 339.121   14050.9 339.222
        14086.4 339.323   14121.8 339.323   14263.6 339.222   14299.0 339.222   14369.9 339.625
        14405.3 339.625   14440.8 339.625   14476.2 339.625   14511.6 339.524   14547.1 339.524
        14582.5 339.726   14688.8 339.524   14724.3 339.625   14759.7 339.625   14795.1 339.121
        14830.6 339.222   14866.0 339.121   14972.3 339.424   15007.8 339.424   15043.2 339.424
        15078.6 339.424   15114.1 339.424   15149.5 339.424
    """,
    (2, 'middle', 'gas'): """
        88.6 332.767   124.0 340.029   159.5 343.761   194.9 345.879   230.3 342.349
        265.8 338.213   301.2 337.608   336.7 338.415   372.1 339.625   407.5 341.037
        443.0 341.441   478.4 340.634   513.8 340.331   549.3 340.029   584.7 339.827
        620.2 339.827   655.6 340.029   691.0 340.029   726.5 339.928   761.9 339.827
        797.3 339.524   832.8 339.524   868.2 339.827   903.7 340.130   939.1 340.331
        974.5 340.331   1010.0 340.231   1045.4 340.231   1080.8 340.331   1116.3 340.130
        1151.7 339.726   1187.2 339.323   1222.6 339.222   1258.0 339.625   1293.5 340.231
        1328.9 340.231   1364.3 339.928   1399.8 339.625   1435.2 339.424   1470.7 339.726
        1506.1 339.726   1541.5 339.524   1577.0 339.424   1612.4 339.625   1647.8 340.130
        1683.3 340.533   1718.7 340.634   1754.2 340.331   1789.6 340.029   1825.0 339.827
        1860.5 339.928   1895.9 339.625   1931.3 339.524   1966.8 339.625   2002.2 339.625
        2037.7 339.323   2073.1 338.818   2108.5 344.164   2144.0 348.804   2179.4 353.847
        2214.8 348.098   2250.3 343.963   2285.7 337.003   2321.2 333.069   2356.6 332.161
        2392.0 335.793   2427.5 339.726   2462.9 343.458   2498.3 342.349   2533.8 337.507
        2569.2 336.499   2604.7 337.810   2640.1 339.020   2675.5 340.634   2711.0 340.533
        2746.4 340.231   2781.8 339.020   2817.3 338.818   2852.7 339.222   2888.2 339.524
        2923.6 339.928   2959.0 339.827   2994.5 339.524   3029.9 339.121   3065.3 339.222
        3100.8 339.323   3136.2 339.020   3171.7 338.919   3207.1 339.323   3242.5 339.524
        3278.0 339.222   3313.4 339.121   3348.8 339.323   3384.3 339.222   3419.7 339.020
        3455.1 339.020   3490.6 338.919   3526.0 339.323   3561.5 339.323   3596.9 338.415
        3632.3 338.718   3667.8 339.222   3703.2 339.424   3738.6 339.222   3774.1 339.121
        3809.5 339.121   3845.0 338.818   3880.4 339.222   3915.8 339.524   3951.3 339.323
        3986.7 339.121   4022.1 339.323   4057.6 339.726   4093.0 340.130   4128.5 339.928
        4163.9 339.424   4199.3 338.919   4234.8 338.919   4270.2 339.121   4305.6 339.020
        4341.1 338.718   4376.5 339.020   4412.0 339.222   4447.4 339.121   4482.8 338.919
        4518.3 338.919   4553.7 339.020   4589.1 339.020   4624.6 338.818   4660.0 338.718
        4695.5 338.818   4730.9 339.020   4766.3 339.424   4801.8 339.524   4837.2 339.424
        4872.6 339.424   4908.1 339.424   4943.5 339.524   4979.0 339.625   5014.4 339.424
        5049.8 339.222   5085.3 339.020   5120.7 339.222   5156.1 339.524   5191.6 339.827
        5227.0 340.029   5262.5 340.130   5297.9 339.928   5333.3 339.424   5368.8 339.020
        5404.2 339.323   5439.6 339.726   5475.1 340.029   5510.5 339.424   5546.0 339.222
        5581.4 339.625   5616.8 339.524   5652.3 339.424   5687.7 339.424   5723.1 339.524
        5758.6 339.625   5794.0 339.524   5829.5 339.222   5864.9 339.222   5900.3 339.121
        5935.8 339.222   5971.2 339.424   6006.6 339.524   6042.1 339.625   6077.5 339.928
        6113.0 339.827   6148.4 339.524   6183.8 339.726   6219.3 339.928   6254.7 339.625
        6290.1 339.323   6325.6 339.121   6361.0 339.424   6396.5 339.827   6431.9 340.029
        6467.3 339.827   6502.8 339.524   6538.2 339.121   6573.6 339.524   6609.1 340.029
        6644.5 339.928   6680.0 339.524   6715.4 339.222   6750.8 339.625   6786.3 340.130
        6821.7 340.432   6857.1 340.331   6892.6 339.726   6928.0 339.424   6963.5 339.121
        6998.9 339.020   7034.3 339.323   7069.8 339.827   7105.2 340.029   7140.6 339.625
        7176.1 339.827   7211.5 340.231   7247.0 340.231   7282.4 339.928   7317.8 340.029
        7353.3 340.029   7388.7 339.827   7424.1 339.625   7459.6 340.029   7495.0 340.231
        7530.5 340.331   7565.9 339.524   7601.3 339.424   7636.8 339.424   7672.2 339.524
        7707.6 339.424   7743.1 339.424   7778.5 339.323   7814.0 339.323   7849.4 339.323
        7884.8 339.424   7920.3 339.424   7955.7 339.424   7991.1 339.524   8026.6 339.524
        8062.0 339.222   8097.5 339.020   8132.9 339.020   8168.3 339.121   8203.8 339.121
        8239.2 338.919   8274.6 338.617   8310.1 338.919   8345.5 339.323   8381.0 339.424
        8416.4 339.424   8451.8 339.625   8487.3 339.625   8522.7 339.625   8558.1 339.827
        8593.6 339.928   8629.0 339.424   8664.5 339.524   8699.9 339.625   8735.3 339.827
        8770.8 339.827   8806.2 339.726   8841.6 339.726   8877.1 339.625   8912.5 339.524
        8948.0 339.222   8983.4 339.020   9018.8 339.121   9054.3 339.625   9089.7 339.827
        9125.1 339.625   9160.6 339.424   9196.0 339.424   9231.5 339.222   9266.9 339.020
        9302.3 339.222   9337.8 339.524   9373.2 339.726   9408.6 339.726   9444.1 339.625
        9479.5 339.625   9515.0 339.424   9550.4 339.222   9585.8 339.020   9621.3 339.928
        9656.7 340.029   9692.1 340.029   9727.6 339.827   9763.0 340.029   9798.4 340.231
        9833.9 340.130   9869.3 339.524   9904.8 339.222   9940.2 339.524   9975.6 339.726
        10011.1 339.625   10046.5 339.524   10081.9 339.424   10117.4 339.424   10152.8 339.323
        10188.3 339.323   10223.7 339.222   10259.1 339.020   10294.6 339.222   10330.0 339.424
        10365.4 339.424   10400.9 339.323   10436.3 339.524   10471.8 339.726   10507.2 339.827
        10542.6 339.827   10578.1 339.827   10613.5 339.928   10648.9 339.625   10684.4 339.222
        10719.8 338.818   10755.3 339.121   10790.7 339.524   10826.1 339.928   10861.6 339.726
        10897.0 339.726   10932.4 339.726   10967.9 340.130   11003.3 340.432   11038.8 340.634
        11074.2 340.231   11109.6 339.726   11145.1 339.424   11180.5 339.928   11215.9 340.029
        11251.4 340.029   11286.8 339.928   11322.3 339.726   11357.7 339.524   11393.1 339.625
        11428.6 340.029   11464.0 340.432   11499.4 340.432   11534.9 340.432   11570.3 340.231
        11605.8 339.827   11641.2 339.323   11676.6 338.919   11712.1 338.919   11747.5 339.222
        11782.9 339.524   11818.4 339.625   11853.8 339.625   11889.3 339.424   11924.7 339.424
        11960.1 339.424   11995.6 339.424   12031.0 339.424   12066.4 339.424   12101.9 339.222
        12137.3 339.222   12172.8 339.424   12208.2 339.524   12243.6 339.323   12279.1 339.222
        12314.5 339.323   12349.9 339.424   12385.4 340.029   12420.8 339.827   12456.3 338.919
        12491.7 339.020   12562.6 338.919   12598.0 338.919   12633.4 339.424   12668.9 340.231
        12704.3 340.331   12739.8 339.827   12775.2 339.524   12846.1 339.524   12881.5 339.524
        12916.9 339.424   12952.4 339.020   12987.8 339.524   13023.3 339.524   13058.7 339.222
        13094.1 339.323   13129.6 339.625   13165.0 339.524   13200.4 339.222   13235.9 339.121
        13271.3 339.323   13306.8 339.625   13342.2 339.625   13377.6 339.524   13413.1 339.625
        13448.5 339.827   13483.9 340.029   13519.4 340.029   13554.8 339.020   13590.3 339.020
        13625.7 339.323   13661.1 339.524   13696.6 339.625   13732.0 339.726   13767.4 339.625
        13802.9 339.524   13873.8 339.121   13909.2 339.524   13944.6 339.524   13980.1 339.222
        14050.9 339.726   14086.4 339.928   14121.8 340.029   14157.3 339.524   14192.7 339.222
        14228.1 339.726   14263.6 339.827   14299.0 339.726   14334.4 339.524   14369.9 339.121
        14405.3 339.121   14440.8 339.323   14476.2 339.121   14617.9 339.625   14653.4 339.424
        14688.8 339.222   14724.3 339.121   14759.7 339.121   14795.1 339.524   14830.6 339.625
        14866.0 339.524   14901.4 339.020   14936.9 338.919   14972.3 338.718   15007.8 338.314
        15043.2 338.314   15078.6 338.314   15114.1 338.314   15149.5 338.818   15184.9 339.323
    """,
    (4, 'mass', 'measurements'): """
        0.0 54.372   58.7 54.358   202.6 54.344   329.8 54.261   457.2 54.163
        582.0 54.079   715.6 53.996   844.6 53.898   973.4 53.787   1097.6 53.689
        1229.8 53.591   1354.7 53.466   1488.9 53.368   1618.2 53.285   1748.3 53.187
        1870.2 53.061   2000.4 52.978   2132.5 52.894   2265.4 52.796   2390.7 52.699
        2519.6 52.615   2653.4 52.531   2777.7 52.441   2910.9 52.364   3039.3 52.294
        3168.6 52.225   3292.5 52.141   3420.8 52.078   3531.2 52.141   3555.1 52.015
        3653.6 52.085   3693.3 51.960   3782.9 52.029   3812.5 51.890   3923.4 51.960
        3950.0 51.834   4014.6 51.918   4068.5 51.792   4177.8 51.862   4203.2 51.722
        4300.2 51.806   4334.9 51.681   4419.3 51.750   4460.1 51.639   4569.2 51.695
        4602.0 51.590   4682.8 51.667   4720.6 51.541   4820.8 51.625   4938.2 51.569
        5080.8 51.541   5205.5 51.499   5334.9 51.457   5415.7 51.339   5456.1 51.423
        5593.5 51.388   5723.9 51.360   5849.0 51.318   5981.5 51.290   6110.9 51.269
        6240.2 51.248   6365.8 51.206   6509.6 51.192   6633.6 51.165   6754.3 51.151
        6757.5 51.046   6886.8 51.109   6951.5 51.025   7010.8 51.109   7107.8 50.997
        7141.1 51.081   7242.5 50.976   7268.4 51.053   7371.8 50.962   7410.6 51.039
        7490.4 50.941   7531.7 51.025   7614.3 50.927   7656.4 51.011   7792.1 50.900
        7796.6 50.997   7921.5 50.976   7932.3 50.900   8042.7 50.969   8050.8 50.879
        8170.4 50.858   8196.3 50.955   8304.1 50.941   8325.6 50.858   8401.1 50.927
        8422.6 50.830   8542.7 50.914   8580.7 50.816   8665.1 50.900   8697.5 50.809
        8794.5 50.879   8826.8 50.809   8923.8 50.879   8956.1 50.788   9053.1 50.865
        9085.5 50.781   9182.4 50.858   9214.8 50.760   9311.8 50.844   9344.1 50.753
        9441.1 50.837   9473.4 50.753   9570.4 50.837   9595.8 50.746   9699.8 50.816
        9732.1 50.732   9829.1 50.809   9861.4 50.732   9963.8 50.802   10062.4 50.718
        10081.3 50.802   10184.8 50.711   10217.1 50.788   10314.1 50.711   10346.4 50.788
        10394.9 50.711   10488.3 50.774   10605.1 50.774   10739.8 50.760   10863.7 50.725
        10993.1 50.725   11122.4 50.725   11251.7 50.725   11381.1 50.725   11510.4 50.725
        11639.7 50.725   11769.1 50.725   11898.4 50.725   12027.7 50.725   12157.0 50.725
        12286.4 50.725   12418.4 50.725   12496.5 50.718
    """,
    (4, 'mass', 'published_model'): """
        16.2 54.428   48.5 54.428   80.8 54.421   113.2 54.421   145.5 54.414
        177.8 54.407   210.2 54.393   242.5 54.386   274.8 54.372   307.2 54.365
        339.5 54.344   371.8 54.338   404.2 54.303   436.5 54.289   468.8 54.275
        501.2 54.254   533.5 54.212   565.8 54.198   598.2 54.177   630.5 54.156
        662.8 54.128   695.2 54.121   727.5 54.100   759.8 54.079   792.1 54.052
        824.5 54.038   856.8 54.010   889.1 53.968   921.5 53.954   953.8 53.933
        986.1 53.912   1018.5 53.870   1050.8 53.849   1083.1 53.828   1115.5 53.808
        1147.8 53.780   1180.1 53.759   1212.5 53.731   1244.8 53.717   1277.1 53.696
        1309.5 53.675   1341.8 53.626   1374.1 53.605   1406.5 53.584   1438.8 53.556
        1471.1 53.515   1503.5 53.487   1535.8 53.473   1568.1 53.445   1600.5 53.424
        1632.8 53.396   1665.1 53.382   1697.5 53.361   1729.8 53.340   1762.1 53.319
        1794.5 53.291   1826.8 53.271   1859.1 53.222   1891.5 53.194   1923.8 53.180
        1956.1 53.152   1988.5 53.110   2020.8 53.089   2053.1 53.068   2085.5 53.040
        2117.8 53.020   2150.1 52.992   2182.4 52.971   2214.8 52.943   2247.1 52.929
        2279.4 52.908   2311.8 52.880   2344.1 52.852   2376.4 52.817   2408.8 52.796
        2441.1 52.775   2473.4 52.734   2505.8 52.713   2538.1 52.699   2570.4 52.685
        2602.8 52.650   2635.1 52.629   2667.4 52.615   2699.8 52.601   2732.1 52.573
        2764.4 52.552   2796.8 52.531   2829.1 52.517   2861.4 52.490   2893.8 52.448
        2926.1 52.434   2958.4 52.420   2990.8 52.392   3023.1 52.378   3055.4 52.364
        3087.8 52.343   3120.1 52.322   3152.4 52.308   3184.8 52.294   3217.1 52.266
        3249.4 52.252   3281.8 52.245   3314.1 52.218   3346.4 52.197   3378.8 52.190
        3411.1 52.148   3443.4 52.134   3475.8 52.113   3508.1 52.099   3540.4 52.085
        3572.7 52.071   3605.1 52.057   3637.4 52.043   3669.7 52.029   3702.1 52.015
        3734.4 52.001   3766.7 51.987   3799.1 51.960   3831.4 51.946   3863.7 51.932
        3896.1 51.911   3928.4 51.890   3960.7 51.883   3993.1 51.876   4025.4 51.869
        4057.7 51.862   4090.1 51.848   4122.4 51.834   4154.7 51.820   4187.1 51.806
        4219.4 51.792   4251.7 51.764   4284.1 51.750   4316.4 51.736   4348.7 51.715
        4381.1 51.709   4413.4 51.702   4445.7 51.695   4478.1 51.681   4510.4 51.667
        4542.7 51.653   4575.1 51.646   4607.4 51.632   4639.7 51.625   4672.1 51.618
        4704.4 51.597   4736.7 51.583   4769.1 51.576   4801.4 51.555   4833.7 51.541
        4866.1 51.527   4898.4 51.520   4930.7 51.520   4963.0 51.513   4995.4 51.499
        5027.7 51.485   5060.0 51.471   5092.4 51.464   5124.7 51.464   5157.0 51.457
        5189.4 51.444   5221.7 51.430   5254.0 51.416   5286.4 51.402   5318.7 51.395
        5351.0 51.388   5383.4 51.381   5415.7 51.381   5448.0 51.367   5480.4 51.360
        5512.7 51.346   5545.0 51.339   5577.4 51.332   5609.7 51.325   5642.0 51.318
        5674.4 51.304   5706.7 51.290   5739.0 51.283   5771.4 51.283   5803.7 51.269
        5836.0 51.262   5868.4 51.255   5900.7 51.241   5933.0 51.234   5965.4 51.234
        5997.7 51.227   6030.0 51.227   6062.4 51.227   6094.7 51.220   6127.0 51.213
        6159.4 51.199   6191.7 51.192   6224.0 51.185   6256.4 51.172   6288.7 51.165
        6321.0 51.158   6353.3 51.158   6385.7 51.158   6418.0 51.151   6450.3 51.137
        6482.7 51.130   6515.0 51.137   6547.3 51.137   6579.7 51.123   6612.0 51.123
        6644.3 51.109   6676.7 51.102   6709.0 51.095   6741.3 51.088   6773.7 51.088
        6806.0 51.074   6838.3 51.067   6870.7 51.060   6903.0 51.060   6935.3 51.060
        6967.7 51.060   7000.0 51.060   7032.3 51.053   7064.7 51.046   7097.0 51.039
        7129.3 51.032   7161.7 51.025   7194.0 51.018   7226.3 51.011   7258.7 51.011
        7291.0 51.011   7323.3 51.011   7355.7 51.004   7388.0 50.997   7420.3 50.990
        7452.7 50.990   7485.0 50.990   7517.3 50.990   7549.7 50.976   7582.0 50.976
        7614.3 50.969   7646.7 50.969   7679.0 50.962   7711.3 50.955   7743.6 50.948
        7776.0 50.941   7808.3 50.941   7840.6 50.941   7873.0 50.941   7905.3 50.941
        7937.6 50.941   7970.0 50.934   8002.3 50.927   8034.6 50.921   8067.0 50.914
        8099.3 50.914   8131.6 50.914   8164.0 50.907   8196.3 50.900   8228.6 50.893
        8261.0 50.893   8293.3 50.893   8325.6 50.893   8358.0 50.893   8390.3 50.893
        8422.6 50.886   8455.0 50.879   8487.3 50.865   8519.6 50.865   8552.0 50.865
        8584.3 50.865   8616.6 50.865   8649.0 50.865   8681.3 50.851   8713.6 50.851
        8746.0 50.844   8778.3 50.844   8810.6 50.844   8843.0 50.844   8875.3 50.844
        8907.6 50.837   8940.0 50.837   8972.3 50.823   9004.6 50.823   9037.0 50.823
        9069.3 50.823   9101.6 50.823   9133.9 50.823   9166.3 50.823   9198.6 50.816
        9230.9 50.809   9263.3 50.802   9295.6 50.802   9327.9 50.802   9360.3 50.802
        9392.6 50.802   9424.9 50.802   9457.3 50.802   9489.6 50.802   9521.9 50.802
        9554.3 50.795   9586.6 50.795   9618.9 50.788   9651.3 50.781   9683.6 50.774
        9715.9 50.774   9748.3 50.774   9780.6 50.774   9812.9 50.774   9845.3 50.774
        9877.6 50.774   9909.9 50.767   9942.3 50.767   9974.6 50.753   10006.9 50.753
        10039.3 50.746   10071.6 50.746   10103.9 50.746   10136.3 50.746   10168.6 50.746
        10200.9 50.746   10233.3 50.746   10265.6 50.746   10297.9 50.746   10330.3 50.746
        10362.6 50.746   10394.9 50.746   10427.3 50.739   10459.6 50.732   10491.9 50.725
        10524.2 50.718   10556.6 50.718   10588.9 50.718   10621.2 50.718   10653.6 50.718
        10685.9 50.718   10718.2 50.718   10750.6 50.718   10782.9 50.718   10815.2 50.718
        10847.6 50.718   10879.9 50.718   10912.2 50.718   10944.6 50.718   10976.9 50.718
        11009.2 50.718   11041.6 50.718   11073.9 50.718   11106.2 50.718   11138.6 50.718
        11170.9 50.718   11203.2 50.718   11235.6 50.718   11267.9 50.718   11300.2 50.718
        11332.6 50.718   11364.9 50.718   11397.2 50.718   11429.6 50.718   11461.9 50.718
        11494.2 50.718   11526.6 50.718   11558.9 50.718   11591.2 50.718   11623.6 50.718
        11655.9 50.718   11688.2 50.718   11720.6 50.718   11752.9 50.718   11785.2 50.718
        11817.6 50.718   11849.9 50.718   11882.2 50.718   11914.5 50.718   11946.9 50.718
        11979.2 50.718   12011.5 50.718   12043.9 50.718   12076.2 50.718   12108.5 50.718
        12140.9 50.718   12173.2 50.718   12205.5 50.718   12237.9 50.718   12270.2 50.718
        12302.5 50.718   12334.9 50.718   12367.2 50.718
    """,
    (4, 'surface', 'measurements'): """
        0.0 292.641   39.7 295.366   90.9 297.319   130.6 299.680   280.5 297.319
        281.8 301.568   411.5 303.221   523.6 301.852   567.7 304.165   709.1 304.874
        859.6 305.110   1000.8 305.346   1145.5 305.582   1292.8 305.582   1434.6 305.818
        1585.2 305.936   1727.3 306.054   1868.9 306.526   2029.3 307.234   2156.8 308.887
        2309.1 309.123   2453.1 309.595   2597.6 309.831   2747.2 310.540   2886.8 311.012
        3033.8 312.074   3186.4 313.137   3327.3 313.963   3475.2 314.789   3615.6 315.970
        3766.7 316.914   3914.6 317.858   4053.9 318.803   4200.0 319.629   4340.5 320.691
        4492.9 321.636   4636.4 322.344   4783.4 323.052   4927.3 323.997   5072.7 324.941
        5218.2 325.649   5361.5 326.358   5513.8 326.830   5654.5 327.538   5802.6 328.010
        5946.2 328.718   6096.4 329.191   6236.4 329.663   6381.8 330.253   6529.9 330.843
        6674.4 331.315   6814.1 331.788   6972.2 332.260   7105.1 332.614   7251.7 332.968
        7404.0 333.322   7551.5 333.676   7691.9 334.148   7839.7 334.148   7981.8 334.621
        8127.3 334.857   8272.1 335.093   8422.6 335.329   8563.6 335.565   8705.7 335.919
        8857.0 336.037   8998.3 336.273   9142.0 336.627   9294.3 336.863   9432.3 337.218
        9585.7 337.454   9727.3 337.690   9872.1 337.926   10018.2 338.162   10161.8 338.398
        10309.1 338.398   10454.5 338.634   10600.0 338.870   10754.2 339.106   10887.0 339.342
        11037.2 339.342   11181.8 339.933   11327.3 340.169   11473.7 340.051   11621.8 340.287
        11763.6 340.523   11909.1 340.523   12054.5 340.523   12200.0 340.523   12330.7 340.759
        12502.8 340.523   12629.8 340.523   12784.4 340.759   12925.1 340.523   13069.4 340.759
        13223.7 340.759   13366.1 340.523   13507.2 340.995   13651.7 340.995   13802.0 340.995
        13946.1 340.995   14092.6 340.995   14234.3 340.995   14385.1 340.759   14525.3 340.759
        14672.7 340.759   14824.2 340.641   14963.6 340.523   15109.1 340.523   15252.5 340.523
        15345.5 340.405
    """,
    (4, 'surface', 'published_model'): """
        0.0 291.298   36.4 291.889   72.7 292.833   109.1 294.013   145.5 295.666
        181.8 296.492   218.2 297.791   254.5 299.207   290.9 299.916   327.3 300.388
        363.6 300.978   400.0 301.568   436.4 301.922   472.7 302.277   509.1 302.749
        545.5 302.867   581.8 303.103   618.2 303.103   654.5 303.221   690.9 303.457
        727.3 303.693   763.6 303.811   800.0 303.811   836.4 303.811   872.7 303.811
        909.1 303.811   945.5 303.929   981.8 304.165   1018.2 304.283   1054.5 304.283
        1090.9 304.283   1127.3 304.283   1163.6 304.283   1200.0 304.283   1236.4 304.283
        1272.7 304.283   1309.1 304.283   1345.5 304.283   1381.8 304.283   1418.2 304.283
        1454.5 304.283   1490.9 304.283   1527.3 304.283   1563.6 304.283   1600.0 304.283
        1636.4 304.283   1672.7 304.283   1709.1 304.283   1745.5 304.401   1781.8 304.519
        1818.2 304.637   1854.5 304.637   1890.9 304.755   1927.3 304.637   1963.6 304.637
        2000.0 304.755   2036.4 304.874   2072.7 305.110   2109.1 305.346   2145.5 306.290
        2181.8 306.290   2218.2 306.526   2254.5 307.116   2290.9 307.234   2327.3 306.998
        2363.6 306.880   2400.0 306.998   2436.4 307.234   2472.7 307.352   2509.1 307.589
        2545.5 308.297   2581.8 308.297   2618.2 308.297   2654.5 308.415   2690.9 308.651
        2727.3 308.887   2763.6 309.005   2800.0 309.123   2836.4 309.241   2872.7 309.241
        2909.1 309.595   2945.5 309.713   2981.8 309.949   3018.2 310.304   3054.5 310.658
        3090.9 310.894   3127.3 311.130   3163.6 311.484   3200.0 311.602   3236.4 311.838
        3272.7 312.074   3309.1 312.310   3345.5 312.546   3381.8 312.782   3418.2 313.019
        3454.5 313.255   3490.9 313.373   3527.3 313.491   3563.6 313.727   3600.0 314.199
        3636.4 314.435   3672.7 314.789   3709.1 315.261   3745.5 315.497   3781.8 315.616
        3818.2 315.852   3854.5 315.970   3890.9 316.206   3927.3 316.442   3963.6 316.796
        4000.0 316.796   4036.4 317.032   4072.7 317.268   4109.1 317.504   4145.5 317.740
        4181.8 317.976   4218.2 318.212   4254.5 318.449   4290.9 318.567   4327.3 319.039
        4363.6 319.275   4400.0 319.511   4436.4 319.747   4472.7 320.101   4509.1 320.219
        4545.5 320.337   4581.8 320.573   4618.2 320.809   4654.5 320.927   4690.9 321.164
        4727.3 321.282   4763.6 321.400   4800.0 321.636   4836.4 321.754   4872.7 321.990
        4909.1 322.226   4945.5 322.462   4981.8 322.698   5018.2 322.934   5054.5 323.170
        5090.9 323.406   5127.3 323.642   5163.6 323.879   5200.0 324.115   5236.4 324.351
        5272.7 324.469   5309.1 324.587   5345.5 324.705   5381.8 324.941   5418.2 325.177
        5454.5 325.295   5490.9 325.413   5527.3 325.531   5563.6 325.649   5600.0 325.885
        5636.4 326.003   5672.7 326.239   5709.1 326.239   5745.5 326.358   5781.8 326.594
        5818.2 326.712   5854.5 326.830   5890.9 327.066   5927.3 327.302   5963.6 327.420
        6000.0 327.420   6036.4 327.538   6072.7 327.774   6109.1 328.010   6145.5 328.128
        6181.8 328.128   6218.2 328.246   6254.5 328.482   6290.9 328.600   6327.3 328.718
        6363.6 328.718   6400.0 328.954   6436.4 329.073   6472.7 329.191   6509.1 329.427
        6545.5 329.663   6581.8 329.781   6618.2 329.781   6654.5 329.899   6690.9 330.135
        6727.3 330.253   6763.6 330.371   6800.0 330.371   6836.4 330.607   6872.7 330.843
        6909.1 330.961   6945.5 330.961   6981.8 330.961   7018.2 331.197   7054.5 331.315
        7090.9 331.433   7127.3 331.433   7163.6 331.551   7200.0 331.788   7236.4 331.906
        7272.7 331.906   7309.1 331.906   7345.5 332.142   7381.8 332.142   7418.2 332.260
        7454.5 332.378   7490.9 332.496   7527.3 332.614   7563.6 332.614   7600.0 332.614
        7636.4 332.732   7672.7 332.968   7709.1 332.968   7745.5 333.086   7781.8 333.086
        7818.2 333.086   7854.5 333.086   7890.9 333.086   7927.3 333.086   7963.6 333.204
        8000.0 333.204   8036.4 333.440   8072.7 333.558   8109.1 333.558   8145.5 333.558
        8181.8 333.558   8218.2 333.558   8254.5 333.558   8290.9 333.676   8327.3 333.794
        8363.6 333.794   8400.0 333.912   8436.4 333.794   8472.7 333.912   8509.1 334.030
        8545.5 334.148   8581.8 334.148   8618.2 334.266   8654.5 334.384   8690.9 334.384
        8727.3 334.384   8763.6 334.503   8800.0 334.503   8836.4 334.503   8872.7 334.384
        8909.1 334.503   8945.5 334.621   8981.8 334.739   9018.2 334.739   9054.5 334.739
        9090.9 334.857   9127.3 334.857   9163.6 335.093   9200.0 335.211   9236.4 335.211
        9272.7 335.211   9309.1 335.211   9345.5 335.211   9381.8 335.211   9418.2 335.211
        9454.5 335.211   9490.9 335.211   9527.3 335.329   9563.6 335.329   9600.0 335.565
        9636.4 335.683   9672.7 335.683   9709.1 335.683   9745.5 335.683   9781.8 335.801
        9818.2 335.801   9854.5 335.919   9890.9 335.919   9927.3 335.919   9963.6 335.919
        10000.0 335.919   10036.4 335.919   10072.7 336.037   10109.1 336.155   10145.5 336.273
        10181.8 336.391   10218.2 336.391   10254.5 336.391   10290.9 336.391   10327.3 336.391
        10363.6 336.391   10400.0 336.391   10436.4 336.391   10472.7 336.509   10509.1 336.627
        10545.5 336.745   10581.8 336.863   10618.2 336.863   10654.5 336.863   10690.9 336.863
        10727.3 336.981   10763.6 336.981   10800.0 337.218   10836.4 337.336   10872.7 337.454
        10909.1 337.454   10945.5 337.690   10981.8 337.690   11018.2 337.926   11054.5 337.926
        11090.9 338.044   11127.3 338.044   11163.6 338.162   11200.0 338.162   11236.4 338.280
        11272.7 338.398   11309.1 338.398   11345.5 338.516   11381.8 338.634   11418.2 338.752
        11454.5 338.752   11490.9 338.752   11527.3 338.752   11563.6 338.752   11600.0 338.752
        11636.4 338.752   11672.7 338.752   11709.1 338.516   11745.5 338.988   11781.8 338.752
        11818.2 338.870   11854.5 339.460   11890.9 338.988   11927.3 339.106   11963.6 339.106
        12000.0 338.988   12036.4 339.224   12072.7 339.460   12109.1 339.460   12145.5 339.342
        12181.8 338.988   12218.2 339.106   12254.5 339.106   12290.9 338.988   12327.3 338.988
        12363.6 338.988   12400.0 339.224   12436.4 339.106   12509.1 339.342   12545.5 339.342
        12581.8 339.460   12618.2 339.460   12654.5 338.870   12690.9 339.106   12727.3 339.224
        12763.6 339.224   12800.0 339.224   12836.4 339.224   12872.7 339.106   12909.1 338.988
        12945.5 339.696   13018.2 339.106   13054.5 339.106   13090.9 339.342   13127.3 339.815
        13163.6 339.696   13200.0 339.342   13236.4 339.106   13272.7 338.988   13309.1 339.106
        13345.5 339.106   13381.8 339.106   13418.2 339.106   13454.5 339.224   13490.9 339.106
        13527.3 339.815   13563.6 339.696   13600.0 339.815   13636.4 339.696   13672.7 339.460
        13709.1 339.696   13745.5 339.933   13781.8 339.815   13818.2 339.815   13854.5 339.933
        13890.9 339.342   13927.3 339.460   13963.6 340.051   14000.0 339.815   14036.4 339.696
        14072.7 339.460   14109.1 339.578   14181.8 339.933   14218.2 339.933   14254.5 339.815
        14290.9 339.815   14327.3 339.815   14363.6 339.696   14400.0 339.696   14436.4 339.815
        14472.7 339.815   14509.1 339.342   14545.5 339.342   14581.8 339.106   14618.2 339.342
        14654.5 339.106   14690.9 339.342   14727.3 339.578   14763.6 339.106   14800.0 339.224
        14836.4 338.988   14872.7 339.224   14909.1 339.460   14945.5 339.460   14981.8 339.460
        15018.2 339.224   15054.5 339.224   15090.9 339.224   15127.3 339.342   15163.6 339.578
        15200.0 338.988   15236.4 338.988
    """,
    (4, 'surface', 'gas'): """
        72.7 328.010   109.1 335.447   145.5 342.293   181.8 344.418   218.2 341.821
        254.5 339.696   290.9 337.926   327.3 338.044   363.6 339.342   400.0 340.641
        436.4 341.113   472.7 340.287   509.1 340.169   545.5 340.051   581.8 340.051
        618.2 339.933   654.5 339.696   690.9 339.696   727.3 339.933   763.6 339.815
        800.0 339.460   836.4 339.460   872.7 339.815   909.1 340.169   945.5 340.287
        981.8 340.405   1018.2 340.405   1054.5 340.169   1090.9 340.169   1127.3 340.287
        1163.6 339.578   1200.0 339.342   1236.4 339.578   1272.7 340.051   1309.1 340.405
        1345.5 340.169   1381.8 339.815   1418.2 339.578   1454.5 339.578   1490.9 339.815
        1527.3 339.578   1563.6 339.460   1600.0 339.460   1636.4 339.815   1672.7 340.287
        1709.1 340.641   1745.5 340.641   1781.8 340.169   1818.2 339.815   1854.5 339.933
        1890.9 339.815   1927.3 339.578   1963.6 339.815   2000.0 339.933   2036.4 339.696
        2072.7 339.342   2109.1 339.933   2145.5 346.543   2181.8 351.501   2218.2 346.543
        2254.5 342.057   2290.9 338.280   2327.3 334.857   2363.6 332.378   2400.0 333.794
        2436.4 340.759   2472.7 343.474   2509.1 340.995   2545.5 337.808   2581.8 336.509
        2618.2 337.336   2654.5 338.752   2690.9 340.759   2727.3 340.523   2763.6 339.578
        2800.0 338.752   2836.4 338.634   2872.7 339.106   2909.1 339.578   2945.5 339.933
        2981.8 339.696   3018.2 339.460   3054.5 339.342   3090.9 339.342   3127.3 339.224
        3163.6 339.106   3200.0 339.224   3236.4 339.578   3272.7 339.460   3309.1 339.224
        3345.5 338.988   3381.8 338.870   3418.2 338.870   3454.5 338.870   3490.9 338.988
        3527.3 339.342   3563.6 339.696   3600.0 338.988   3636.4 338.634   3672.7 339.460
        3709.1 339.460   3745.5 339.342   3781.8 339.342   3818.2 339.224   3854.5 339.224
        3890.9 339.224   3927.3 339.106   3963.6 338.870   4000.0 338.988   4036.4 339.224
        4072.7 339.696   4109.1 340.051   4145.5 339.815   4181.8 339.106   4218.2 338.988
        4254.5 339.224   4290.9 339.342   4327.3 339.342   4363.6 339.342   4400.0 339.342
        4436.4 339.224   4472.7 338.988   4509.1 338.988   4545.5 338.988   4581.8 339.224
        4618.2 338.988   4654.5 338.870   4690.9 338.988   4727.3 339.224   4763.6 339.460
        4800.0 339.578   4836.4 339.460   4872.7 339.460   4909.1 339.460   4945.5 339.578
        4981.8 339.578   5018.2 339.578   5054.5 339.578   5090.9 339.460   5127.3 339.578
        5163.6 339.933   5200.0 340.051   5236.4 340.051   5272.7 340.169   5309.1 340.287
        5345.5 340.051   5381.8 339.342   5418.2 339.696   5454.5 340.169   5490.9 339.696
        5527.3 339.342   5563.6 339.342   5600.0 339.460   5636.4 339.578   5672.7 339.578
        5709.1 339.696   5745.5 339.933   5781.8 339.696   5818.2 339.106   5854.5 338.988
        5890.9 339.106   5927.3 339.342   5963.6 339.578   6000.0 339.578   6036.4 339.578
        6072.7 339.696   6109.1 339.933   6145.5 339.696   6181.8 339.815   6218.2 339.815
        6254.5 339.460   6290.9 339.460   6327.3 339.578   6363.6 339.460   6400.0 339.696
        6436.4 339.933   6472.7 339.815   6509.1 339.460   6545.5 339.460   6581.8 339.815
        6618.2 339.933   6654.5 339.815   6690.9 339.460   6727.3 339.578   6763.6 340.051
        6800.0 340.405   6836.4 340.287   6872.7 339.696   6909.1 339.460   6945.5 339.342
        6981.8 339.342   7018.2 339.460   7054.5 339.933   7090.9 340.169   7127.3 339.696
        7163.6 339.696   7200.0 340.169   7236.4 340.169   7272.7 339.815   7309.1 339.815
        7345.5 340.051   7381.8 339.933   7418.2 339.696   7454.5 339.933   7490.9 340.169
        7527.3 340.405   7563.6 339.578   7600.0 339.460   7636.4 339.460   7672.7 339.460
        7709.1 339.342   7745.5 339.460   7781.8 339.578   7818.2 339.460   7854.5 339.460
        7890.9 339.342   7927.3 339.342   7963.6 339.342   8000.0 339.460   8036.4 339.460
        8072.7 339.224   8109.1 338.988   8145.5 338.988   8181.8 339.342   8218.2 339.342
        8254.5 338.752   8290.9 338.752   8327.3 339.342   8363.6 339.460   8400.0 339.342
        8436.4 339.460   8472.7 339.578   8509.1 339.696   8545.5 339.933   8581.8 339.933
        8618.2 339.460   8654.5 339.578   8690.9 339.578   8727.3 339.578   8763.6 339.578
        8800.0 339.578   8836.4 339.578   8872.7 339.578   8909.1 339.460   8945.5 339.342
        8981.8 339.342   9018.2 339.342   9054.5 339.578   9090.9 339.933   9127.3 339.815
        9163.6 339.578   9200.0 339.460   9236.4 339.224   9272.7 338.988   9309.1 339.224
        9345.5 339.578   9381.8 339.933   9418.2 339.933   9454.5 339.696   9490.9 339.460
        9527.3 339.224   9563.6 339.106   9600.0 339.578   9636.4 340.405   9672.7 340.405
        9709.1 339.815   9745.5 339.933   9781.8 340.169   9818.2 339.696   9854.5 339.224
        9890.9 338.988   9927.3 339.460   9963.6 339.815   10000.0 339.815   10036.4 339.578
        10072.7 339.578   10109.1 339.578   10145.5 339.342   10181.8 339.342   10218.2 339.342
        10254.5 339.342   10290.9 339.460   10327.3 339.578   10400.0 339.106   10472.7 339.815
        10509.1 339.933   10545.5 340.051   10581.8 340.051   10618.2 340.051   10654.5 340.051
        10727.3 338.870   10763.6 338.870   10800.0 340.051   10836.4 340.051   10909.1 339.815
        10981.8 340.523   11018.2 340.641   11054.5 340.759   11090.9 339.342   11127.3 339.578
        11818.2 339.106   11854.5 338.988   12109.1 338.870   12218.2 339.578   12254.5 339.578
        12290.9 339.342   12327.3 339.342   12363.6 339.578   12400.0 340.287   12436.4 340.287
        12472.7 338.988   12509.1 339.106   12545.5 339.106   12581.8 338.870   12618.2 338.870
        12727.3 340.641   12763.6 340.523   12945.5 339.106   12981.8 338.516   13018.2 339.342
        13054.5 339.342   13090.9 339.578   13236.4 339.342   13272.7 339.578   13454.5 339.815
        13527.3 338.870   13563.6 338.870   13600.0 339.106   13672.7 339.815   13781.8 339.342
        13854.5 339.342   13963.6 339.224   14000.0 338.988   14109.1 340.287   14181.8 339.342
        14327.3 338.988   14363.6 338.988   14400.0 338.988   14436.4 339.106   14545.5 339.342
        14618.2 339.815   14800.0 339.815   14836.4 339.578   14909.1 338.870   14945.5 338.870
        14981.8 338.634   15018.2 338.398   15054.5 338.398   15090.9 338.398   15127.3 338.516
    """,
    (4, 'center', 'measurements'): """
        0.0 290.422   36.1 293.137   98.3 295.131   144.5 297.059   162.5 298.690
        234.8 292.941   288.9 294.902   350.3 297.078   397.3 301.961   401.3 299.020
        541.1 300.686   686.2 302.255   828.1 302.843   965.4 303.235   1119.6 303.431
        1228.0 304.706   1259.2 303.431   1378.5 304.804   1397.7 303.627   1498.9 303.627
        1516.9 304.804   1665.4 305.000   1808.6 305.196   1949.8 305.392   2101.9 306.373
        2237.7 308.137   2384.8 307.941   2525.8 308.333   2670.7 308.725   2820.2 309.314
        2959.3 309.902   3102.9 310.882   3240.5 311.863   3366.7 310.546   3398.2 312.451
        3543.8 313.431   3680.4 314.412   3828.4 315.392   3965.2 316.569   4124.6 317.353
        4258.8 318.333   4397.3 317.206   4409.6 319.118   4554.0 320.098   4695.3 320.882
        4840.4 321.667   4984.2 322.451   5128.1 323.235   5262.0 324.020   5420.0 324.608
        5558.8 325.294   5709.1 325.980   5851.0 326.569   5990.2 327.157   6147.4 327.549
        6280.8 328.137   6424.9 328.529   6569.8 329.118   6727.6 329.510   6848.3 330.098
        6948.1 328.922   7006.8 330.588   7079.0 329.412   7109.1 330.882   7225.1 329.902
        7241.5 331.176   7375.2 330.196   7404.1 331.471   7523.9 330.490   7628.5 332.059
        7638.8 330.882   7757.5 332.255   7819.4 331.078   7918.7 332.647   7927.8 331.373
        8060.9 332.745   8194.6 332.941   8339.1 333.235   8487.6 333.431   8632.1 333.824
        8779.1 333.824   8919.0 334.020   9067.5 334.412   9209.9 334.608   9356.4 334.804
        9501.3 334.804   9647.2 335.196   9785.9 335.392   9934.4 335.588   10072.9 335.784
        10223.3 336.176   10365.7 336.569   10507.9 336.765   10654.6 336.961   10785.3 337.353
        10932.7 337.941   10985.7 336.765   11045.9 338.333   11118.1 337.157   11275.4 337.451
        11409.5 337.745   11557.6 337.843   11708.1 337.941   11843.9 338.137   11991.0 338.137
        12138.0 338.137   12279.9 338.333   12419.3 338.333   12561.4 338.529   12713.3 338.529
        12857.8 338.529   13015.5 338.333   13146.7 338.529   13291.2 338.529   13435.7 338.529
        13580.1 338.529   13724.6 338.529   13869.1 338.529   14019.6 338.529   14158.0 338.529
        14302.5 338.529   14447.0 338.529   14591.4 338.529   14735.9 338.529   14874.3 338.529
        15030.0 338.529   15181.3 338.333   15276.4 338.529
    """,
    (4, 'center', 'published_model'): """
        18.1 291.176   54.2 291.569   90.3 292.059   126.4 292.941   162.5 294.020
        198.6 295.784   234.8 296.471   270.9 297.549   307.0 299.118   343.1 300.000
        379.2 300.490   415.3 300.784   451.5 301.373   487.6 301.863   523.7 302.157
        559.8 302.549   595.9 302.745   632.1 302.941   668.2 303.137   704.3 303.333
        740.4 303.529   776.5 303.725   812.6 303.824   848.8 303.922   884.9 303.922
        921.0 303.824   957.1 303.824   993.2 303.922   1029.3 304.020   1065.5 304.118
        1101.6 304.216   1137.7 304.216   1173.8 304.216   1209.9 304.216   1246.0 304.216
        1282.2 304.216   1318.3 304.216   1354.4 304.216   1390.5 304.216   1426.6 304.216
        1462.8 304.216   1498.9 304.216   1535.0 304.118   1571.1 304.118   1607.2 304.118
        1643.3 304.118   1679.5 304.118   1715.6 304.118   1751.7 304.118   1787.8 304.118
        1823.9 304.118   1860.0 304.118   1896.2 304.118   1932.3 304.118   1968.4 304.118
        2004.5 304.216   2040.6 304.314   2076.7 304.510   2112.9 304.608   2149.0 304.902
        2185.1 305.686   2221.2 305.882   2257.3 305.980   2293.5 306.471   2329.6 306.569
        2365.7 306.471   2401.8 306.373   2437.9 306.471   2474.0 306.569   2510.2 306.667
        2546.3 306.765   2582.4 307.255   2618.5 307.353   2654.6 307.451   2690.7 307.647
        2726.9 307.745   2763.0 307.941   2799.1 308.137   2835.2 308.235   2871.3 308.333
        2907.4 308.431   2943.6 308.627   2979.7 308.824   3015.8 309.020   3051.9 309.314
        3088.0 309.510   3124.2 309.902   3160.3 310.196   3196.4 310.392   3232.5 310.588
        3268.6 310.882   3304.7 310.980   3340.9 311.176   3377.0 311.373   3413.1 311.471
        3449.2 311.667   3485.3 311.961   3521.4 312.255   3557.6 312.353   3593.7 312.549
        3629.8 312.745   3665.9 313.039   3702.0 313.235   3738.1 313.529   3774.3 313.922
        3810.4 314.216   3846.5 314.412   3882.6 314.804   3918.7 315.000   3954.9 315.196
        3991.0 315.490   4027.1 315.784   4063.2 315.980   4099.3 316.176   4135.4 316.373
        4171.6 316.373   4207.7 316.569   4243.8 316.863   4279.9 317.157   4316.0 317.353
        4352.1 317.647   4388.3 317.941   4424.4 318.137   4460.5 318.333   4496.6 318.725
        4532.7 318.922   4568.8 319.118   4605.0 319.412   4641.1 319.510   4677.2 319.510
        4713.3 319.706   4749.4 320.098   4785.6 320.196   4821.7 320.294   4857.8 320.490
        4893.9 320.686   4930.0 320.882   4966.1 320.980   5002.3 321.176   5038.4 321.373
        5074.5 321.667   5110.6 321.863   5146.7 322.059   5182.8 322.255   5219.0 322.451
        5255.1 322.843   5291.2 323.039   5327.3 323.039   5363.4 323.333   5399.5 323.529
        5435.7 323.627   5471.8 323.725   5507.9 324.020   5544.0 324.118   5580.1 324.314
        5616.3 324.510   5652.4 324.510   5688.5 324.608   5724.6 324.804   5760.7 325.000
        5796.8 325.196   5833.0 325.392   5869.1 325.588   5905.2 325.784   5941.3 325.882
        5977.4 326.078   6013.5 326.176   6049.7 326.275   6085.8 326.569   6121.9 326.765
        6158.0 326.863   6194.1 326.863   6230.2 326.961   6266.4 327.157   6302.5 327.255
        6338.6 327.451   6374.7 327.451   6410.8 327.647   6447.0 327.745   6483.1 327.843
        6519.2 327.941   6555.3 328.039   6591.4 328.137   6627.5 328.431   6663.7 328.627
        6699.8 328.824   6735.9 328.824   6772.0 328.922   6808.1 329.020   6844.2 329.216
        6880.4 329.412   6916.5 329.608   6952.6 329.804   6988.7 329.902   7024.8 330.000
        7060.9 330.000   7097.1 330.196   7133.2 330.294   7169.3 330.392   7205.4 330.490
        7241.5 330.588   7277.7 330.588   7313.8 330.784   7349.9 330.784   7386.0 330.882
        7422.1 330.980   7458.2 330.980   7494.4 331.078   7530.5 331.275   7566.6 331.471
        7602.7 331.569   7638.8 331.667   7674.9 331.667   7711.1 331.667   7747.2 331.667
        7783.3 331.765   7819.4 331.863   7855.5 331.961   7891.6 331.961   7927.8 331.961
        7963.9 331.961   8000.0 331.961   8036.1 331.961   8072.2 331.961   8108.4 331.961
        8144.5 331.961   8180.6 331.961   8216.7 331.961   8252.8 332.059   8288.9 332.255
        8325.1 332.353   8361.2 332.451   8397.3 332.549   8433.4 332.647   8469.5 332.647
        8505.6 332.549   8541.8 332.745   8577.9 332.843   8614.0 332.941   8650.1 332.941
        8686.2 332.941   8722.3 332.941   8758.5 332.941   8794.6 332.941   8830.7 332.941
        8866.8 332.941   8902.9 332.941   8939.1 332.941   8975.2 333.039   9011.3 333.137
        9047.4 333.235   9083.5 333.235   9119.6 333.333   9155.8 333.431   9191.9 333.431
        9228.0 333.529   9264.1 333.627   9300.2 333.627   9336.3 333.627   9372.5 333.627
        9408.6 333.627   9444.7 333.627   9480.8 333.627   9516.9 333.627   9553.0 333.725
        9589.2 333.725   9625.3 333.824   9661.4 333.922   9697.5 333.922   9733.6 333.922
        9769.8 333.922   9805.9 334.020   9842.0 334.020   9878.1 334.216   9914.2 334.314
        9950.3 334.314   9986.5 334.314   10022.6 334.216   10058.7 334.118   10094.8 334.118
        10130.9 334.216   10167.0 334.216   10203.2 334.314   10239.3 334.314   10275.4 334.314
        10311.5 334.314   10347.6 334.314   10383.7 334.314   10419.9 334.314   10456.0 334.412
        10492.1 334.510   10528.2 334.608   10564.3 334.412   10600.5 334.314   10636.6 334.118
        10672.7 334.314   10708.8 334.412   10744.9 334.902   10781.0 335.196   10817.2 335.392
        10853.3 335.882   10889.4 336.765   10925.5 337.157   10961.6 337.353   10997.7 337.549
        11033.9 337.647   11070.0 337.843   11106.1 337.843   11142.2 338.039   11178.3 338.039
        11214.4 338.137   11250.6 338.333   11286.7 338.431   11322.8 338.431   11358.9 338.529
        11395.0 338.627   11431.2 338.725   11467.3 338.725   11503.4 338.725   11539.5 338.725
        11575.6 338.725   11611.7 338.824   11647.9 338.725   11684.0 338.725   11720.1 339.314
        11756.2 338.922   11792.3 339.118   11828.4 339.118   11864.6 339.118   11900.7 339.020
        11936.8 339.020   11972.9 339.020   12009.0 339.020   12045.1 339.020   12081.3 339.020
        12117.4 339.216   12153.5 339.216   12189.6 339.020   12225.7 339.118   12261.9 339.608
        12298.0 339.608   12334.1 339.412   12370.2 339.412   12406.3 339.118   12478.6 339.412
        12514.7 339.412   12550.8 339.510   12586.9 339.412   12623.0 339.510   12659.1 339.314
        12695.3 339.412   12731.4 339.412   12767.5 339.216   12803.6 339.216   12839.7 339.314
        12875.8 339.314   12912.0 339.314   13020.3 339.216   13056.4 339.706   13092.6 339.706
        13128.7 339.216   13164.8 339.216   13200.9 339.412   13237.0 339.608   13273.1 339.608
        13309.3 339.216   13345.4 339.314   13381.5 339.314   13417.6 339.216   13453.7 339.216
        13489.8 339.412   13526.0 339.216   13562.1 339.706   13598.2 339.510   13634.3 339.706
        13670.4 339.216   13706.5 339.216   13742.7 339.216   13778.8 339.216   13814.9 339.314
        13851.0 339.608   13887.1 339.608   13995.5 339.608   14031.6 339.314   14067.7 339.314
        14103.8 339.412   14140.0 339.412   14212.2 339.706   14248.3 339.216   14284.4 339.314
        14320.5 339.314   14356.7 339.412   14392.8 339.608   14428.9 339.608   14465.0 339.608
        14501.1 339.510   14537.2 339.510   14573.4 339.510   14609.5 339.412   14645.6 339.216
        14681.7 339.706   14717.8 339.608   14754.0 339.608   14826.2 339.314   14862.3 339.216
        14898.4 339.608   14934.5 339.510   14970.7 339.412   15006.8 339.412   15042.9 339.412
        15079.0 339.412   15115.1 339.412   15151.2 339.412
    """,
    (4, 'center', 'gas'): """
        90.3 332.059   126.4 339.412   162.5 343.725   198.6 345.980   234.8 342.549
        270.9 339.804   307.0 337.647   343.1 338.627   379.2 339.902   415.3 341.176
        451.5 341.373   487.6 340.686   523.7 340.098   559.8 340.000   595.9 339.804
        632.1 339.804   668.2 340.000   704.3 340.000   740.4 339.902   776.5 339.706
        812.6 339.412   848.8 339.608   884.9 339.902   921.0 340.294   957.1 340.294
        993.2 340.490   1029.3 340.294   1065.5 340.196   1101.6 340.294   1137.7 340.000
        1173.8 339.608   1209.9 339.216   1246.0 339.510   1282.2 340.098   1318.3 340.294
        1354.4 340.098   1390.5 339.804   1426.6 339.510   1462.8 339.412   1498.9 339.706
        1535.0 339.706   1571.1 339.608   1607.2 339.804   1643.3 340.098   1679.5 340.294
        1715.6 340.588   1751.7 340.392   1787.8 340.000   1823.9 339.902   1860.0 340.000
        1896.2 339.706   1932.3 339.412   1968.4 339.706   2004.5 339.804   2040.6 339.706
        2076.7 339.216   2112.9 341.863   2149.0 349.510   2185.1 354.510   2221.2 347.941
        2257.3 344.902   2293.5 336.667   2329.6 333.627   2365.7 332.549   2401.8 335.490
        2437.9 340.882   2474.0 343.529   2510.2 339.020   2546.3 337.255   2582.4 336.373
        2618.5 337.647   2654.6 339.510   2690.7 340.882   2726.9 340.686   2763.0 339.314
        2799.1 338.922   2835.2 339.020   2871.3 339.510   2907.4 340.000   2943.6 340.294
        2979.7 339.902   3015.8 339.412   3051.9 339.216   3088.0 339.216   3124.2 339.216
        3160.3 338.922   3196.4 339.118   3232.5 339.510   3268.6 339.608   3304.7 339.314
        3340.9 339.412   3377.0 339.314   3413.1 339.118   3449.2 339.118   3485.3 339.020
        3521.4 339.314   3557.6 339.412   3593.7 338.627   3629.8 338.529   3665.9 339.118
        3702.0 339.608   3738.1 339.608   3774.3 339.314   3810.4 339.118   3846.5 338.922
        3882.6 339.118   3918.7 339.510   3954.9 339.314   3991.0 339.216   4027.1 339.314
        4063.2 339.706   4099.3 340.196   4135.4 339.902   4171.6 339.412   4207.7 339.020
        4243.8 338.922   4279.9 339.216   4316.0 339.020   4352.1 338.824   4388.3 339.118
        4424.4 339.314   4460.5 339.216   4496.6 339.020   4532.7 339.020   4568.8 339.020
        4605.0 339.020   4641.1 338.824   4677.2 338.824   4713.3 339.020   4749.4 339.216
        4785.6 339.510   4821.7 339.608   4857.8 339.412   4893.9 339.412   4930.0 339.412
        4966.1 339.608   5002.3 339.608   5038.4 339.412   5074.5 339.216   5110.6 339.216
        5146.7 339.412   5182.8 339.706   5219.0 339.902   5255.1 340.000   5291.2 340.000
        5327.3 339.608   5363.4 339.216   5399.5 339.216   5435.7 339.608   5471.8 340.098
        5507.9 339.804   5544.0 339.412   5580.1 339.608   5616.3 339.608   5652.4 339.412
        5688.5 339.608   5724.6 339.804   5760.7 339.608   5796.8 339.608   5833.0 339.314
        5869.1 339.314   5905.2 339.216   5941.3 339.216   5977.4 339.412   6013.5 339.608
        6049.7 339.608   6085.8 339.902   6121.9 339.902   6158.0 339.510   6194.1 339.804
        6230.2 339.902   6266.4 339.706   6302.5 339.314   6338.6 339.216   6374.7 339.510
        6410.8 339.902   6447.0 340.098   6483.1 339.804   6519.2 339.412   6555.3 339.216
        6591.4 339.608   6627.5 339.902   6663.7 339.902   6699.8 339.510   6735.9 339.510
        6772.0 340.098   6808.1 340.490   6844.2 340.392   6880.4 340.000   6916.5 339.706
        6952.6 339.314   6988.7 339.118   7024.8 339.216   7060.9 339.510   7097.1 340.000
        7133.2 339.804   7169.3 339.608   7205.4 340.098   7241.5 340.294   7277.7 340.098
        7313.8 339.804   7349.9 340.098   7386.0 340.000   7422.1 339.706   7458.2 339.902
        7494.4 340.196   7530.5 340.392   7566.6 339.510   7602.7 339.412   7638.8 339.412
        7674.9 339.608   7711.1 339.412   7747.2 339.412   7783.3 339.412   7819.4 339.216
        7855.5 339.412   7891.6 339.412   7927.8 339.412   7963.9 339.412   8000.0 339.608
        8036.1 339.608   8072.2 339.314   8108.4 339.118   8144.5 339.118   8180.6 339.216
        8216.7 339.314   8252.8 338.824   8288.9 338.627   8325.1 339.020   8361.2 339.412
        8397.3 339.412   8433.4 339.608   8469.5 339.608   8505.6 339.608   8541.8 339.608
        8577.9 340.000   8614.0 339.804   8650.1 339.412   8686.2 339.608   8722.3 339.706
        8758.5 339.706   8794.6 339.706   8830.7 339.706   8866.8 339.706   8902.9 339.608
        8939.1 339.314   8975.2 339.118   9011.3 339.118   9047.4 339.314   9083.5 339.804
        9119.6 339.706   9155.8 339.412   9191.9 339.412   9228.0 339.412   9264.1 339.216
        9300.2 339.216   9336.3 339.510   9372.5 339.608   9408.6 339.706   9444.7 339.706
        9480.8 339.608   9516.9 339.412   9553.0 339.216   9589.2 339.118   9625.3 339.216
        9661.4 340.000   9697.5 340.098   9733.6 339.902   9769.8 340.000   9805.9 340.196
        9842.0 340.196   9878.1 339.608   9914.2 339.412   9950.3 339.804   9986.5 340.000
        10022.6 339.804   10058.7 339.608   10094.8 339.412   10130.9 339.412   10167.0 339.412
        10203.2 339.412   10239.3 339.216   10275.4 339.216   10311.5 339.216   10347.6 339.412
        10383.7 339.412   10419.9 339.412   10456.0 339.608   10492.1 339.706   10528.2 339.706
        10564.3 339.706   10600.5 339.804   10636.6 339.902   10672.7 339.412   10708.8 339.020
        10744.9 338.824   10781.0 339.216   10817.2 339.804   10853.3 340.000   10889.4 339.706
        10925.5 339.608   10961.6 339.902   10997.7 340.392   11033.9 340.588   11070.0 340.392
        11106.1 339.902   11142.2 339.510   11178.3 339.804   11214.4 340.000   11250.6 340.098
        11286.7 340.000   11322.8 339.804   11358.9 339.608   11395.0 339.510   11431.2 340.000
        11467.3 340.392   11503.4 340.392   11539.5 340.392   11575.6 340.392   11611.7 340.000
        11647.9 339.510   11684.0 338.922   11720.1 338.922   11792.3 339.706   11828.4 339.706
        11864.6 339.608   11900.7 339.608   11936.8 339.510   11972.9 339.510   12009.0 339.510
        12045.1 339.510   12081.3 339.510   12189.6 339.608   12225.7 339.510   12261.9 339.118
        12370.2 340.490   12406.3 340.294   12442.4 340.000   12478.6 338.922   12623.0 338.922
        12659.1 340.098   12695.3 340.392   12731.4 340.294   12767.5 339.706   12948.1 339.706
        12984.2 339.510   13020.3 339.902   13092.6 339.216   13128.7 339.706   13164.8 339.706
        13237.0 339.118   13273.1 339.118   13417.6 339.706   13453.7 339.902   13489.8 340.000
        13526.0 340.000   13562.1 339.118   13598.2 339.118   13670.4 339.804   13706.5 339.804
        13742.7 339.706   13778.8 339.706   13887.1 339.118   13923.3 339.804   13959.4 340.000
        13995.5 339.118   14067.7 339.804   14103.8 340.098   14140.0 340.196   14176.1 340.000
        14212.2 339.314   14392.8 339.118   14465.0 339.314   14501.1 339.118   14645.6 339.608
        14681.7 339.314   14717.8 339.216   14754.0 339.118   14790.1 339.902   14826.2 340.000
        14862.3 339.902   14934.5 338.922   15187.4 339.510
    """,
    (4, 'middle', 'measurements'): """
        12.7 290.233   185.9 294.412   189.4 297.745   205.0 292.237   329.5 297.941
        465.4 300.098   608.6 301.471   757.6 302.255   901.9 302.843   1048.8 303.039
        1186.0 303.235   1332.0 303.235   1483.3 303.431   1617.4 303.725   1773.8 304.608
        1907.3 305.000   2073.1 305.588   2192.3 307.157   2352.5 307.745   2475.6 307.941
        2648.4 308.137   2774.9 308.725   2925.4 309.510   3076.2 309.314   3204.8 309.706
        3366.0 310.490   3499.4 312.255   3640.9 313.824   3795.3 314.608   3928.1 314.608
        4077.3 315.392   4219.2 317.353   4362.4 317.745   4503.9 318.529   4660.8 320.294
        4807.6 321.078   4937.5 321.863   5083.6 322.647   5227.1 323.137   5382.4 323.824
        5519.7 324.608   5667.0 325.196   5798.6 325.098   5941.5 325.784   6042.8 327.059
        6101.9 325.784   6240.5 326.569   6393.7 327.549   6522.4 327.549   6677.8 327.745
        6820.0 328.529   6963.7 328.922   7108.7 329.314   7250.6 329.706   7396.3 330.098
        7545.2 330.686   7681.9 330.882   7830.8 331.078   7969.1 331.471   8117.2 331.471
        8257.9 331.863   8405.9 332.059   8556.7 332.451   8678.4 332.647   8844.8 333.039
        8979.1 333.039   9134.2 333.333   9279.4 333.824   9416.0 333.824   9559.5 334.020
        9701.8 334.216   9848.9 334.412   9991.1 335.000   10152.6 335.784   10275.1 335.294
        10330.0 336.569   10408.1 335.490   10462.2 336.765   10609.1 336.765   10742.4 337.157
        10891.1 336.569   11045.5 336.765   11180.8 336.961   11332.4 337.353   11468.5 337.549
        11618.7 337.745   11763.4 337.745   11905.3 337.843   12045.7 338.137   12195.9 338.137
        12338.2 338.137   12483.2 338.137   12627.5 338.137   12771.1 338.137   12911.8 338.137
        13059.8 338.235   13204.1 338.235   13348.4 338.235   13486.7 338.333   13639.0 338.333
        13781.3 338.333   13926.2 338.137   14068.2 338.333   14216.6 338.333   14356.6 338.137
        14502.8 338.137   14647.1 338.137   14791.4 338.137   14928.7 337.941   15054.8 338.647
        15083.2 337.941   15219.3 338.137
    """,
    (4, 'middle', 'published_model'): """
        18.0 291.373   54.1 291.765   90.2 292.255   126.3 292.745   162.3 294.510
        198.4 295.882   234.5 296.765   270.6 297.941   306.7 299.608   342.7 300.098
        378.8 300.294   414.9 301.078   451.0 301.765   487.0 301.961   523.1 302.255
        559.2 302.745   595.3 302.941   631.3 303.039   667.4 303.137   703.5 303.333
        739.6 303.529   775.6 303.529   811.7 303.627   847.8 303.725   883.9 303.824
        920.0 303.922   956.0 303.922   992.1 303.922   1028.2 303.824   1100.3 304.216
        1136.4 304.216   1172.5 304.118   1208.6 304.216   1244.6 304.216   1280.7 304.216
        1316.8 304.216   1352.9 304.216   1389.0 304.216   1425.0 304.216   1461.1 304.216
        1497.2 304.216   1533.3 304.216   1641.5 304.216   1677.6 304.216   1713.6 304.216
        1749.7 304.216   1785.8 304.118   1857.9 304.216   1894.0 304.216   1930.1 304.118
        1966.2 304.118   2002.3 304.216   2038.3 304.412   2074.4 304.510   2110.5 304.510
        2146.6 304.608   2182.6 305.000   2218.7 305.784   2254.8 306.373   2290.9 306.471
        2326.9 306.569   2363.0 306.471   2399.1 306.373   2435.2 306.373   2471.3 306.471
        2507.3 306.765   2543.4 307.157   2579.5 307.353   2615.6 307.255   2651.6 307.157
        2687.7 307.941   2723.8 308.039   2759.9 308.039   2795.9 308.137   2832.0 308.235
        2868.1 308.333   2904.2 308.431   2940.2 308.725   2976.3 308.824   3012.4 308.922
        3048.5 309.804   3084.6 309.804   3120.6 309.804   3156.7 309.804   3192.8 310.588
        3228.9 310.686   3264.9 311.078   3301.0 311.078   3337.1 311.373   3373.2 311.569
        3409.2 311.667   3445.3 311.667   3481.4 311.569   3553.6 312.549   3589.6 312.647
        3625.7 312.843   3661.8 313.137   3697.9 313.431   3733.9 313.725   3770.0 314.020
        3806.1 314.118   3842.2 314.118   3878.2 315.000   3914.3 315.098   3950.4 315.196
        3986.5 315.392   4022.5 315.882   4058.6 316.176   4094.7 316.373   4130.8 316.569
        4166.9 316.667   4202.9 316.765   4239.0 316.961   4275.1 317.059   4311.2 317.059
        4347.2 317.647   4383.3 318.137   4419.4 318.039   4455.5 318.137   4491.5 319.118
        4527.6 319.216   4563.7 319.314   4599.8 319.510   4635.9 319.608   4671.9 319.804
        4708.0 319.804   4744.1 320.098   4780.2 320.196   4816.2 320.490   4852.3 320.490
        4888.4 320.490   4924.5 320.784   4960.5 320.784   4996.6 321.078   5032.7 321.275
        5068.8 321.471   5104.8 321.765   5140.9 322.059   5177.0 322.157   5213.1 322.157
        5249.2 323.039   5285.2 323.039   5321.3 323.039   5357.4 323.235   5429.5 323.824
        5465.6 323.922   5501.7 324.020   5537.8 324.216   5573.8 324.412   5609.9 324.510
        5646.0 324.608   5682.1 324.706   5718.2 324.608   5790.3 325.490   5826.4 325.490
        5862.5 325.490   5898.5 325.490   5970.7 326.373   6006.8 326.471   6042.8 326.373
        6078.9 326.471   6115.0 326.667   6151.1 326.765   6187.1 326.961   6223.2 327.059
        6259.3 327.255   6295.4 327.353   6331.5 327.451   6367.5 327.549   6403.6 327.549
        6475.8 327.843   6511.8 328.039   6547.9 328.039   6584.0 328.235   6620.1 328.529
        6656.1 328.725   6692.2 328.824   6728.3 328.824   6764.4 328.922   6800.5 329.706
        6836.5 329.608   6872.6 329.608   6908.7 329.706   6944.8 329.804   6980.8 330.000
        7016.9 330.000   7053.0 330.098   7089.1 330.294   7125.1 330.392   7161.2 330.490
        7197.3 330.490   7233.4 330.588   7269.4 330.686   7305.5 330.686   7341.6 331.275
        7377.7 331.275   7413.8 331.373   7449.8 331.373   7485.9 331.373   7522.0 331.667
        7558.1 331.961   7594.1 331.961   7630.2 331.961   7666.3 331.961   7702.4 331.961
        7738.4 331.961   7774.5 332.059   7810.6 332.255   7846.7 332.353   7882.8 332.353
        7918.8 332.353   7954.9 332.451   7991.0 332.647   8027.1 332.549   8063.1 332.353
        8099.2 332.353   8135.3 332.353   8171.4 332.353   8207.4 332.549   8243.5 332.647
        8279.6 332.843   8315.7 332.843   8351.7 332.941   8387.8 332.941   8423.9 332.941
        8460.0 333.137   8496.1 333.235   8532.1 333.333   8568.2 333.333   8676.4 333.333
        8712.5 333.431   8748.6 333.627   8784.7 333.627   8820.7 333.627   8892.9 334.118
        8929.0 334.020   8965.1 333.922   9001.1 334.020   9037.2 334.020   9073.3 334.118
        9109.4 334.216   9145.4 334.314   9181.5 334.314   9217.6 334.314   9253.7 334.412
        9325.8 334.804   9361.9 334.706   9398.0 334.706   9434.0 334.706   9470.1 334.706
        9506.2 334.706   9578.4 334.902   9614.4 334.902   9650.5 335.000   9686.6 335.098
        9722.7 335.098   9758.7 335.098   9794.8 335.196   9830.9 335.294   9867.0 335.294
        9903.0 335.392   9939.1 335.294   10047.4 335.294   10083.4 335.490   10119.5 335.392
        10155.6 335.392   10227.7 335.980   10263.8 335.980   10299.9 335.980   10336.0 335.980
        10372.0 335.980   10408.1 336.078   10444.2 336.078   10480.3 336.176   10516.3 336.275
        10552.4 336.373   10588.5 336.373   10624.6 336.471   10660.7 336.765   10696.7 336.667
        10732.8 336.667   10768.9 336.667   10805.0 336.667   10841.0 337.353   10877.1 337.451
        10913.2 337.451   10949.3 337.451   10985.3 337.549   11021.4 337.745   11057.5 337.843
        11093.6 337.745   11129.7 337.941   11165.7 338.039   11201.8 338.137   11237.9 338.333
        11274.0 338.431   11310.0 338.333   11382.2 338.725   11418.3 338.725   11454.3 338.725
        11490.4 338.725   11526.5 338.725   11562.6 338.824   11598.6 338.922   11634.7 338.725
        11670.8 339.314   11706.9 339.314   11743.0 338.922   11815.1 339.020   11851.2 339.118
        11887.3 339.020   11923.3 339.020   11959.4 339.020   11995.5 339.020   12067.6 339.020
        12103.7 339.216   12139.8 339.216   12175.9 339.118   12212.0 339.118   12248.0 339.608
        12284.1 339.608   12320.2 339.510   12356.3 339.412   12392.3 339.118   12464.5 339.412
        12500.6 339.412   12572.7 339.510   12608.8 339.510   12644.9 339.216   12680.9 339.412
        12717.0 339.314   12825.3 339.314   12861.3 339.314   12897.4 339.314   13005.6 339.216
        13077.8 339.706   13113.9 339.216   13149.9 339.216   13186.0 339.706   13222.1 339.608
        13258.2 339.510   13294.3 339.314   13330.3 339.314   13366.4 339.314   13402.5 339.216
        13438.6 339.216   13474.6 339.510   13510.7 339.314   13582.9 339.510   13618.9 339.706
        13655.0 339.216   13691.1 339.216   13727.2 339.216   13763.2 339.216   13799.3 339.412
        13835.4 339.608   13871.5 339.608   13979.7 339.608   14051.9 339.412   14087.9 339.412
        14124.0 339.412   14196.2 339.706   14304.4 339.314   14340.5 339.706   14376.6 339.608
        14412.6 339.510   14448.7 339.510   14484.8 339.510   14520.9 339.510   14556.9 339.608
        14593.0 339.412   14629.1 339.216   14665.2 339.706   14701.2 339.608   14737.3 339.510
        14809.5 339.314   14845.5 339.216   14881.6 339.608   14917.7 339.510   14953.8 339.412
        14989.9 339.412   15025.9 339.412   15062.0 339.412   15098.1 339.412   15134.2 339.412
        15170.2 339.706
    """,
    (4, 'middle', 'gas'): """
        90.2 332.549   126.3 338.824   162.3 343.529   198.4 345.882   234.5 342.451
        270.6 338.627   306.7 337.745   342.7 338.627   378.8 340.000   414.9 341.078
        451.0 341.373   487.0 340.686   523.1 340.392   559.2 340.000   595.3 339.804
        631.3 339.804   667.4 340.000   703.5 340.000   739.6 339.902   775.6 339.706
        811.7 339.412   847.8 339.706   883.9 339.902   920.0 340.294   956.0 340.196
        992.1 340.392   1028.2 340.294   1064.3 340.196   1100.3 340.392   1136.4 340.000
        1172.5 339.608   1208.6 339.216   1244.6 339.510   1280.7 340.000   1316.8 340.294
        1352.9 340.098   1389.0 339.804   1425.0 339.510   1461.1 339.412   1497.2 339.706
        1533.3 339.706   1569.3 339.608   1605.4 339.804   1641.5 340.098   1677.6 340.392
        1713.6 340.588   1749.7 340.490   1785.8 340.000   1821.9 339.804   1857.9 340.000
        1894.0 339.706   1930.1 339.412   1966.2 339.706   2002.3 339.706   2038.3 339.706
        2074.4 339.216   2110.5 343.333   2146.6 349.510   2182.6 354.020   2218.7 348.039
        2254.8 344.608   2290.9 336.667   2326.9 333.529   2363.0 332.353   2399.1 335.882
        2435.2 340.784   2471.3 343.333   2507.3 342.059   2543.4 337.353   2579.5 336.373
        2615.6 337.941   2651.6 339.608   2687.7 340.882   2723.8 340.686   2759.9 340.294
        2795.9 338.922   2832.0 339.020   2868.1 339.510   2904.2 340.000   2940.2 340.196
        2976.3 339.804   3012.4 339.412   3048.5 339.216   3084.6 339.314   3120.6 339.118
        3156.7 338.922   3192.8 339.118   3228.9 339.510   3264.9 339.510   3301.0 339.314
        3337.1 339.216   3373.2 339.412   3409.2 339.216   3445.3 339.118   3481.4 339.020
        3517.5 339.412   3553.6 339.412   3589.6 338.627   3625.7 338.529   3661.8 339.118
        3697.9 339.608   3733.9 339.608   3770.0 339.314   3806.1 339.118   3842.2 338.922
        3878.2 339.216   3914.3 339.510   3950.4 339.314   3986.5 339.216   4022.5 339.314
        4058.6 339.804   4094.7 340.196   4130.8 339.902   4166.9 339.412   4202.9 338.922
        4239.0 338.922   4275.1 339.118   4311.2 339.020   4347.2 338.824   4383.3 339.118
        4419.4 339.314   4455.5 339.216   4491.5 339.020   4527.6 339.020   4563.7 339.118
        4599.8 339.020   4635.9 338.824   4671.9 338.824   4708.0 339.020   4744.1 339.216
        4780.2 339.510   4816.2 339.608   4852.3 339.412   4888.4 339.412   4924.5 339.510
        4960.5 339.608   4996.6 339.608   5032.7 339.412   5068.8 339.216   5104.8 339.118
        5140.9 339.314   5177.0 339.510   5213.1 339.902   5249.2 340.000   5285.2 340.098
        5321.3 339.608   5357.4 339.216   5393.5 339.216   5429.5 339.608   5465.6 340.098
        5501.7 339.804   5537.8 339.412   5573.8 339.608   5609.9 339.608   5646.0 339.412
        5682.1 339.608   5718.2 339.804   5754.2 339.608   5790.3 339.608   5826.4 339.314
        5862.5 339.216   5898.5 339.216   5934.6 339.216   5970.7 339.412   6006.8 339.510
        6042.8 339.608   6078.9 339.902   6115.0 339.902   6151.1 339.510   6187.1 339.706
        6223.2 339.902   6259.3 339.608   6295.4 339.314   6331.5 339.216   6367.5 339.510
        6403.6 339.902   6439.7 340.098   6475.8 339.804   6511.8 339.412   6547.9 339.314
        6584.0 339.608   6620.1 339.902   6656.1 339.902   6692.2 339.412   6728.3 339.510
        6764.4 340.098   6800.5 340.490   6836.5 340.392   6872.6 340.000   6908.7 339.706
        6944.8 339.314   6980.8 339.118   7016.9 339.216   7053.0 339.510   7089.1 340.098
        7125.1 339.804   7161.2 339.706   7197.3 340.196   7233.4 340.294   7269.4 340.098
        7305.5 339.804   7341.6 340.000   7377.7 339.902   7413.8 339.608   7449.8 339.902
        7485.9 340.196   7522.0 340.392   7558.1 340.196   7594.1 339.412   7630.2 339.412
        7666.3 339.608   7702.4 339.412   7738.4 339.412   7774.5 339.412   7810.6 339.314
        7846.7 339.412   7882.8 339.412   7918.8 339.412   7954.9 339.412   7991.0 339.608
        8027.1 339.608   8063.1 339.314   8099.2 339.118   8135.3 339.118   8171.4 339.216
        8207.4 339.216   8243.5 338.824   8279.6 338.627   8315.7 339.020   8351.7 339.412
        8387.8 339.412   8423.9 339.608   8460.0 339.608   8496.1 339.608   8532.1 339.706
        8568.2 340.000   8604.3 339.804   8640.4 339.412   8676.4 339.608   8712.5 339.706
        8748.6 339.706   8784.7 339.706   8820.7 339.706   8856.8 339.706   8892.9 339.608
        8929.0 339.314   8965.1 339.118   9001.1 339.118   9037.2 339.314   9073.3 339.804
        9109.4 339.804   9145.4 339.510   9181.5 339.412   9217.6 339.412   9253.7 339.216
        9289.7 339.216   9325.8 339.510   9361.9 339.608   9398.0 339.706   9434.0 339.706
        9470.1 339.608   9506.2 339.510   9542.3 339.216   9578.4 339.216   9614.4 339.314
        9650.5 340.000   9686.6 340.000   9722.7 339.804   9758.7 340.000   9794.8 340.196
        9830.9 340.196   9867.0 339.608   9903.0 339.412   9939.1 339.804   9975.2 339.902
        10011.3 339.804   10047.4 339.608   10083.4 339.412   10119.5 339.412   10155.6 339.412
        10191.7 339.412   10227.7 339.216   10263.8 339.118   10299.9 339.216   10336.0 339.412
        10372.0 339.412   10408.1 339.412   10444.2 339.608   10480.3 339.706   10516.3 339.706
        10552.4 339.804   10588.5 339.804   10624.6 340.000   10660.7 339.510   10696.7 339.020
        10732.8 338.922   10768.9 339.216   10805.0 339.706   10841.0 340.000   10877.1 339.706
        10913.2 339.706   10949.3 339.902   10985.3 340.294   11021.4 340.588   11057.5 340.392
        11093.6 339.902   11129.7 339.510   11165.7 340.000   11201.8 340.098   11237.9 340.098
        11274.0 340.000   11310.0 339.804   11346.1 339.608   11382.2 339.510   11418.3 340.000
        11454.3 340.294   11490.4 340.392   11526.5 340.392   11562.6 340.294   11598.6 339.902
        11634.7 339.608   11670.8 338.922   11706.9 338.824   11743.0 339.510   11779.0 339.510
        11815.1 339.608   11851.2 339.608   11887.3 339.608   11923.3 339.510   11959.4 339.510
        11995.5 339.510   12031.6 339.412   12067.6 339.412   12175.9 339.706   12248.0 339.118
        12284.1 339.118   12392.3 340.294   12428.4 339.902   12464.5 338.922   12500.6 339.020
        12536.6 339.118   12572.7 338.922   12608.8 338.922   12644.9 340.000   12680.9 340.392
        12717.0 340.294   12753.1 339.706   12789.2 339.608   12933.5 339.216   12969.6 339.706
        13005.6 339.902   13077.8 339.314   13113.9 339.706   13149.9 339.706   13222.1 339.118
        13258.2 339.118   13294.3 339.706   13402.5 339.706   13438.6 339.902   13474.6 340.000
        13510.7 339.902   13546.8 339.118   13582.9 339.118   13655.0 339.706   13691.1 339.804
        13727.2 339.706   13763.2 339.706   13871.5 339.118   13907.6 339.804   13943.6 339.902
        13979.7 339.118   14015.8 339.412   14051.9 339.804   14087.9 340.098   14124.0 340.196
        14160.1 340.000   14196.2 339.216   14268.3 339.706   14304.4 339.706   14376.6 339.118
        14412.6 339.314   14448.7 339.314   14629.1 339.608   14665.2 339.314   14701.2 339.216
        14737.3 339.118   14773.4 339.706   14809.5 340.000   14845.5 339.902   14917.7 338.922
        14953.8 338.824   14989.9 338.529   15134.2 338.922   15170.2 338.922
    """,
    (4, 'rate_time', 'measurements'): """
        0.0 0.01275   0.0 0.03305   42.3 0.01989   42.3 0.01611   56.4 0.02353
        70.5 0.01807   84.7 0.02899   98.8 0.02157   117.6 0.00719   127.0 0.02563
        155.2 0.03305   183.4 0.03459   183.4 0.03137   211.6 0.03922   211.6 0.03585
        268.1 0.04804   268.1 0.03782   324.5 0.04482   324.5 0.04118   338.6 0.05112
        451.5 0.04986   493.8 0.04846   522.0 0.05322   550.2 0.05434   606.7 0.04272
        649.0 0.05868   663.1 0.05770   733.6 0.06527   747.7 0.05994   747.7 0.05630
        835.5 0.04709   917.0 0.07675   917.0 0.06437   917.0 0.05210   917.0 0.03782
        973.5 0.06835   1020.5 0.06116   1044.0 0.05042   1114.6 0.06471   1156.9 0.07017
        1171.0 0.07171   1171.0 0.04412   1227.4 0.06807   1227.4 0.05210   1227.4 0.05070
        1255.6 0.04762   1255.6 0.04566   1312.1 0.07591   1335.6 0.06545   1359.1 0.05275
        1368.5 0.05910   1368.5 0.05686   1368.5 0.04510   1382.6 0.06148   1396.7 0.03165
        1424.9 0.04538   1453.2 0.06667   1453.2 0.05686   1453.2 0.04986   1467.3 0.05322
        1509.6 0.07171   1509.6 0.06387   1509.6 0.04258   1537.8 0.05756   1566.0 0.06919
        1566.0 0.04790   1580.1 0.06639   1650.7 0.07927   1650.7 0.04650   1664.8 0.04370
        1707.1 0.05966   1707.1 0.05126   1707.1 0.04930   1763.5 0.06303   1791.8 0.05322
        1791.8 0.04846   1848.2 0.08459   1848.2 0.07017   1857.6 0.03277   1890.5 0.04510
        1904.6 0.07451   1904.6 0.06779   1904.6 0.03193   1904.6 0.02395   1932.8 0.07157
        1932.8 0.06190   1932.8 0.05910   1932.8 0.02507   1989.3 0.04566   1989.3 0.03445
        2003.4 0.04258   2017.5 0.05294   2045.7 0.09132   2045.7 0.08207   2045.7 0.05070
        2045.7 0.03978   2045.7 0.00980   2130.4 0.05616   2130.4 0.04216   2144.5 0.03922
        2186.8 0.08375   2186.8 0.05952   2186.8 0.05756   2186.8 0.04510   2186.8 0.03487
        2243.2 0.07255   2243.2 0.06373   2243.2 0.03165   2285.6 0.06527   2285.6 0.04650
        2327.9 0.03950   2327.9 0.03739   2342.0 0.03333   2384.3 0.06232   2384.3 0.05322
        2384.3 0.04062   2440.7 0.06106   2440.7 0.05406   2440.7 0.03193   2483.1 0.02661
        2497.2 0.05042   2525.4 0.05910   2525.4 0.05182   2525.4 0.03445   2553.6 0.04454
        2553.6 0.04108   2610.0 0.04342   2666.5 0.05504   2666.5 0.05364   2666.5 0.03922
        2666.5 0.02717   2694.7 0.04902   2722.9 0.03305   2779.3 0.07451   2779.3 0.05322
        2779.3 0.04510   2779.3 0.04118   2779.3 0.03782   2807.6 0.01989   2835.8 0.04678
        2835.8 0.03978   2878.1 0.04426   2976.9 0.04678   2991.0 0.03641   3005.1 0.04902
        3005.1 0.03529   3005.1 0.03165   3117.9 0.04930   3117.9 0.04230   3174.4 0.04342
        3202.6 0.03473   3287.2 0.04874   3334.3 0.03156   3343.7 0.03305   3357.8 0.02521
        3400.1 0.05434   3400.1 0.04566   3456.5 0.05126   3456.5 0.01989   3456.5 0.01457
        3498.9 0.02969   3513.0 0.03277   3541.2 0.01961   3555.3 0.02591   3569.4 0.03782
        3597.6 0.04146   3597.6 0.03053   3597.6 0.01933   3625.8 0.03707   3654.1 0.02661
        3738.7 0.03641   3795.1 0.03557   3851.6 0.03305   3913.7 0.04095   3917.4 0.02670
        3964.4 0.03081   3992.7 0.02269   4020.9 0.03529   4049.1 0.04930   4049.1 0.00980
        4077.3 0.02241   4105.5 0.03389   4133.7 0.03880   4190.2 0.01905   4212.8 0.03020
        4246.6 0.03333   4274.8 0.03725   4274.8 0.01317   4280.5 0.02398   4331.3 0.03585
        4331.3 0.01933   4387.7 0.04846   4387.7 0.00840   4415.9 0.04398   4415.9 0.02101
        4458.2 0.02801   4514.7 0.01779   4528.8 0.04566   4528.8 0.03487   4528.8 0.02325
        4528.8 0.00588   4571.1 0.01036   4594.6 0.02073   4599.3 0.03298   4669.9 0.01317
        4698.1 0.02717   4754.5 0.00980   4867.4 0.01877   4867.4 0.01611   4909.7 0.01527
        4923.8 0.03165   4923.8 0.01317   5008.5 0.03053   5008.5 0.00700   5046.1 0.02362
        5064.9 0.02801   5102.5 0.00831   5121.3 0.02577   5149.5 0.02899   5149.5 0.00448
        5177.8 0.02241   5234.2 0.02605   5262.4 0.01036   5271.8 0.01690   5276.5 0.01317
        5347.1 0.02381   5347.1 0.01653   5375.3 0.02717   5403.5 0.01359   5431.7 0.01569
        5445.8 0.04216   5459.9 0.02063   5488.1 0.00112   5544.6 0.00392   5572.8 0.01541
        5601.0 0.01078   5629.2 0.01289   5685.7 0.01905   5713.9 0.01289   5742.1 0.02381
        5798.5 0.01877   5883.2 0.00980   5911.4 0.01737   5939.6 0.03151   5939.6 0.02073
        5953.7 0.00252   5967.8 0.00840   5981.9 0.02815   6024.3 0.02437   6024.3 0.01298
        6066.6 0.00728   6165.3 0.02409   6221.8 0.01008   6221.8 0.00308   6250.0 0.02297
        6278.2 0.01933   6278.2 0.01653   6334.7 0.02325   6334.7 0.01625   6362.9 0.00896
        6362.9 0.00112   6419.3 0.02997   6461.6 0.01120   6475.7 0.01597   6518.1 0.02661
        6518.1 0.00385   6616.8 0.00980   6616.8 0.00868   6673.3 0.03165   6757.9 0.00406
        6814.3 0.01989   6828.4 0.01667   6842.6 0.01232   6870.8 0.00728   6899.0 0.02521
        7049.5 0.02092   7124.7 0.00364   7152.9 0.01317   7209.4 0.00126   7350.5 0.02129
        7350.5 0.00336   7435.1 0.01905   7435.1 0.01653   7491.5 0.00476   7519.8 0.01092
        7604.4 0.00448   7618.5 0.00700   7632.6 0.01989   7632.6 0.01513   7660.8 0.01092
        7689.1 0.01793   7745.5 0.00476   7773.7 0.00266   7830.1 0.01092   7886.6 0.01751
        7886.6 0.00028   7914.8 0.01681   7914.8 0.00448   7999.4 0.01345   8027.7 0.02101
        8084.1 0.00252   8116.3 0.00556   8211.1 0.00980   8211.1 0.01317   8309.8 0.00980
        8366.3 0.01317   8366.3 0.00392   8465.0 0.01513   8465.0 0.00952   8592.0 0.01457
        8648.4 0.00252   8704.9 0.00028   8733.1 0.01120   8761.3 0.01653   8817.7 0.01261
        8845.9 0.00028   8874.2 0.00280   8902.4 0.00448   8958.8 0.00224   9001.1 0.01597
        9184.5 0.00868   9241.0 0.00336   9241.0 0.00028   9382.1 0.01373   9382.1 0.01176
        9382.1 0.00252   9438.5 0.01064   9494.9 0.00224   9509.0 0.01022   9551.4 0.00756
        9579.6 0.00196   9636.0 0.01092   9664.2 0.00168   9720.7 0.01232   9890.0 0.00588
        9946.4 0.00196   9974.6 0.00980   10002.8 0.00574   10172.1 0.01064   10186.2 0.00224
        10228.6 0.00560   10242.7 0.00728   10256.8 0.00980   10355.5 0.00826   10397.9 0.00140
        10524.8 0.00112   10538.9 0.00532   10595.4 0.00798   10651.8 0.01232   10665.9 0.00140
        10680.0 0.00476   10849.3 0.00028   10877.5 0.00476   11004.5 0.00000   11046.8 0.01597
        11075.1 0.00448   11314.9 0.00000   11385.4 0.00840   11526.5 0.00924   11554.7 0.00542
        11724.0 0.00812   11822.8 0.00280   11836.9 0.00840   12195.7 0.00200   12231.9 0.00560
        12260.2 0.00476   12358.9 0.00840
    """,
    (4, 'rate_time', 'published_model'): """
        14.1 0.01303   42.3 0.01275   70.5 0.01218   98.8 0.01246   127.0 0.01401
        155.2 0.01583   183.4 0.01765   211.6 0.02157   239.8 0.02395   268.1 0.02731
        296.3 0.03025   324.5 0.03305   352.7 0.03571   380.9 0.03796   409.1 0.03936
        437.4 0.04090   465.6 0.04244   493.8 0.04370   522.0 0.04510   550.2 0.04580
        578.4 0.04692   606.7 0.04818   634.9 0.04902   663.1 0.04986   691.3 0.05056
        719.5 0.05112   747.7 0.05154   776.0 0.05182   804.2 0.05252   832.4 0.05280
        860.6 0.05322   888.8 0.05350   917.0 0.05364   945.3 0.05364   973.5 0.05378
        1001.7 0.05406   1029.9 0.05434   1058.1 0.05462   1086.3 0.05490   1114.6 0.05490
        1142.8 0.05490   1171.0 0.05504   1199.2 0.05490   1227.4 0.05490   1255.6 0.05518
        1283.9 0.05518   1312.1 0.05504   1340.3 0.05504   1368.5 0.05504   1396.7 0.05504
        1424.9 0.05490   1453.2 0.05490   1481.4 0.05490   1509.6 0.05504   1537.8 0.05518
        1566.0 0.05518   1594.2 0.05518   1622.5 0.05518   1650.7 0.05518   1678.9 0.05518
        1707.1 0.05532   1735.3 0.05532   1763.5 0.05546   1791.8 0.05546   1820.0 0.05518
        1848.2 0.05504   1876.4 0.05476   1904.6 0.05476   1932.8 0.05476   1961.1 0.05476
        1989.3 0.05462   2017.5 0.05448   2045.7 0.05420   2073.9 0.05364   2102.1 0.05336
        2130.4 0.05322   2158.6 0.05252   2186.8 0.05210   2215.0 0.05168   2243.2 0.05140
        2271.4 0.05084   2299.7 0.05042   2327.9 0.04986   2356.1 0.04944   2384.3 0.04902
        2412.5 0.04860   2440.7 0.04818   2469.0 0.04776   2497.2 0.04734   2525.4 0.04692
        2553.6 0.04650   2581.8 0.04608   2610.0 0.04552   2638.3 0.04524   2666.5 0.04496
        2694.7 0.04440   2722.9 0.04370   2751.1 0.04356   2779.3 0.04328   2807.6 0.04272
        2835.8 0.04216   2864.0 0.04188   2892.2 0.04146   2920.4 0.04118   2948.6 0.04076
        2976.9 0.04034   3005.1 0.04006   3033.3 0.03950   3061.5 0.03908   3089.7 0.03866
        3117.9 0.03838   3146.2 0.03796   3174.4 0.03768   3202.6 0.03739   3230.8 0.03711
        3259.0 0.03683   3287.2 0.03655   3315.5 0.03627   3343.7 0.03585   3371.9 0.03543
        3400.1 0.03515   3428.3 0.03473   3456.5 0.03445   3484.8 0.03417   3513.0 0.03403
        3541.2 0.03375   3569.4 0.03361   3597.6 0.03333   3625.8 0.03305   3654.1 0.03291
        3682.3 0.03249   3710.5 0.03221   3738.7 0.03179   3766.9 0.03137   3795.1 0.03109
        3823.4 0.03081   3851.6 0.03053   3879.8 0.03025   3908.0 0.02997   3936.2 0.02969
        3964.4 0.02941   3992.7 0.02927   4020.9 0.02913   4049.1 0.02899   4077.3 0.02871
        4105.5 0.02843   4133.7 0.02815   4162.0 0.02787   4190.2 0.02759   4218.4 0.02731
        4246.6 0.02703   4274.8 0.02675   4303.0 0.02647   4331.3 0.02619   4359.5 0.02591
        4387.7 0.02563   4415.9 0.02535   4444.1 0.02507   4472.3 0.02493   4500.6 0.02465
        4528.8 0.02451   4557.0 0.02423   4585.2 0.02409   4613.4 0.02395   4641.6 0.02367
        4669.9 0.02339   4698.1 0.02311   4726.3 0.02283   4754.5 0.02283   4782.7 0.02255
        4810.9 0.02241   4839.2 0.02213   4867.4 0.02185   4895.6 0.02157   4923.8 0.02143
        4952.0 0.02143   4980.2 0.02115   5008.5 0.02101   5036.7 0.02073   5064.9 0.02045
        5093.1 0.02017   5121.3 0.01989   5149.5 0.01961   5177.8 0.01947   5206.0 0.01947
        5234.2 0.01933   5262.4 0.01919   5290.6 0.01891   5318.8 0.01891   5347.1 0.01863
        5375.3 0.01863   5403.5 0.01835   5431.7 0.01821   5459.9 0.01807   5488.1 0.01807
        5516.4 0.01779   5544.6 0.01765   5572.8 0.01737   5601.0 0.01723   5629.2 0.01695
        5657.4 0.01681   5685.7 0.01653   5713.9 0.01639   5742.1 0.01611   5770.3 0.01611
        5798.5 0.01583   5826.7 0.01569   5855.0 0.01555   5883.2 0.01541   5911.4 0.01541
        5939.6 0.01513   5967.8 0.01485   5996.0 0.01471   6024.3 0.01457   6052.5 0.01443
        6080.7 0.01415   6108.9 0.01415   6137.1 0.01401   6165.3 0.01387   6193.6 0.01373
        6221.8 0.01359   6250.0 0.01345   6278.2 0.01317   6306.4 0.01303   6334.7 0.01289
        6362.9 0.01289   6391.1 0.01275   6419.3 0.01261   6447.5 0.01246   6475.7 0.01232
        6504.0 0.01218   6532.2 0.01204   6560.4 0.01190   6588.6 0.01176   6616.8 0.01162
        6645.0 0.01148   6673.3 0.01134   6701.5 0.01120   6729.7 0.01106   6757.9 0.01078
        6786.1 0.01078   6814.3 0.01078   6842.6 0.01078   6870.8 0.01064   6899.0 0.01050
        6927.2 0.01036   6955.4 0.01022   6983.6 0.01008   7011.9 0.00994   7040.1 0.00980
        7068.3 0.00980   7096.5 0.00966   7124.7 0.00966   7152.9 0.00966   7181.2 0.00952
        7209.4 0.00938   7237.6 0.00938   7265.8 0.00910   7294.0 0.00910   7322.2 0.00882
        7350.5 0.00882   7378.7 0.00882   7406.9 0.00868   7435.1 0.00840   7463.3 0.00826
        7491.5 0.00826   7519.8 0.00826   7548.0 0.00826   7576.2 0.00840   7604.4 0.00840
        7632.6 0.00840   7660.8 0.00826   7689.1 0.00826   7717.3 0.00812   7745.5 0.00798
        7773.7 0.00784   7801.9 0.00784   7830.1 0.00784   7858.4 0.00784   7886.6 0.00784
        7914.8 0.00784   7943.0 0.00784   7971.2 0.00784   7999.4 0.00784   8027.7 0.00770
        8055.9 0.00770   8084.1 0.00742   8112.3 0.00742   8140.5 0.00742   8168.7 0.00742
        8197.0 0.00742   8225.2 0.00742   8253.4 0.00742   8281.6 0.00728   8309.8 0.00714
        8338.0 0.00686   8366.3 0.00686   8394.5 0.00686   8422.7 0.00686   8450.9 0.00686
        8479.1 0.00686   8507.3 0.00686   8535.6 0.00672   8563.8 0.00644   8592.0 0.00630
        8620.2 0.00630   8648.4 0.00630   8676.6 0.00630   8704.9 0.00644   8733.1 0.00644
        8761.3 0.00644   8789.5 0.00630   8817.7 0.00630   8845.9 0.00616   8874.2 0.00602
        8902.4 0.00588   8930.6 0.00602   8958.8 0.00602   8987.0 0.00602   9015.2 0.00602
        9043.5 0.00602   9071.7 0.00602   9099.9 0.00588   9128.1 0.00574   9156.3 0.00546
        9184.5 0.00560   9212.8 0.00560   9241.0 0.00560   9269.2 0.00560   9297.4 0.00546
        9325.6 0.00546   9353.8 0.00532   9382.1 0.00518   9410.3 0.00504   9438.5 0.00490
        9466.7 0.00490   9494.9 0.00490   9523.1 0.00490   9551.4 0.00490   9579.6 0.00490
        9607.8 0.00476   9636.0 0.00462   9664.2 0.00448   9692.4 0.00448   9720.7 0.00448
        9748.9 0.00448   9777.1 0.00448   9805.3 0.00448   9833.5 0.00434   9861.7 0.00420
        9890.0 0.00406   9918.2 0.00392   9946.4 0.00392   9974.6 0.00392   10002.8 0.00392
        10031.0 0.00392   10059.3 0.00392   10087.5 0.00378   10115.7 0.00364   10143.9 0.00350
        10172.1 0.00350   10200.3 0.00350   10228.6 0.00350   10256.8 0.00350   10285.0 0.00336
        10313.2 0.00322   10341.4 0.00308   10369.6 0.00308   10397.9 0.00308   10426.1 0.00308
        10454.3 0.00308   10482.5 0.00308   10510.7 0.00294   10538.9 0.00280   10567.2 0.00266
        10595.4 0.00266   10623.6 0.00252   10651.8 0.00266   10680.0 0.00266   10708.2 0.00266
        10736.5 0.00266   10764.7 0.00238   10792.9 0.00224   10821.1 0.00210   10849.3 0.00210
        10877.5 0.00210   10905.8 0.00196   10934.0 0.00182   10962.2 0.00168   10990.4 0.00168
        11018.6 0.00154   11046.8 0.00154   11075.1 0.00126   11103.3 0.00126   11131.5 0.00098
        11159.7 0.00098   11187.9 0.00070   11216.1 0.00056   11244.4 0.00014   11272.6 0.00014
        11300.8 0.00014   11329.0 0.00014   11357.2 0.00014   11385.4 0.00014   11413.7 0.00014
        11441.9 0.00014   11470.1 0.00014   11498.3 0.00014   11526.5 0.00014   11554.7 0.00014
        11583.0 0.00014   11611.2 0.00014   11639.4 0.00014   11667.6 0.00014   11695.8 0.00014
        11724.0 0.00014   11752.3 0.00014   11780.5 0.00014   11808.7 0.00014   11836.9 0.00014
        11865.1 0.00014   11893.3 0.00014   11921.6 0.00014   11949.8 0.00014   11978.0 0.00014
        12006.2 0.00014   12034.4 0.00014   12062.6 0.00014   12090.9 0.00014   12119.1 0.00014
        12147.3 0.00014   12175.5 0.00014   12203.7 0.00014   12231.9 0.00014   12260.2 0.00014
        12288.4 0.00014   12316.6 0.00014   12344.8 0.00028
    """,
    (4, 'rate_moisture', 'measurements'): """
        0.00 0.00560   0.00 0.00182   0.00 0.01597   0.91 0.00644   5.78 0.00168
        5.78 0.00084   6.39 0.01008   7.31 0.00266   7.81 0.01606   9.74 0.01513
        10.05 0.01345   13.09 0.00392   13.70 0.02101   14.61 0.00014   14.92 0.00420
        17.35 0.01653   19.18 0.01947   19.79 0.01373   20.39 0.00336   21.61 0.02101
        22.22 0.00112   25.26 0.02521   25.87 0.01989   25.87 0.00784   27.70 0.00868
        28.31 0.03165   28.31 0.01597   28.31 0.00420   29.83 0.02661   31.35 0.02997
        31.35 0.00112   33.18 0.02353   33.18 0.02297   33.79 0.01933   34.40 0.01008
        34.70 0.00308   36.22 0.00728   36.83 0.02437   36.83 0.01317   37.64 0.02820
        38.05 0.02073   38.35 0.00252   38.66 0.03165   39.88 0.01793   39.88 0.00980
        41.40 0.01933   41.70 0.02381   43.53 0.01317   44.95 0.00401   45.96 0.01429
        45.96 0.00112   46.27 0.01527   46.57 0.02073   47.18 0.04216   49.01 0.02381
        49.62 0.01681   50.23 0.01036   50.83 0.01317   51.44 0.02717   51.44 0.02241
        52.66 0.00448   54.49 0.00826   55.10 0.02507   55.10 0.02353   55.70 0.00700
        56.31 0.03053   56.62 0.01919   57.53 0.01779   57.53 0.01317   58.14 0.03165
        58.75 0.01555   59.97 0.01989   60.57 0.00980   61.18 0.02185   61.79 0.01793
        63.01 0.02689   63.31 0.01317   64.23 0.02040   65.45 0.03287   66.05 0.03487
        66.05 0.01765   66.05 0.01036   66.66 0.02773   66.66 0.02325   67.27 0.04566
        67.27 0.00588   67.88 0.01793   68.49 0.02353   69.10 0.04398   69.10 0.02801
        70.32 0.02087   70.32 0.00840   71.33 0.01951   71.53 0.04846   72.14 0.03585
        72.14 0.02241   73.36 0.03725   73.36 0.03333   73.36 0.02409   73.36 0.01317
        74.58 0.02913   75.49 0.03053   76.40 0.03880   77.01 0.01919   78.23 0.03403
        78.84 0.03501   79.45 0.03557   80.06 0.02241   80.67 0.04930   80.67 0.00980
        81.27 0.02633   81.88 0.02269   83.10 0.02689   83.40 0.03081   83.51 0.04099
        84.93 0.03305   86.75 0.03725   86.75 0.02633   87.97 0.03529   88.58 0.03221
        90.41 0.04118   91.01 0.02997   91.32 0.04202   92.23 0.02661   92.84 0.03978
        92.84 0.03053   93.45 0.01933   95.28 0.02577   95.89 0.04202   95.89 0.03725
        96.19 0.02983   97.71 0.04118   98.32 0.03305   98.62 0.05126   98.62 0.01989
        99.54 0.01457   100.76 0.04846   100.76 0.04566   101.77 0.05425   101.97 0.02521
        103.80 0.03179   104.10 0.04930   104.10 0.04370   105.02 0.03922   105.63 0.03782
        106.84 0.04790   106.84 0.04398   108.06 0.03473   109.28 0.04258   109.89 0.04650
        110.50 0.04048   112.32 0.04930   112.32 0.03501   113.54 0.04426   114.15 0.04538
        114.15 0.04258   115.37 0.04566   115.98 0.04090   116.28 0.03641   116.58 0.04790
        116.58 0.03151   118.41 0.04678   118.41 0.04216   118.41 0.03501   119.02 0.04930
        120.85 0.04678   121.76 0.04398   122.67 0.03978   122.98 0.04650   123.59 0.04286
        124.80 0.01989   125.72 0.07451   125.72 0.04398   125.72 0.04090   125.72 0.03782
        126.93 0.05322   128.15 0.03305   128.76 0.04832   128.76 0.04510   129.06 0.04986
        130.59 0.05518   131.20 0.02717   132.41 0.05322   132.41 0.03922   133.93 0.04342
        134.24 0.04930   134.24 0.04650   135.66 0.04108   136.67 0.05910   137.28 0.04958
        138.50 0.05182   138.50 0.03445   138.50 0.02661   139.11 0.05056   139.72 0.04818
        140.33 0.06106   140.33 0.05910   142.76 0.05420   142.76 0.03207   143.98 0.03333
        144.28 0.05322   144.28 0.04048   145.81 0.06246   146.41 0.03950   146.72 0.05028
        147.63 0.06527   148.04 0.03735   148.85 0.05280   148.85 0.04650   148.85 0.03333
        150.07 0.05154   150.07 0.03165   151.29 0.06359   151.89 0.07255   153.11 0.08375
        153.11 0.04510   154.33 0.05966   154.33 0.03501   155.24 0.05756   155.24 0.04216
        156.16 0.03922   156.36 0.05612   157.37 0.05322   158.59 0.05350   158.90 0.04972
        160.42 0.08221   160.42 0.05462   160.42 0.00980   161.63 0.09132   161.63 0.03978
        162.85 0.05126   162.85 0.04650   163.46 0.03445   164.07 0.04258   164.48 0.04556
        164.68 0.04986   165.90 0.06190   165.90 0.05910   165.90 0.02521   167.11 0.07171
        167.11 0.02381   167.72 0.07451   168.94 0.06779   169.55 0.04510   169.85 0.03235
        170.16 0.07003   171.38 0.06387   171.98 0.08459   173.20 0.05322   174.42 0.06331
        174.42 0.04846   175.33 0.06246   177.46 0.05966   178.07 0.05070   178.38 0.04370
        178.68 0.06246   179.29 0.04930   181.42 0.06331   181.72 0.07927   182.64 0.04650
        183.55 0.06639   183.55 0.04370   185.26 0.05737   185.38 0.05406   186.60 0.06919
        186.60 0.04790   187.81 0.05397   189.03 0.05798   189.03 0.04258   190.05 0.07162
        190.86 0.06387   191.16 0.05322   191.67 0.05640   192.07 0.04986   193.29 0.04566
        194.21 0.06653   194.21 0.05322   195.12 0.05602   196.03 0.04510   196.34 0.03151
        196.79 0.06148   197.25 0.05280   198.16 0.06499   199.38 0.06527   199.38 0.05910
        200.60 0.07591   200.60 0.04790   201.21 0.05714   202.42 0.06485   203.64 0.06681
        203.64 0.05042   204.86 0.04650   205.47 0.06947   205.47 0.04566   205.67 0.06853
        206.69 0.05182   207.90 0.04790   207.90 0.04398   209.73 0.05322   210.64 0.07157
        212.16 0.07017   213.69 0.06471   213.69 0.06106   214.30 0.05042   214.60 0.05602
        215.82 0.06134   217.03 0.05042   218.25 0.06050   218.86 0.05714   219.47 0.04706
        220.69 0.06387   220.99 0.05840   221.30 0.06821   222.51 0.07703   222.51 0.03782
        223.73 0.05238   225.56 0.06471   225.56 0.05658   226.47 0.05266   226.78 0.04706
        228.48 0.06067   229.82 0.05182   231.04 0.05784   231.65 0.05882   232.86 0.05616
        234.08 0.06527   234.08 0.05490   235.91 0.04748   236.21 0.05910   237.13 0.06190
        238.34 0.06050   238.34 0.05630   238.95 0.04958   240.17 0.05742   240.47 0.05280
        241.39 0.05952   242.60 0.04258   242.81 0.04818   243.52 0.05714   245.16 0.05440
        245.95 0.04972   246.26 0.04524   247.47 0.05910   247.47 0.05322   247.68 0.04220
        248.69 0.05294   250.82 0.04020   251.13 0.04566   251.33 0.05033   252.95 0.05322
        253.56 0.03782   254.17 0.05126   254.17 0.04706   254.78 0.04510   255.24 0.04790
        255.39 0.03305   256.00 0.04398   256.00 0.01232   257.22 0.04846   258.13 0.03950
        258.43 0.02395   258.74 0.04804   259.04 0.03641   259.91 0.03525   260.26 0.03922
        260.26 0.01317   261.48 0.02997   261.48 0.00714   262.29 0.02586   262.69 0.03305
        262.69 0.02493   263.30 0.02857   263.30 0.02367   263.30 0.01849   263.91 0.02269
        263.91 0.01989
    """,
    (4, 'rate_moisture', 'published_model'): """
        0.30 0.00182   0.91 0.00308   1.52 0.00336   2.13 0.00364   2.74 0.00392
        3.35 0.00420   3.96 0.00448   4.57 0.00476   5.17 0.00504   5.78 0.00532
        6.39 0.00560   7.00 0.00574   7.61 0.00602   8.22 0.00602   8.83 0.00616
        9.44 0.00644   10.05 0.00672   10.65 0.00686   11.26 0.00686   11.87 0.00714
        12.48 0.00742   13.09 0.00742   13.70 0.00756   14.31 0.00770   14.92 0.00784
        15.52 0.00784   16.13 0.00784   16.74 0.00798   17.35 0.00812   17.96 0.00826
        18.57 0.00826   19.18 0.00840   19.79 0.00868   20.39 0.00896   21.00 0.00924
        21.61 0.00952   22.22 0.00966   22.83 0.00994   23.44 0.01008   24.05 0.01036
        24.66 0.01064   25.26 0.01092   25.87 0.01106   26.48 0.01120   27.09 0.01134
        27.70 0.01162   28.31 0.01176   28.92 0.01204   29.53 0.01232   30.14 0.01261
        30.74 0.01289   31.35 0.01303   31.96 0.01331   32.57 0.01331   33.18 0.01345
        33.79 0.01373   34.40 0.01401   35.01 0.01429   35.61 0.01443   36.22 0.01471
        36.83 0.01471   37.44 0.01485   38.05 0.01513   38.66 0.01541   39.27 0.01569
        39.88 0.01597   40.48 0.01611   41.09 0.01625   41.70 0.01653   42.31 0.01681
        42.92 0.01709   43.53 0.01737   44.14 0.01765   44.75 0.01779   45.36 0.01807
        45.96 0.01807   46.57 0.01821   47.18 0.01849   47.79 0.01877   48.40 0.01891
        49.01 0.01891   49.62 0.01919   50.23 0.01933   50.83 0.01947   51.44 0.01961
        52.05 0.01989   52.66 0.02017   53.27 0.02045   53.88 0.02073   54.49 0.02101
        55.10 0.02115   55.70 0.02143   56.31 0.02143   56.92 0.02157   57.53 0.02185
        58.14 0.02199   58.75 0.02241   59.36 0.02255   59.97 0.02283   60.57 0.02283
        61.18 0.02283   61.79 0.02283   62.40 0.02325   63.01 0.02353   63.62 0.02381
        64.23 0.02409   64.84 0.02409   65.45 0.02423   66.05 0.02437   66.66 0.02451
        67.27 0.02465   67.88 0.02479   68.49 0.02493   69.10 0.02521   69.71 0.02549
        70.32 0.02563   70.92 0.02591   71.53 0.02605   72.14 0.02619   72.75 0.02661
        73.36 0.02675   73.97 0.02689   74.58 0.02717   75.19 0.02731   75.79 0.02759
        76.40 0.02773   77.01 0.02787   77.62 0.02801   78.23 0.02815   78.84 0.02843
        79.45 0.02871   80.06 0.02885   80.67 0.02913   81.27 0.02927   81.88 0.02927
        82.49 0.02927   83.10 0.02927   83.71 0.02955   84.32 0.02955   84.93 0.02983
        85.54 0.03011   86.14 0.03025   86.75 0.03025   87.36 0.03067   87.97 0.03067
        88.58 0.03095   89.19 0.03109   89.80 0.03137   90.41 0.03165   91.01 0.03193
        91.62 0.03221   92.23 0.03249   92.84 0.03263   93.45 0.03277   94.06 0.03305
        94.67 0.03305   95.28 0.03333   95.89 0.03361   96.49 0.03375   97.10 0.03375
        97.71 0.03403   98.32 0.03403   98.93 0.03431   99.54 0.03431   100.15 0.03459
        100.76 0.03473   101.36 0.03501   101.97 0.03501   102.58 0.03529   103.19 0.03557
        103.80 0.03585   104.41 0.03599   105.02 0.03627   105.63 0.03655   106.23 0.03655
        106.84 0.03683   107.45 0.03683   108.06 0.03711   108.67 0.03711   109.28 0.03739
        109.89 0.03739   110.50 0.03768   111.10 0.03768   111.71 0.03796   112.32 0.03810
        112.93 0.03824   113.54 0.03838   114.15 0.03866   114.76 0.03894   115.37 0.03908
        115.98 0.03936   116.58 0.03936   117.19 0.03964   117.80 0.03978   118.41 0.04006
        119.02 0.04034   119.63 0.04062   120.24 0.04076   120.85 0.04104   121.45 0.04104
        122.06 0.04132   122.67 0.04132   123.28 0.04160   123.89 0.04160   124.50 0.04188
        125.11 0.04216   125.72 0.04230   126.32 0.04244   126.93 0.04258   127.54 0.04272
        128.15 0.04286   128.76 0.04314   129.37 0.04328   129.98 0.04342   130.59 0.04370
        131.20 0.04412   131.80 0.04426   132.41 0.04440   133.02 0.04440   133.63 0.04468
        134.24 0.04496   134.85 0.04496   135.46 0.04524   136.07 0.04552   136.67 0.04552
        137.28 0.04580   137.89 0.04594   138.50 0.04608   139.11 0.04622   139.72 0.04650
        140.33 0.04678   140.94 0.04692   141.54 0.04720   142.15 0.04720   142.76 0.04748
        143.37 0.04748   143.98 0.04762   144.59 0.04776   145.20 0.04804   145.81 0.04818
        146.41 0.04846   147.02 0.04860   147.63 0.04860   148.24 0.04874   148.85 0.04902
        149.46 0.04916   150.07 0.04944   150.68 0.04958   151.29 0.04986   151.89 0.05000
        152.50 0.05042   153.11 0.05042   153.72 0.05056   154.33 0.05084   154.94 0.05084
        155.55 0.05098   156.16 0.05112   156.76 0.05126   157.37 0.05140   157.98 0.05168
        158.59 0.05182   159.20 0.05210   159.81 0.05224   160.42 0.05224   161.03 0.05252
        161.63 0.05252   162.24 0.05280   162.85 0.05294   163.46 0.05294   164.07 0.05322
        164.68 0.05350   165.29 0.05350   165.90 0.05378   166.51 0.05392   167.11 0.05406
        167.72 0.05420   168.33 0.05420   168.94 0.05434   169.55 0.05448   170.16 0.05448
        170.77 0.05462   171.38 0.05476   171.98 0.05476   172.59 0.05476   173.20 0.05476
        173.81 0.05476   174.42 0.05476   175.03 0.05476   175.64 0.05476   176.25 0.05462
        176.85 0.05476   177.46 0.05476   178.07 0.05476   178.68 0.05476   179.29 0.05476
        179.90 0.05476   180.51 0.05504   181.12 0.05518   181.72 0.05546   182.33 0.05546
        182.94 0.05560   183.55 0.05560   184.16 0.05560   184.77 0.05532   185.38 0.05532
        185.99 0.05532   186.60 0.05518   187.20 0.05518   187.81 0.05518   188.42 0.05518
        189.03 0.05518   189.64 0.05518   190.25 0.05504   190.86 0.05504   191.47 0.05504
        192.07 0.05504   192.68 0.05504   193.29 0.05504   193.90 0.05504   194.51 0.05504
        195.12 0.05504   195.73 0.05504   196.34 0.05504   196.94 0.05504   197.55 0.05504
        198.16 0.05490   198.77 0.05476   199.38 0.05476   199.99 0.05490   200.60 0.05490
        201.21 0.05504   201.82 0.05518   202.42 0.05504   203.03 0.05518   203.64 0.05518
        204.25 0.05518   204.86 0.05518   205.47 0.05504   206.08 0.05504   206.69 0.05518
        207.29 0.05518   207.90 0.05518   208.51 0.05518   209.12 0.05532   209.73 0.05532
        210.34 0.05504   210.95 0.05504   211.56 0.05504   212.16 0.05490   212.77 0.05476
        213.38 0.05476   213.99 0.05476   214.60 0.05504   215.21 0.05504   215.82 0.05504
        216.43 0.05504   217.03 0.05476   217.64 0.05476   218.25 0.05476   218.86 0.05476
        219.47 0.05490   220.08 0.05504   220.69 0.05490   221.30 0.05476   221.91 0.05448
        222.51 0.05434   223.12 0.05406   223.73 0.05392   224.34 0.05378   224.95 0.05378
        225.56 0.05378   226.17 0.05378   226.78 0.05378   227.38 0.05378   227.99 0.05378
        228.60 0.05364   229.21 0.05364   229.82 0.05364   230.43 0.05336   231.04 0.05336
        231.65 0.05336   232.25 0.05308   232.86 0.05308   233.47 0.05294   234.08 0.05280
        234.69 0.05266   235.30 0.05252   235.91 0.05252   236.52 0.05238   237.13 0.05210
        237.73 0.05182   238.34 0.05154   238.95 0.05112   239.56 0.05098   240.17 0.05070
        240.78 0.05056   241.39 0.05042   242.00 0.05014   242.60 0.04986   243.21 0.04958
        243.82 0.04930   244.43 0.04888   245.04 0.04860   245.65 0.04818   246.26 0.04762
        246.87 0.04720   247.47 0.04678   248.08 0.04622   248.69 0.04552   249.30 0.04482
        249.91 0.04426   250.52 0.04356   251.13 0.04286   251.74 0.04244   252.34 0.04188
        252.95 0.04118   253.56 0.04048   254.17 0.03978   254.78 0.03922   255.39 0.03810
        256.00 0.03725   256.61 0.03655   257.22 0.03557   257.82 0.03431   258.43 0.03221
        259.04 0.02969   259.65 0.02717   260.26 0.02465   260.87 0.02171   261.48 0.01737
        262.09 0.01583   262.69 0.01387   263.30 0.01303   263.91 0.01275
    """,
    (5, 'mass', 'measurements'): """
        0.0 55.529   28.4 55.478   84.1 55.457   100.7 55.543   144.9 55.413
        157.0 55.514   196.8 55.362   212.8 55.457   271.4 55.384   324.2 55.290
        364.5 55.239   419.6 55.159   470.2 55.072   526.0 54.957   582.3 54.848
        639.9 54.717   696.0 54.616   754.0 54.514   810.8 54.442   865.1 54.355
        921.3 54.246   979.0 54.167   1035.8 54.080   1092.4 53.993   1149.5 53.920
        1207.8 53.848   1264.0 53.790   1318.1 53.703   1376.8 53.630   1431.4 53.558
        1490.8 53.486   1545.0 53.428   1605.2 53.370   1659.8 53.326   1715.8 53.254
        1772.9 53.181   1829.8 53.123   1887.1 53.065   1942.8 53.022   2002.1 52.964
        2056.7 52.920   2114.2 52.862   2169.7 52.804   2225.9 52.746   2284.7 52.703
        2339.7 52.659   2397.2 52.616   2455.3 52.572   2510.6 52.536   2566.1 52.486
        2625.2 52.442   2679.2 52.406   2739.3 52.370   2794.3 52.326   2850.8 52.297
        2908.5 52.268   2963.8 52.225   3020.3 52.188   3078.0 52.159   3133.2 52.138
        3193.0 52.109   3248.2 52.087   3306.4 52.051   3361.2 52.007   3419.2 51.993
        3474.9 51.964   3531.1 51.949   3590.2 51.920   3645.2 51.891   3702.8 51.862
        3758.9 51.848   3814.9 51.833   3871.4 51.804   3928.3 51.804   3987.3 51.775
        4041.6 51.754   4100.2 51.746   4156.0 51.732   4212.0 51.717   4269.5 51.703
        4325.0 51.688   4383.0 51.688   4439.7 51.688   4495.2 51.688   4553.2 51.681
        4609.9 51.681   4666.7 51.681   4723.4 51.681   4780.7 51.674   4838.3 51.688
        4893.6 51.594   4894.3 51.674   4948.7 51.674   4978.7 51.594   5007.1 51.667
        5035.5 51.594   5063.8 51.667   5092.2 51.594   5120.6 51.667   5147.9 51.601
        5194.5 51.674   5205.7 51.594   5248.2 51.667   5262.4 51.594   5305.0 51.667
        5319.1 51.594   5361.7 51.667   5375.9 51.594   5418.4 51.667   5432.6 51.594
        5475.2 51.667   5489.4 51.594   5531.9 51.667   5545.1 51.601   5588.7 51.667
        5602.8 51.594   5645.4 51.667   5659.6 51.594   5702.1 51.667   5716.3 51.594
        5758.9 51.667   5773.0 51.594   5815.6 51.667   5829.8 51.594   5872.3 51.667
        5886.5 51.594   5926.0 51.674   5940.2 51.601   6000.0 51.630
    """,
    (5, 'mass', 'published_model'): """
        7.1 55.522   21.3 55.522   35.5 55.522   49.6 55.522   63.8 55.514
        78.0 55.507   92.2 55.500   106.4 55.493   120.6 55.486   134.8 55.478
        148.9 55.464   163.1 55.449   177.3 55.435   191.5 55.420   205.7 55.406
        219.9 55.384   234.0 55.362   248.2 55.341   262.4 55.319   276.6 55.290
        290.8 55.268   305.0 55.246   319.1 55.217   333.3 55.203   347.5 55.174
        361.7 55.167   375.9 55.145   390.1 55.109   404.3 55.087   418.4 55.065
        432.6 55.036   446.8 55.007   461.0 54.978   475.2 54.942   489.4 54.920
        503.5 54.899   517.7 54.862   531.9 54.833   546.1 54.797   560.3 54.768
        574.5 54.725   588.7 54.696   602.8 54.652   617.0 54.630   631.2 54.587
        645.4 54.558   659.6 54.529   673.8 54.500   687.9 54.457   702.1 54.428
        716.3 54.406   730.5 54.377   744.7 54.355   758.9 54.326   773.0 54.312
        787.2 54.283   801.4 54.261   815.6 54.239   829.8 54.210   844.0 54.181
        858.2 54.152   872.3 54.123   886.5 54.094   900.7 54.065   914.9 54.036
        929.1 54.007   943.3 53.978   957.4 53.949   971.6 53.920   985.8 53.899
        1000.0 53.870   1014.2 53.841   1028.4 53.812   1042.6 53.790   1056.7 53.768
        1070.9 53.739   1085.1 53.717   1099.3 53.696   1113.5 53.674   1127.7 53.652
        1141.8 53.638   1156.0 53.616   1170.2 53.601   1184.4 53.587   1198.6 53.565
        1212.8 53.551   1227.0 53.529   1241.1 53.514   1255.3 53.486   1269.5 53.464
        1283.7 53.442   1297.9 53.428   1312.1 53.399   1326.2 53.384   1340.4 53.355
        1354.6 53.341   1368.8 53.312   1383.0 53.297   1397.2 53.275   1411.3 53.261
        1425.5 53.246   1439.7 53.225   1453.9 53.210   1468.1 53.196   1482.3 53.174
        1496.5 53.159   1510.6 53.138   1524.8 53.123   1539.0 53.109   1553.2 53.094
        1567.4 53.080   1581.6 53.072   1595.7 53.051   1609.9 53.036   1624.1 53.029
        1638.3 53.007   1652.5 52.993   1666.7 52.978   1680.9 52.957   1695.0 52.942
        1709.2 52.920   1723.4 52.906   1737.6 52.884   1751.8 52.870   1766.0 52.855
        1780.1 52.841   1794.3 52.826   1808.5 52.804   1822.7 52.797   1836.9 52.775
        1851.1 52.761   1865.2 52.746   1879.4 52.732   1893.6 52.717   1907.8 52.703
        1922.0 52.696   1936.2 52.688   1950.4 52.674   1964.5 52.659   1978.7 52.652
        1992.9 52.645   2007.1 52.630   2021.3 52.630   2035.5 52.616   2049.6 52.601
        2063.8 52.594   2078.0 52.580   2092.2 52.565   2106.4 52.551   2120.6 52.536
        2134.8 52.522   2148.9 52.507   2163.1 52.493   2177.3 52.486   2191.5 52.471
        2205.7 52.464   2219.9 52.449   2234.0 52.442   2248.2 52.435   2262.4 52.420
        2276.6 52.406   2290.8 52.399   2305.0 52.384   2319.1 52.377   2333.3 52.370
        2347.5 52.355   2361.7 52.355   2375.9 52.341   2390.1 52.341   2404.3 52.326
        2418.4 52.319   2432.6 52.312   2446.8 52.304   2461.0 52.297   2475.2 52.290
        2489.4 52.283   2503.5 52.268   2517.7 52.254   2531.9 52.239   2546.1 52.232
        2560.3 52.225   2574.5 52.217   2588.7 52.210   2602.8 52.196   2617.0 52.196
        2631.2 52.181   2645.4 52.167   2659.6 52.159   2673.8 52.145   2687.9 52.138
        2702.1 52.123   2716.3 52.116   2730.5 52.109   2744.7 52.101   2758.9 52.101
        2773.0 52.094   2787.2 52.087   2801.4 52.080   2815.6 52.080   2829.8 52.072
        2844.0 52.058   2858.2 52.051   2872.3 52.036   2886.5 52.022   2900.7 52.007
        2914.9 52.000   2929.1 51.993   2943.3 51.986   2957.4 51.978   2971.6 51.971
        2985.8 51.964   3000.0 51.957   3014.2 51.949   3028.4 51.942   3042.6 51.935
        3056.7 51.928   3070.9 51.920   3085.1 51.913   3099.3 51.906   3113.5 51.899
        3127.7 51.899   3141.8 51.891   3156.0 51.884   3170.2 51.884   3184.4 51.877
        3198.6 51.870   3212.8 51.862   3227.0 51.855   3241.1 51.848   3255.3 51.841
        3269.5 51.833   3283.7 51.826   3297.9 51.819   3312.1 51.812   3326.2 51.804
        3340.4 51.797   3354.6 51.797   3368.8 51.797   3383.0 51.797   3397.2 51.790
        3411.3 51.783   3425.5 51.775   3439.7 51.768   3453.9 51.761   3468.1 51.754
        3482.3 51.746   3496.5 51.739   3510.6 51.732   3524.8 51.725   3539.0 51.725
        3553.2 51.725   3567.4 51.725   3581.6 51.725   3595.7 51.725   3609.9 51.717
        3624.1 51.710   3638.3 51.710   3652.5 51.703   3666.7 51.696   3680.9 51.696
        3695.0 51.696   3709.2 51.688   3723.4 51.688   3737.6 51.681   3751.8 51.681
        3766.0 51.681   3780.1 51.681   3794.3 51.674   3808.5 51.667   3822.7 51.659
        3836.9 51.652   3851.1 51.652   3865.2 51.652   3879.4 51.652   3893.6 51.652
        3907.8 51.652   3922.0 51.652   3936.2 51.652   3950.4 51.645   3964.5 51.638
        3978.7 51.638   3992.9 51.638   4007.1 51.630   4021.3 51.630   4035.5 51.630
        4049.6 51.630   4063.8 51.638   4078.0 51.630   4092.2 51.630   4106.4 51.630
        4120.6 51.630   4134.8 51.630   4148.9 51.630   4163.1 51.630   4177.3 51.630
        4191.5 51.638   4205.7 51.630   4219.9 51.623   4234.0 51.623   4248.2 51.623
        4262.4 51.630   4276.6 51.630   4290.8 51.630   4305.0 51.623   4319.1 51.623
        4333.3 51.623   4347.5 51.623   4361.7 51.623   4375.9 51.623   4390.1 51.623
        4404.3 51.623   4418.4 51.623   4432.6 51.623   4446.8 51.623   4461.0 51.623
        4475.2 51.623   4489.4 51.623   4503.5 51.623   4517.7 51.623   4531.9 51.623
        4546.1 51.623   4560.3 51.623   4574.5 51.623   4588.7 51.623   4602.8 51.623
        4617.0 51.623   4631.2 51.623   4645.4 51.623   4659.6 51.623   4673.8 51.623
        4687.9 51.623   4702.1 51.623   4716.3 51.623   4730.5 51.623   4744.7 51.623
        4758.9 51.623   4773.0 51.623   4787.2 51.623   4801.4 51.623   4815.6 51.630
        4829.8 51.630   4844.0 51.630   4858.2 51.630   4872.3 51.630   4886.5 51.630
        4900.7 51.630   4914.9 51.630   4929.1 51.630   4943.3 51.630   4957.4 51.630
        4971.6 51.630   4985.8 51.630   5000.0 51.630   5014.2 51.630   5028.4 51.630
        5042.6 51.630   5056.7 51.630   5070.9 51.630   5085.1 51.630   5099.3 51.630
        5113.5 51.630   5127.7 51.630   5141.8 51.630   5156.0 51.630   5170.2 51.630
        5184.4 51.630   5198.6 51.630   5212.8 51.630   5227.0 51.630   5241.1 51.630
        5255.3 51.630   5269.5 51.630   5283.7 51.630   5297.9 51.630   5312.1 51.630
        5326.2 51.630   5340.4 51.630   5354.6 51.630   5368.8 51.630   5383.0 51.630
        5397.2 51.630   5411.3 51.630   5425.5 51.630   5439.7 51.630   5453.9 51.630
        5468.1 51.630   5482.3 51.630   5496.5 51.630   5510.6 51.630   5524.8 51.630
        5539.0 51.630   5553.2 51.630   5567.4 51.630   5581.6 51.630   5595.7 51.630
        5609.9 51.630   5624.1 51.630   5638.3 51.630   5652.5 51.630   5666.7 51.630
        5680.9 51.630   5695.0 51.630   5709.2 51.630   5723.4 51.630   5737.6 51.630
        5751.8 51.630   5766.0 51.630   5780.1 51.630   5794.3 51.630   5808.5 51.630
        5822.7 51.630   5836.9 51.630   5851.1 51.630   5865.2 51.630   5879.4 51.630
        5893.6 51.630   5907.8 51.630   5922.0 51.630   5936.2 51.630   5950.4 51.630
        5964.5 51.630   5978.7 51.630   5992.9 51.630
    """,
    (5, 'surface', 'measurements'): """
        2.1 300.183   219.1 303.911   263.4 308.832   323.7 311.384   399.3 313.135
        471.3 314.186   548.5 314.536   627.7 314.886   701.1 316.287   764.4 316.988
        781.7 319.323   852.4 317.688   925.7 319.440   998.5 320.841   1081.6 322.592
        1152.3 324.343   1232.5 326.445   1305.2 328.546   1382.9 330.298   1458.7 331.699
        1530.9 334.326   1607.8 335.902   1681.3 337.653   1760.1 339.405   1833.6 340.806
        1911.2 342.557   1987.3 343.958   2062.2 345.359   2138.5 346.760   2213.8 348.161
        2287.9 349.562   2361.4 350.963   2440.8 352.014   2514.6 353.065   2590.4 354.291
        2665.9 355.517   2741.5 356.567   2818.0 357.443   2893.9 358.319   2969.6 359.370
        3046.3 360.420   3120.1 361.121   3196.2 361.821   3266.9 362.522   3344.8 363.573
        3423.2 364.273   3466.7 366.725   3494.8 364.974   3535.3 367.776   3574.5 365.674
        3619.4 368.476   3648.2 366.725   3690.1 369.177   3765.5 369.877   3841.4 370.928
        3915.5 371.629   3991.9 372.680   4066.2 373.555   4138.7 374.781   4218.7 375.832
        4293.1 376.883   4366.9 377.583   4444.4 378.284   4520.7 378.984   4593.2 379.335
        4643.0 380.648   4677.1 379.685   4749.2 380.385   4825.3 380.736   4897.6 381.436
        4962.2 381.436   5089.1 382.054   5203.5 382.137   5276.6 382.137   5352.2 382.312
        5403.3 380.525   5441.6 382.837   5522.5 382.837   5599.5 382.837   5679.0 382.837
        5728.6 382.837   5825.1 382.837   5956.6 382.837   6030.9 383.187   6116.6 383.363
        6185.0 382.837   6257.3 383.187   6335.7 383.187   6409.8 383.187   6458.6 383.538
        6543.7 383.187   6616.7 383.187   6694.5 383.187   6768.6 383.187   6843.2 382.837
        6924.6 382.837   6998.5 382.837   7073.3 382.837   7148.9 382.837   7220.3 383.187
        7296.7 383.187   7374.2 383.187   7451.5 383.012   7525.1 383.187   7602.3 383.187
        7678.5 383.012   7753.6 383.187   7831.9 383.187   7907.1 383.187   7984.2 382.837
        8000.0 382.662
    """,
    (5, 'surface', 'published_model'): """
        85.1 300.350   104.0 300.876   122.9 301.576   141.8 302.452   160.8 304.378
        179.7 305.429   198.6 307.531   217.5 308.406   236.4 310.158   255.3 311.384
        274.2 312.084   293.1 312.434   312.1 313.135   331.0 313.660   349.9 314.011
        368.8 314.361   387.7 314.886   406.6 315.061   425.5 315.236   444.4 315.587
        463.4 315.762   482.3 315.762   501.2 315.762   520.1 315.762   539.0 315.762
        557.9 315.762   576.8 315.937   595.7 316.462   614.7 316.637   633.6 316.988
        652.5 317.338   671.4 317.513   690.3 317.688   709.2 318.039   728.1 318.214
        747.0 318.214   766.0 318.214   784.9 318.214   803.8 318.389   822.7 318.739
        841.6 319.615   860.5 319.790   879.4 320.140   898.3 320.665   917.3 321.016
        936.2 321.366   955.1 321.891   974.0 322.417   992.9 322.767   1011.8 323.117
        1030.7 323.468   1049.6 323.818   1068.6 324.168   1087.5 324.518   1106.4 325.219
        1125.3 325.744   1144.2 326.445   1163.1 327.145   1182.0 327.846   1200.9 328.371
        1219.9 328.722   1238.8 329.422   1257.7 329.947   1276.6 330.298   1295.5 330.648
        1314.4 330.998   1333.3 331.524   1352.2 332.049   1371.2 332.399   1390.1 332.925
        1409.0 333.450   1427.9 334.326   1446.8 334.676   1465.7 335.201   1484.6 335.902
        1503.5 336.602   1522.5 336.953   1541.4 337.478   1560.3 338.004   1579.2 338.354
        1598.1 338.704   1617.0 339.054   1635.9 339.405   1654.8 339.755   1673.8 340.280
        1692.7 340.630   1711.6 341.156   1730.5 341.331   1749.4 342.032   1768.3 342.557
        1787.2 342.907   1806.1 343.257   1825.1 343.783   1844.0 344.133   1862.9 344.658
        1881.8 345.009   1900.7 345.359   1919.6 345.709   1938.5 346.060   1957.4 346.410
        1976.4 346.585   1995.3 347.110   2014.2 347.461   2033.1 347.811   2052.0 348.161
        2070.9 348.336   2089.8 348.862   2108.7 349.212   2127.7 349.562   2146.6 349.912
        2165.5 350.263   2184.4 350.788   2203.3 351.313   2222.2 351.489   2241.1 351.839
        2260.0 352.364   2279.0 352.539   2297.9 353.065   2316.8 353.240   2335.7 353.590
        2354.6 353.940   2373.5 354.116   2392.4 354.291   2411.3 354.466   2430.3 354.991
        2449.2 355.166   2468.1 355.517   2487.0 355.867   2505.9 356.217   2524.8 356.743
        2543.7 356.918   2562.6 357.268   2581.6 357.618   2600.5 357.793   2619.4 357.793
        2638.3 357.968   2657.2 358.144   2676.1 358.494   2695.0 358.669   2713.9 358.844
        2732.9 358.844   2751.8 359.019   2770.7 359.370   2789.6 359.720   2808.5 359.720
        2827.4 360.070   2846.3 360.245   2865.2 360.420   2884.2 360.595   2903.1 360.771
        2922.0 360.946   2940.9 361.296   2959.8 361.471   2978.7 361.646   2997.6 361.821
        3016.5 361.821   3035.5 361.996   3054.4 362.172   3073.3 362.347   3092.2 362.697
        3111.1 362.697   3130.0 363.047   3148.9 363.047   3167.8 363.398   3186.8 363.573
        3205.7 363.923   3224.6 363.923   3243.5 364.098   3262.4 364.098   3281.3 364.098
        3300.2 364.273   3319.1 364.623   3338.1 364.799   3357.0 365.149   3375.9 365.149
        3394.8 365.499   3413.7 365.849   3432.6 365.849   3451.5 365.849   3470.4 365.849
        3489.4 365.849   3508.3 366.200   3527.2 366.200   3546.1 366.550   3565.0 366.725
        3583.9 366.900   3602.8 367.250   3621.7 367.426   3640.7 367.426   3659.6 367.426
        3678.5 367.601   3697.4 367.601   3716.3 367.951   3735.2 367.951   3754.1 368.301
        3773.0 368.476   3792.0 368.827   3810.9 369.002   3829.8 369.352   3848.7 369.527
        3867.6 369.702   3886.5 369.877   3905.4 370.228   3924.3 370.403   3943.3 370.403
        3962.2 370.403   3981.1 370.578   4000.0 370.753   4018.9 371.103   4037.8 371.278
        4056.7 371.454   4075.7 371.629   4094.6 371.979   4113.5 372.329   4132.4 372.680
        4151.3 373.030   4170.2 373.380   4189.1 373.730   4208.0 374.081   4227.0 374.431
        4245.9 374.606   4264.8 374.956   4283.7 374.956   4302.6 375.131   4321.5 375.482
        4340.4 375.657   4359.3 376.007   4378.3 376.182   4397.2 376.532   4416.1 376.708
        4435.0 377.058   4453.9 377.058   4472.8 377.408   4491.7 377.408   4510.6 377.408
        4529.6 377.408   4548.5 377.583   4567.4 377.758   4586.3 378.109   4605.2 378.109
        4624.1 378.459   4643.0 378.459   4661.9 378.459   4680.9 378.634   4699.8 378.809
        4718.7 378.984   4737.6 379.159   4756.5 379.159   4775.4 379.159   4794.3 379.159
        4813.2 379.510   4832.2 379.510   4851.1 379.685   4870.0 379.685   4888.9 379.860
        4907.8 380.035   4926.7 380.210   4945.6 380.210   4964.5 380.210   4983.5 380.385
        5002.4 380.560   5021.3 380.736   5040.2 380.560   5059.1 380.560   5078.0 380.210
        5096.9 380.560   5115.8 380.560   5134.8 380.560   5153.7 380.736   5172.6 380.560
        5191.5 380.560   5210.4 380.560   5229.3 380.560   5248.2 380.385   5267.1 381.086
        5286.1 380.736   5305.0 380.560   5323.9 380.560   5342.8 380.736   5361.7 381.086
        5380.6 381.436   5399.5 381.436   5418.4 381.436   5437.4 381.436   5456.3 381.611
        5475.2 381.261   5494.1 381.436   5513.0 381.436   5531.9 381.261   5550.8 381.436
        5569.7 381.436   5588.7 381.436   5607.6 381.436   5626.5 381.436   5645.4 381.436
        5664.3 381.436   5683.2 381.436   5702.1 381.436   5721.0 381.436   5740.0 381.436
        5758.9 381.786   5777.8 381.611   5815.6 381.786   5834.5 381.436   5872.3 381.436
        5891.3 381.436   5910.2 381.261   5929.1 381.086   5948.0 381.961   5966.9 381.961
        5985.8 381.961   6004.7 381.961   6023.6 381.961   6042.6 381.086   6061.5 381.436
        6080.4 381.436   6099.3 381.436   6118.2 381.436   6137.1 381.086   6156.0 381.261
        6174.9 381.261   6193.9 381.261   6212.8 381.261   6231.7 381.786   6250.6 382.137
        6269.5 381.961   6288.4 381.961   6307.3 382.137   6326.2 382.487   6345.2 382.312
        6364.1 382.137   6383.0 381.961   6401.9 381.961   6420.8 382.487   6439.7 381.611
        6458.6 381.961   6477.5 381.961   6496.5 381.786   6534.3 382.137   6553.2 382.137
        6572.1 382.137   6591.0 382.312   6609.9 382.137   6628.8 382.312   6647.8 381.786
        6666.7 381.611   6685.6 381.436   6704.5 381.436   6723.4 381.436   6742.3 381.436
        6761.2 381.436   6780.1 381.436   6799.1 381.436   6836.9 381.261   6855.8 382.137
        6874.7 382.137   6893.6 381.961   6912.5 381.786   6931.4 381.611   6950.4 381.086
        6969.3 381.261   6988.2 381.436   7026.0 381.611   7044.9 381.436   7063.8 381.436
        7082.7 381.436   7101.7 381.436   7120.6 381.436   7139.5 381.436   7158.4 381.786
        7177.3 381.436   7196.2 381.261   7215.1 381.436   7234.0 381.786   7271.9 381.786
        7290.8 381.611   7309.7 381.086   7328.6 381.436   7347.5 381.086   7366.4 381.786
        7385.3 381.436   7404.3 381.436   7423.2 381.436   7442.1 381.436   7461.0 381.436
        7479.9 381.436   7498.8 381.436   7517.7 381.436   7536.6 381.436   7555.6 381.786
        7574.5 381.086   7593.4 381.086   7612.3 381.786   7631.2 381.611   7650.1 381.436
        7669.0 381.436   7687.9 381.611   7706.9 381.611   7725.8 381.436   7744.7 381.436
        7763.6 381.261   7782.5 381.261   7801.4 381.436   7820.3 381.786   7839.2 381.436
        7858.2 381.436   7877.1 381.436   7896.0 381.436   7914.9 381.611   7933.8 381.786
        7952.7 381.611   7971.6 381.436   7990.5 381.436
    """,
    (5, 'surface', 'gas'): """
        47.3 340.280   66.2 321.191   85.1 324.869   104.0 331.524   122.9 347.811
        141.8 358.494   160.8 372.154   179.7 380.736   198.6 391.243   217.5 394.396
        236.4 393.345   255.3 391.068   274.2 388.091   293.1 385.989   312.1 383.012
        331.0 380.911   349.9 379.159   368.8 378.809   387.7 379.159   406.6 379.860
        425.5 380.560   444.4 381.086   463.4 381.261   482.3 380.736   501.2 380.035
        520.1 379.510   539.0 379.510   557.9 379.860   576.8 380.210   595.7 380.560
        614.7 380.911   633.6 381.261   652.5 381.786   671.4 382.312   690.3 382.487
        709.2 382.312   728.1 382.487   747.0 382.837   766.0 383.538   784.9 383.012
        803.8 381.786   822.7 380.385   841.6 379.159   860.5 378.809   879.4 379.510
        898.3 380.210   917.3 381.261   936.2 381.786   955.1 382.137   974.0 381.961
        992.9 381.786   1011.8 381.611   1030.7 381.261   1049.6 380.736   1068.6 380.035
        1087.5 379.510   1106.4 380.210   1125.3 381.086   1144.2 381.611   1163.1 381.786
        1182.0 381.961   1200.9 382.312   1219.9 382.662   1238.8 382.312   1257.7 381.961
        1276.6 381.611   1295.5 381.786   1314.4 382.487   1333.3 382.837   1352.2 382.137
        1371.2 380.560   1390.1 380.911   1409.0 382.312   1427.9 383.363   1446.8 382.837
        1465.7 381.436   1484.6 380.560   1503.5 380.911   1522.5 381.261   1541.4 381.261
        1560.3 380.911   1579.2 380.560   1598.1 380.210   1617.0 380.035   1635.9 380.385
        1654.8 381.611   1673.8 382.837   1692.7 383.538   1711.6 382.837   1730.5 382.487
        1749.4 381.786   1768.3 381.261   1787.2 380.911   1806.1 380.911   1825.1 380.560
        1844.0 380.385   1862.9 380.035   1881.8 379.860   1900.7 379.860   1919.6 380.210
        1938.5 380.210   1957.4 379.685   1976.4 379.159   1995.3 379.335   2014.2 379.510
        2033.1 379.860   2052.0 380.385   2070.9 380.911   2089.8 380.911   2108.7 380.911
        2127.7 380.911   2146.6 381.261   2165.5 381.611   2184.4 381.961   2203.3 381.961
        2222.2 381.611   2241.1 381.611   2260.0 381.786   2279.0 381.961   2297.9 381.436
        2316.8 381.086   2335.7 381.261   2354.6 381.611   2373.5 382.137   2392.4 382.837
        2411.3 383.888   2430.3 384.764   2449.2 384.939   2468.1 383.888   2487.0 382.837
        2505.9 382.312   2524.8 381.786   2543.7 381.261   2562.6 380.911   2581.6 380.736
        2600.5 380.560   2619.4 380.385   2638.3 380.385   2657.2 380.560   2676.1 380.736
        2695.0 380.736   2713.9 380.035   2732.9 380.035   2751.8 380.385   2770.7 381.086
        2789.6 381.261   2808.5 380.911   2827.4 380.911   2846.3 380.560   2865.2 380.560
        2884.2 380.560   2903.1 380.736   2922.0 380.911   2940.9 381.261   2959.8 381.261
        2978.7 380.736   2997.6 380.210   3016.5 379.685   3035.5 379.335   3054.4 380.035
        3073.3 380.736   3092.2 380.911   3111.1 380.911   3130.0 380.911   3148.9 380.911
        3167.8 380.911   3186.8 380.911   3205.7 381.611   3224.6 382.312   3243.5 381.961
        3262.4 380.911   3281.3 380.210   3300.2 380.911   3319.1 382.137   3338.1 382.487
        3357.0 382.312   3375.9 381.961   3394.8 381.261   3413.7 380.736   3432.6 380.560
        3451.5 380.911   3470.4 381.436   3489.4 381.961   3508.3 382.662   3527.2 383.363
        3546.1 383.187   3565.0 382.137   3583.9 381.436   3602.8 381.261   3621.7 380.911
        3640.7 381.961   3659.6 383.012   3678.5 383.538   3697.4 382.837   3716.3 382.487
        3735.2 382.312   3754.1 382.662   3773.0 383.012   3792.0 382.837   3810.9 382.137
        3829.8 381.611   3848.7 381.436   3867.6 381.436   3886.5 381.436   3905.4 380.911
        3924.3 381.436   3943.3 382.312   3962.2 383.012   3981.1 383.538   4000.0 382.662
        4018.9 381.961   4037.8 381.086   4056.7 381.436   4075.7 381.961   4094.6 381.611
        4113.5 381.261   4132.4 381.086   4151.3 381.786   4170.2 382.487   4189.1 381.961
        4208.0 381.436   4227.0 380.911   4245.9 381.086   4264.8 381.261   4283.7 381.436
        4302.6 381.436   4321.5 381.611   4340.4 381.786   4359.3 382.137   4378.3 382.487
        4397.2 382.312   4416.1 382.312   4435.0 382.312   4453.9 382.662   4472.8 383.012
        4491.7 383.012   4510.6 382.662   4529.6 382.312   4548.5 381.961   4567.4 381.611
        4586.3 381.086   4605.2 380.560   4643.0 380.035   4680.9 380.911   4699.8 381.261
        4718.7 381.786   4737.6 381.961   4756.5 381.786   4775.4 381.611   4794.3 381.611
        4813.2 381.436   4832.2 381.261   4851.1 381.961   4870.0 382.487   4888.9 383.012
        4907.8 383.187   4926.7 383.538   4945.6 384.238   4964.5 384.939   4983.5 384.588
        5002.4 383.363   5096.9 382.837   5115.8 383.187   5134.8 383.363   5153.7 383.187
        5172.6 381.086   5267.1 380.385   5399.5 384.238   5418.4 385.114   5437.4 384.764
        5456.3 383.888   5475.2 382.137   5607.6 383.187   5626.5 383.538   5645.4 383.713
        5683.2 382.137   5758.9 383.012   5796.7 380.736   5815.6 380.210   5834.5 380.210
        5853.4 380.736   5872.3 383.713   5891.3 383.888   5910.2 383.713   5948.0 381.086
        5966.9 381.086   5985.8 380.736   6004.7 380.736   6023.6 380.736   6080.4 382.837
        6137.1 381.786   6250.6 380.736   6269.5 380.560   6288.4 380.736   6307.3 381.261
        6326.2 381.611   6345.2 381.436   6364.1 380.911   6383.0 380.736   6401.9 380.736
        6420.8 381.261   6477.5 383.713   6496.5 383.538   6515.4 381.436   6572.1 381.436
        6591.0 381.436   6609.9 381.786   6628.8 381.086   6647.8 380.560   6666.7 380.035
        6685.6 379.860   6704.5 380.210   6723.4 380.560   6742.3 380.210   6761.2 379.335
        6780.1 379.159   6799.1 380.035   6818.0 380.736   6836.9 381.786   6912.5 381.086
        6931.4 380.911   6988.2 382.487   7026.0 380.736   7044.9 380.560   7063.8 380.385
        7082.7 380.385   7101.7 380.385   7120.6 380.560   7139.5 380.736   7177.3 381.436
        7234.0 382.837   7253.0 380.736   7271.9 380.560   7290.8 380.736   7328.6 382.137
        7366.4 380.736   7385.3 380.736   7404.3 380.385   7423.2 380.385   7442.1 380.560
        7461.0 380.560   7479.9 380.736   7498.8 380.736   7517.7 380.560   7536.6 380.560
        7555.6 380.736   7593.4 381.786   7612.3 380.736   7631.2 380.736   7650.1 380.736
        7669.0 380.736   7687.9 380.736   7706.9 381.086   7763.6 381.786   7820.3 381.086
        7839.2 380.560   7858.2 380.035   7877.1 380.035
    """,
    (5, 'center', 'measurements'): """
        160.8 305.822   217.5 300.832   263.7 305.742   330.0 309.753   397.9 311.499
        473.5 312.664   546.7 313.537   625.5 314.119   695.7 314.993   699.8 317.322
        770.7 316.012   784.9 317.904   822.7 316.303   852.0 319.068   924.7 320.524
        1002.0 322.271   1074.2 323.726   1153.7 325.764   1229.8 327.802   1305.5 329.258
        1390.1 331.587   1409.0 329.174   1450.9 333.042   1503.5 334.061   1571.6 332.868
        1591.4 336.108   1684.3 338.574   1692.7 335.764   1755.7 339.884   1834.5 341.485
        1856.6 339.447   1891.3 342.358   1926.7 340.757   2003.9 342.358   2050.0 345.652
        2082.3 343.668   2156.0 345.269   2234.0 346.288   2309.7 347.889   2382.5 349.345
        2459.3 350.218   2533.6 351.383   2611.4 352.547   2680.9 353.275   2751.8 354.003
        2779.1 356.623   2836.9 354.876   2855.8 357.205   2903.1 355.750   2934.6 357.933
        3010.0 358.661   3081.5 359.243   3161.3 359.825   3234.4 360.699   3309.7 361.281
        3385.3 362.009   3460.7 362.737   3537.5 363.319   3613.2 364.192   3686.2 364.774
        3766.7 365.648   3839.9 366.812   3915.7 368.122   3992.0 369.723   4059.9 371.470
        4135.1 373.362   4217.5 374.236   4277.4 372.926   4289.4 375.400   4349.9 373.799
        4353.0 375.837   4433.1 375.109   4501.2 375.837   4577.6 376.419   4624.1 378.603
        4657.2 377.001   4725.6 377.584   4805.7 377.875   4881.5 378.457   4955.1 378.748
        5028.6 379.039   5108.1 379.330   5180.5 379.330   5257.7 379.622   5335.5 379.622
        5410.5 379.913   5480.2 380.204   5560.3 380.204   5635.9 380.204   5711.6 380.349
        5777.8 380.349   5870.8 380.349   5936.6 380.204   6016.1 380.204   6087.7 380.495
        6165.5 380.495   6235.1 380.495   6319.4 380.495   6364.1 380.495   6449.2 380.495
        6523.6 380.786   6598.6 380.495   6690.3 380.640   6773.8 380.495   6852.0 380.495
        6922.0 380.495   6992.0 380.495   7082.7 380.786   7148.9 380.495   7222.7 380.495
        7271.9 380.786   7340.6 380.495   7411.3 380.495   7479.9 380.204   7527.2 380.786
        7599.1 380.495   7684.2 380.495   7754.1 380.495   7825.1 380.495   7884.6 380.495
        8000.0 381.051
    """,
    (5, 'center', 'published_model'): """
        104.0 300.000   122.9 300.291   141.8 300.728   160.8 301.892   179.7 302.911
        198.6 304.367   217.5 305.240   236.4 306.696   255.3 308.734   274.2 309.607
        293.1 310.771   312.1 311.645   331.0 312.373   349.9 312.809   368.8 313.246
        387.7 313.683   406.6 314.119   425.5 314.410   444.4 314.702   463.4 314.993
        482.3 315.138   501.2 315.284   520.1 315.429   539.0 315.429   557.9 315.429
        576.8 315.429   595.7 315.721   614.7 315.866   633.6 316.012   652.5 316.303
        671.4 316.303   690.3 316.448   709.2 316.448   728.1 316.594   747.0 316.594
        766.0 316.885   784.9 316.885   803.8 317.176   822.7 317.176   841.6 317.467
        860.5 317.613   879.4 317.904   898.3 318.195   917.3 318.486   936.2 318.923
        955.1 319.360   974.0 319.651   992.9 320.087   1011.8 320.524   1030.7 320.815
        1049.6 321.106   1068.6 321.397   1087.5 321.980   1106.4 322.416   1125.3 322.707
        1144.2 323.144   1163.1 323.726   1182.0 324.309   1200.9 324.891   1219.9 325.182
        1238.8 325.910   1257.7 326.346   1276.6 326.929   1295.5 327.220   1314.4 327.802
        1333.3 328.239   1352.2 328.967   1371.2 329.403   1390.1 329.985   1409.0 330.422
        1427.9 330.859   1446.8 331.295   1465.7 331.587   1484.6 332.169   1503.5 332.606
        1522.5 333.188   1541.4 333.624   1560.3 334.061   1579.2 334.352   1598.1 334.934
        1617.0 335.371   1635.9 335.808   1654.8 336.245   1673.8 336.681   1692.7 337.263
        1711.6 337.555   1730.5 337.846   1749.4 338.428   1768.3 338.719   1787.2 339.301
        1806.1 339.592   1825.1 340.029   1844.0 340.611   1862.9 340.902   1881.8 341.194
        1900.7 341.485   1919.6 341.776   1938.5 342.358   1957.4 342.795   1976.4 343.231
        1995.3 343.668   2014.2 343.959   2033.1 344.250   2052.0 344.541   2070.9 344.833
        2089.8 345.269   2108.7 345.560   2127.7 345.852   2146.6 346.143   2165.5 346.434
        2184.4 346.870   2203.3 347.307   2222.2 347.744   2241.1 348.035   2260.0 348.472
        2279.0 348.908   2297.9 349.345   2316.8 349.636   2335.7 350.073   2354.6 350.509
        2373.5 350.655   2392.4 350.946   2411.3 350.946   2430.3 351.237   2449.2 351.383
        2468.1 351.674   2487.0 351.965   2505.9 352.256   2524.8 352.693   2543.7 353.130
        2562.6 353.275   2581.6 353.712   2600.5 353.857   2619.4 354.148   2638.3 354.148
        2657.2 354.440   2676.1 354.440   2695.0 354.731   2713.9 355.022   2732.9 355.022
        2751.8 355.022   2770.7 355.022   2789.6 355.459   2808.5 355.604   2827.4 356.041
        2846.3 356.186   2865.2 356.477   2884.2 356.477   2903.1 356.623   2922.0 356.623
        2940.9 356.623   2959.8 356.623   2978.7 357.060   2997.6 357.060   3016.5 357.351
        3035.5 357.351   3054.4 357.351   3073.3 357.642   3092.2 357.787   3111.1 358.079
        3130.0 358.224   3148.9 358.370   3167.8 358.370   3186.8 358.515   3205.7 358.661
        3224.6 358.661   3243.5 359.098   3262.4 359.098   3281.3 359.389   3300.2 359.389
        3319.1 359.389   3338.1 359.534   3357.0 359.680   3375.9 359.825   3394.8 360.116
        3413.7 360.262   3432.6 360.553   3451.5 360.699   3470.4 360.844   3489.4 360.844
        3508.3 360.844   3527.2 360.844   3546.1 360.990   3565.0 361.281   3583.9 361.281
        3602.8 361.572   3621.7 361.718   3640.7 361.718   3659.6 361.863   3678.5 362.009
        3697.4 362.154   3716.3 362.300   3735.2 362.300   3754.1 362.300   3773.0 362.300
        3792.0 362.300   3810.9 362.300   3829.8 362.300   3848.7 362.591   3867.6 362.591
        3886.5 362.737   3905.4 362.882   3924.3 362.882   3943.3 362.882   3962.2 362.882
        3981.1 362.591   4000.0 362.300   4018.9 362.591   4037.8 364.920   4056.7 365.211
        4075.7 365.793   4094.6 367.686   4113.5 370.451   4132.4 371.179   4151.3 371.761
        4170.2 372.489   4189.1 372.635   4208.0 372.926   4227.0 373.362   4245.9 373.508
        4264.8 373.654   4283.7 373.945   4302.6 374.236   4321.5 374.527   4340.4 374.964
        4359.3 375.109   4378.3 375.546   4397.2 375.837   4416.1 375.983   4435.0 376.419
        4453.9 376.565   4472.8 376.856   4491.7 376.856   4510.6 377.147   4529.6 377.147
        4548.5 377.584   4567.4 377.584   4586.3 377.729   4605.2 377.729   4624.1 377.729
        4643.0 378.020   4661.9 378.166   4680.9 378.311   4699.8 378.603   4718.7 378.603
        4737.6 378.748   4756.5 378.748   4775.4 378.894   4794.3 378.894   4813.2 379.039
        4832.2 379.330   4851.1 379.476   4870.0 379.622   4888.9 379.767   4907.8 379.767
        4926.7 379.767   4945.6 380.058   4964.5 380.058   4983.5 380.349   5002.4 380.349
        5021.3 380.349   5040.2 380.349   5059.1 380.349   5078.0 380.349   5096.9 380.349
        5115.8 380.495   5134.8 380.640   5153.7 380.640   5172.6 380.349   5191.5 380.495
        5210.4 380.349   5229.3 380.495   5267.1 380.932   5286.1 380.932   5305.0 380.495
        5323.9 380.495   5342.8 380.640   5361.7 380.786   5380.6 381.223   5399.5 380.932
        5418.4 381.223   5437.4 381.223   5456.3 381.223   5475.2 380.932   5494.1 380.932
        5513.0 380.932   5531.9 381.077   5550.8 381.223   5569.7 381.223   5588.7 381.223
        5607.6 381.223   5626.5 381.223   5645.4 381.368   5664.3 381.514   5683.2 381.368
        5702.1 381.514   5721.0 381.368   5740.0 381.368   5758.9 381.514   5777.8 381.514
        5796.7 381.951   5815.6 381.659   5834.5 381.659   5853.4 381.951   5872.3 381.514
        5891.3 381.659   5910.2 381.659   5929.1 381.368   5948.0 381.805   5966.9 381.659
        5985.8 381.659   6004.7 381.659   6023.6 381.951   6042.6 381.368   6061.5 381.659
        6080.4 381.659   6099.3 381.659   6118.2 381.659   6137.1 381.368   6156.0 381.659
        6174.9 381.659   6193.9 381.951   6212.8 381.805   6231.7 381.805   6250.6 381.659
        6269.5 381.659   6288.4 381.659   6307.3 381.805   6326.2 381.951   6345.2 381.951
        6364.1 381.659   6383.0 381.659   6401.9 381.659   6420.8 381.951   6439.7 381.514
        6458.6 381.659   6477.5 381.805   6496.5 381.951   6534.3 382.242   6553.2 382.096
        6572.1 382.096   6591.0 382.096   6609.9 382.096   6628.8 381.951   6647.8 381.659
        6666.7 381.659   6685.6 381.659   6704.5 381.659   6723.4 381.659   6742.3 381.659
        6761.2 381.659   6780.1 381.659   6799.1 381.659   6818.0 381.805   6836.9 381.951
        6855.8 381.805   6874.7 381.659   6893.6 381.659   6912.5 381.659   6931.4 381.805
        6950.4 381.951   6969.3 381.368   6988.2 381.368   7026.0 381.659   7044.9 381.659
        7063.8 381.659   7082.7 381.659   7101.7 381.659   7120.6 381.659   7139.5 381.659
        7158.4 381.805   7177.3 381.951   7196.2 381.514   7215.1 381.659   7234.0 381.659
        7271.9 381.659   7290.8 381.659   7309.7 381.951   7328.6 381.514   7347.5 381.368
        7366.4 381.951   7385.3 381.659   7404.3 381.659   7423.2 381.659   7442.1 381.659
        7461.0 381.659   7479.9 381.659   7498.8 381.659   7517.7 381.659   7536.6 381.659
        7555.6 381.659   7574.5 381.805   7593.4 381.951   7612.3 381.659   7631.2 381.659
        7650.1 381.659   7669.0 381.659   7687.9 381.659   7706.9 381.659   7725.8 381.659
        7744.7 381.805   7763.6 381.951   7782.5 381.951   7801.4 381.805   7820.3 381.659
        7839.2 381.659   7858.2 381.659   7877.1 381.659   7896.0 381.659   7914.9 381.659
        7933.8 381.659   7952.7 381.659   7971.6 381.659   7990.5 381.659
    """,
    (5, 'center', 'gas'): """
        47.3 321.543   66.2 320.815   85.1 324.891   104.0 331.441   122.9 346.579
        141.8 358.370   160.8 371.033   179.7 380.495   198.6 390.247   217.5 394.178
        236.4 393.595   255.3 391.266   274.2 388.355   293.1 386.026   312.1 383.115
        331.0 380.932   349.9 379.185   368.8 378.457   387.7 378.894   406.6 379.622
        425.5 380.204   444.4 380.786   463.4 380.932   482.3 380.786   501.2 380.204
        520.1 379.622   539.0 379.476   557.9 379.767   576.8 380.058   595.7 380.349
        614.7 380.786   633.6 381.368   652.5 381.805   671.4 382.242   690.3 382.387
        709.2 382.387   728.1 382.387   747.0 382.824   766.0 383.261   784.9 382.969
        803.8 381.659   822.7 380.349   841.6 379.330   860.5 379.039   879.4 379.622
        898.3 380.349   917.3 381.223   936.2 381.805   955.1 382.242   974.0 382.096
        992.9 381.805   1011.8 381.514   1030.7 381.077   1049.6 380.640   1068.6 380.058
        1087.5 379.622   1106.4 380.058   1125.3 380.932   1144.2 381.223   1163.1 381.514
        1182.0 381.514   1200.9 381.805   1219.9 382.096   1238.8 381.805   1257.7 381.514
        1276.6 381.223   1295.5 381.659   1314.4 382.242   1333.3 382.678   1352.2 381.805
        1371.2 380.495   1390.1 380.204   1409.0 381.805   1427.9 383.115   1446.8 382.824
        1465.7 381.659   1484.6 380.932   1503.5 380.932   1522.5 381.077   1541.4 380.932
        1560.3 380.495   1579.2 380.058   1598.1 379.767   1617.0 379.767   1635.9 380.349
        1654.8 381.368   1673.8 382.533   1692.7 383.261   1711.6 382.969   1730.5 382.387
        1749.4 381.805   1768.3 381.223   1787.2 380.786   1806.1 380.932   1825.1 380.932
        1844.0 380.495   1862.9 380.058   1881.8 379.767   1900.7 379.913   1919.6 380.058
        1938.5 380.058   1957.4 379.476   1976.4 378.894   1995.3 379.185   2014.2 379.476
        2033.1 379.767   2052.0 380.204   2070.9 380.640   2089.8 380.932   2108.7 381.077
        2127.7 381.223   2146.6 381.514   2165.5 381.805   2184.4 382.096   2203.3 381.659
        2222.2 381.368   2241.1 381.223   2260.0 381.514   2279.0 381.514   2297.9 381.223
        2316.8 380.932   2335.7 380.932   2354.6 381.223   2373.5 381.659   2392.4 382.387
        2411.3 383.552   2430.3 384.716   2449.2 384.716   2468.1 383.843   2487.0 382.824
        2505.9 382.387   2524.8 381.951   2543.7 381.368   2562.6 380.932   2581.6 380.640
        2600.5 380.495   2619.4 380.349   2638.3 380.349   2657.2 380.349   2676.1 380.640
        2695.0 380.495   2713.9 379.767   2732.9 379.622   2751.8 380.058   2770.7 380.640
        2789.6 380.932   2808.5 380.932   2827.4 380.640   2846.3 380.495   2865.2 380.349
        2884.2 380.349   2903.1 380.640   2922.0 381.077   2940.9 381.514   2959.8 381.223
        2978.7 380.786   2997.6 380.204   3016.5 379.767   3035.5 379.476   3054.4 379.913
        3073.3 380.495   3092.2 380.640   3111.1 380.640   3130.0 380.640   3148.9 380.640
        3167.8 380.640   3186.8 380.640   3205.7 381.223   3224.6 381.805   3243.5 381.514
        3262.4 380.786   3281.3 380.058   3300.2 380.640   3319.1 381.659   3338.1 382.096
        3357.0 381.805   3375.9 381.659   3394.8 380.932   3413.7 380.058   3432.6 380.204
        3451.5 380.495   3470.4 381.077   3489.4 381.514   3508.3 382.387   3527.2 382.969
        3546.1 382.969   3565.0 381.951   3583.9 381.223   3602.8 380.932   3621.7 380.932
        3640.7 381.368   3659.6 382.824   3678.5 383.115   3697.4 382.533   3716.3 382.096
        3735.2 381.805   3754.1 382.242   3773.0 382.678   3792.0 382.824   3810.9 381.951
        3829.8 381.368   3848.7 381.223   3867.6 381.223   3886.5 381.223   3905.4 380.932
        3924.3 381.223   3943.3 381.951   3962.2 382.824   3981.1 383.261   4000.0 382.533
        4018.9 381.805   4037.8 381.077   4056.7 381.368   4075.7 381.951   4094.6 381.659
        4113.5 381.223   4132.4 380.932   4151.3 381.368   4170.2 381.951   4189.1 381.659
        4208.0 381.223   4227.0 380.786   4245.9 380.786   4264.8 380.932   4283.7 381.223
        4302.6 381.368   4321.5 381.659   4340.4 381.951   4359.3 382.242   4378.3 382.387
        4397.2 382.387   4416.1 382.387   4435.0 382.387   4453.9 382.678   4472.8 382.969
        4491.7 382.824   4510.6 382.533   4529.6 381.951   4548.5 381.805   4567.4 381.659
        4586.3 381.368   4605.2 380.786   4624.1 380.204   4643.0 379.767   4661.9 380.058
        4680.9 380.495   4699.8 381.077   4718.7 381.659   4737.6 381.951   4756.5 381.805
        4775.4 381.514   4794.3 381.223   4813.2 380.932   4832.2 381.077   4851.1 381.514
        4870.0 382.387   4888.9 382.824   4907.8 383.115   4926.7 383.406   4945.6 383.843
        4964.5 384.425   4983.5 384.279   5002.4 382.969   5021.3 381.514   5040.2 381.223
        5059.1 381.223   5078.0 381.368   5096.9 382.096   5115.8 382.824   5134.8 383.552
        5153.7 382.678   5172.6 381.514   5191.5 380.786   5229.3 381.223   5323.9 381.077
        5399.5 383.406   5418.4 384.571   5437.4 384.862   5456.3 383.406   5475.2 382.387
        5494.1 381.514   5513.0 381.659   5531.9 381.951   5550.8 382.096   5569.7 382.387
        5588.7 382.678   5607.6 382.969   5626.5 383.261   5645.4 383.115   5664.3 382.678
        5683.2 382.242   5702.1 381.951   5758.9 382.387   5777.8 382.387   5834.5 379.913
        5872.3 382.824   5891.3 383.406   5910.2 382.969   5929.1 382.242   5985.8 380.786
        6042.6 382.242   6061.5 382.533   6080.4 382.969   6099.3 382.678   6118.2 382.387
        6250.6 381.077   6269.5 380.786   6364.1 381.077   6383.0 380.349   6401.9 380.495
        6420.8 381.077   6439.7 382.387   6458.6 382.678   6477.5 383.115   6496.5 383.115
        6515.4 382.824   6572.1 381.368   6591.0 381.368   6609.9 381.368   6647.8 380.204
        6666.7 379.767   6685.6 379.767   6704.5 379.913   6723.4 380.495   6742.3 380.058
        6761.2 379.185   6780.1 378.894   6799.1 379.476   6818.0 381.077   6836.9 381.368
        6988.2 382.096   7044.9 380.495   7063.8 380.204   7082.7 380.058   7101.7 379.767
        7120.6 379.767   7139.5 380.204   7158.4 381.077   7196.2 382.242   7215.1 382.533
        7234.0 382.824   7253.0 382.678   7271.9 380.058   7290.8 380.204   7328.6 382.387
        7347.5 382.387   7517.7 380.204   7536.6 380.349   7593.4 381.368   7631.2 380.786
        7669.0 381.077   7858.2 379.622   7877.1 379.622
    """,
    (5, 'middle', 'measurements'): """
        200.6 300.348   247.9 308.879   276.7 305.725   323.5 310.044   394.1 311.208
        470.9 312.373   547.2 313.246   621.5 313.974   697.8 314.993   774.0 315.575
        847.0 316.739   925.1 318.486   1003.1 319.942   1066.7 321.397   1151.7 324.745
        1217.0 325.764   1304.7 326.346   1380.1 328.821   1446.4 330.422   1536.9 331.587
        1604.1 333.624   1677.0 335.371   1755.8 336.827   1826.8 338.574   1903.5 340.320
        1984.1 341.776   2057.1 343.231   2129.9 344.396   2213.8 345.706   2282.2 347.016
        2360.4 348.180   2432.3 349.636   2510.2 350.801   2585.2 351.674   2658.4 352.547
        2735.5 353.421   2804.2 354.440   2884.4 355.459   2960.8 356.041   3042.5 357.060
        3112.1 358.079   3183.8 358.952   3264.8 358.952   3345.0 360.116   3406.7 361.135
        3487.1 362.009   3570.1 362.591   3644.7 363.901   3718.9 364.483   3786.4 365.357
        3875.4 365.939   3945.0 368.122   4024.1 369.723   4088.3 369.723   4173.5 371.179
        4247.5 372.344   4317.1 373.217   4397.1 374.090   4471.3 375.255   4550.1 375.837
        4621.7 376.710   4698.1 376.710   4774.6 377.584   4850.5 377.875   4923.6 378.166
        5002.1 378.457   5074.5 378.748   5150.9 378.748   5224.8 379.039   5301.9 379.185
        5377.4 379.185   5453.2 379.330   5528.3 379.622   5603.8 379.622   5679.2 379.622
        5754.7 379.622   5829.4 379.476   5905.7 379.622   5981.1 379.622   6057.9 379.622
        6129.6 379.913   6208.6 380.204   6283.0 379.913   6353.5 379.913   6435.2 379.913
        6510.5 380.204   6584.9 380.204   6660.4 380.058   6732.3 380.058   6812.4 380.204
        6885.7 380.204   6962.3 380.058   7039.6 379.913   7112.4 379.476   7190.9 380.058
        7256.9 379.913   7342.0 380.058   7413.7 379.913   7488.5 379.913   7568.9 379.913
        7642.9 379.913   7717.0 380.058   7792.5 380.204   7843.4 379.622   7893.3 380.204
        7962.3 379.913   8000.0 380.204
    """,
    (5, 'middle', 'published_model'): """
        84.9 300.000   103.8 300.146   122.6 300.582   141.5 300.873   160.4 301.892
        179.2 303.348   198.1 305.095   217.0 305.968   235.8 307.132   254.7 308.006
        273.6 310.335   292.5 311.936   311.3 312.373   330.2 312.664   349.1 312.955
        367.9 313.100   386.8 314.410   405.7 314.410   424.5 314.556   443.4 314.556
        462.3 314.556   481.1 315.429   500.0 315.429   518.9 315.429   537.7 315.575
        556.6 315.721   575.5 315.866   594.3 316.012   613.2 316.012   632.1 316.157
        650.9 316.303   669.8 316.012   707.5 317.031   726.4 317.031   745.3 317.031
        764.2 317.031   783.0 317.031   801.9 317.176   820.8 317.613   839.6 317.613
        858.5 317.904   877.4 318.195   896.2 318.486   915.1 318.777   934.0 319.068
        952.8 319.214   971.7 319.360   990.6 320.815   1009.4 320.670   1028.3 320.670
        1047.2 322.271   1066.0 322.271   1084.9 322.416   1103.8 322.707   1122.6 323.290
        1141.5 323.581   1160.4 323.872   1179.2 323.581   1198.1 325.328   1217.0 325.328
        1235.8 325.619   1254.7 326.055   1273.6 327.365   1292.5 327.511   1311.3 328.093
        1330.2 328.530   1349.1 328.675   1367.9 330.131   1386.8 330.568   1405.7 330.422
        1424.5 330.422   1443.4 331.878   1462.3 331.878   1481.1 332.169   1500.0 332.606
        1518.9 332.897   1537.7 333.333   1556.6 334.207   1575.5 335.080   1594.3 335.080
        1613.2 335.080   1632.1 336.827   1650.9 336.972   1669.8 336.972   1688.7 337.409
        1707.5 337.700   1726.4 338.137   1745.3 338.137   1764.2 338.282   1783.0 339.884
        1801.9 339.884   1820.8 339.884   1839.6 340.757   1858.5 341.339   1877.4 341.776
        1896.2 342.067   1915.1 342.358   1934.0 342.649   1952.8 342.940   1971.7 342.940
        1990.6 344.396   2009.4 344.541   2028.3 344.541   2047.2 344.541   2084.9 345.852
        2103.8 345.852   2122.6 345.997   2141.5 346.434   2160.4 346.725   2179.2 347.016
        2198.1 347.162   2217.0 347.162   2235.8 348.763   2254.7 348.908   2273.6 348.908
        2292.5 348.763   2311.3 349.927   2330.2 350.073   2349.1 350.364   2367.9 350.655
        2386.8 350.946   2405.7 351.237   2424.5 351.383   2443.4 351.528   2462.3 351.383
        2481.1 352.693   2500.0 352.984   2518.9 353.130   2537.7 352.984   2556.6 353.275
        2575.5 354.148   2594.3 354.148   2613.2 354.003   2632.1 354.294   2650.9 354.440
        2669.8 354.440   2688.7 354.731   2707.5 354.731   2726.4 355.022   2745.3 355.022
        2764.2 355.022   2783.0 355.895   2801.9 356.041   2820.8 355.895   2839.6 356.041
        2858.5 355.895   2877.4 357.351   2896.2 357.205   2915.1 357.060   2934.0 357.060
        2952.8 357.351   2971.7 357.351   2990.6 357.642   3009.4 357.933   3028.3 358.079
        3047.2 358.079   3066.0 358.079   3084.9 359.389   3103.8 359.389   3122.6 359.389
        3141.5 359.534   3198.1 360.408   3217.0 359.971   3235.8 359.971   3254.7 360.116
        3273.6 360.408   3292.5 360.844   3311.3 360.990   3330.2 361.281   3349.1 361.281
        3386.8 362.445   3405.7 362.300   3424.5 362.300   3443.4 362.300   3500.0 363.319
        3518.9 363.464   3537.7 363.610   3556.6 363.901   3575.5 364.192   3594.3 364.483
        3613.2 364.629   3632.1 364.774   3688.7 365.357   3707.5 365.502   3726.4 365.502
        3745.3 365.357   3783.0 366.812   3801.9 366.521   3820.8 366.667   3839.6 366.958
        3858.5 367.249   3877.4 367.686   3896.2 367.831   3915.1 367.977   3934.0 367.831
        3971.7 368.705   3990.6 368.850   4009.4 368.705   4028.3 368.996   4047.2 370.451
        4066.0 370.451   4084.9 370.742   4103.8 371.179   4122.6 371.616   4141.5 371.761
        4160.4 371.907   4179.2 371.907   4198.1 373.362   4217.0 373.508   4235.8 373.362
        4254.7 373.362   4273.6 374.672   4292.5 374.672   4311.3 374.818   4330.2 374.964
        4349.1 375.255   4367.9 375.400   4386.8 375.691   4405.7 375.837   4424.5 375.983
        4443.4 375.983   4462.3 376.856   4481.1 376.856   4500.0 377.001   4518.9 377.147
        4537.7 377.293   4556.6 377.438   4575.5 378.166   4594.3 378.166   4613.2 378.166
        4632.1 378.311   4650.9 378.311   4669.8 378.311   4688.7 378.311   4707.5 378.603
        4726.4 378.603   4745.3 378.748   4764.2 378.748   4820.8 379.330   4839.6 379.476
        4858.5 379.330   4877.4 379.185   4896.2 379.622   4915.1 379.767   4934.0 379.767
        4952.8 379.913   4971.7 380.058   4990.6 380.204   5009.4 380.349   5028.3 380.349
        5047.2 380.349   5066.0 380.349   5084.9 380.349   5103.8 380.204   5122.6 380.204
        5141.5 380.786   5160.4 380.640   5179.2 380.349   5198.1 380.495   5217.0 380.495
        5235.8 380.786   5273.6 380.932   5292.5 380.932   5311.3 380.786   5330.2 380.495
        5349.1 380.786   5367.9 380.640   5386.8 381.077   5405.7 381.223   5424.5 381.223
        5443.4 381.223   5462.3 381.077   5500.0 380.932   5518.9 380.932   5537.7 381.077
        5556.6 381.223   5575.5 381.223   5632.1 381.514   5650.9 381.514   5669.8 381.514
        5688.7 381.368   5707.5 381.368   5726.4 381.223   5745.3 381.223   5764.2 381.368
        5783.0 381.368   5877.4 381.659   5896.2 381.514   5915.1 381.514   5934.0 381.223
        5952.8 381.805   5990.6 381.951   6009.4 381.659   6028.3 381.805   6047.2 381.223
        6066.0 381.514   6084.9 381.659   6103.8 381.659   6122.6 381.368   6141.5 381.659
        6160.4 381.659   6179.2 381.659   6198.1 381.951   6254.7 381.659   6273.6 381.659
        6292.5 381.659   6311.3 381.659   6367.9 381.659   6386.8 381.659   6405.7 381.659
        6424.5 381.951   6443.4 381.368   6462.3 381.659   6481.1 381.805   6500.0 381.805
        6518.9 381.514   6537.7 382.242   6556.6 382.096   6575.5 382.096   6594.3 382.096
        6613.2 382.242   6632.1 382.096   6650.9 381.659   6726.4 381.659   6745.3 381.659
        6764.2 381.659   6783.0 381.659   6801.9 381.659   6858.5 381.951   6877.4 381.805
        6896.2 381.659   6915.1 381.659   6934.0 381.805   6952.8 381.951   6971.7 381.368
        6990.6 381.514   7028.3 381.659   7047.2 381.659   7103.8 381.514   7122.6 381.514
        7141.5 381.514   7160.4 381.659   7217.0 381.659   7235.8 381.659   7254.7 381.368
        7273.6 381.805   7292.5 381.659   7311.3 381.805   7330.2 381.368   7349.1 381.514
        7367.9 381.951   7386.8 381.659   7405.7 381.659   7462.3 381.659   7481.1 381.659
        7500.0 381.659   7518.9 381.659   7537.7 381.659   7556.6 381.659   7594.3 381.951
        7613.2 381.659   7632.1 381.659   7650.9 381.659   7669.8 381.659   7688.7 381.659
        7707.5 381.659   7726.4 381.659   7745.3 381.805   7764.2 381.805   7783.0 381.951
        7801.9 381.805   7839.6 381.659   7858.5 381.659   7877.4 381.659   7896.2 381.659
        7915.1 381.659   7971.7 381.659   7990.6 381.659   8000.0 381.514
    """,
    (5, 'middle', 'gas'): """
        47.2 321.252   66.0 320.815   84.9 325.619   103.8 337.991   122.6 349.199
        141.5 363.755   160.4 373.071   179.2 383.261   198.1 388.355   217.0 392.576
        235.8 394.469   254.7 391.849   273.6 388.501   292.5 384.862   311.3 382.533
        330.2 380.204   349.1 378.748   367.9 378.457   386.8 379.185   405.7 379.767
        424.5 380.495   443.4 380.786   462.3 380.932   481.1 380.932   500.0 380.495
        518.9 379.767   537.7 379.476   556.6 379.767   575.5 380.058   594.3 380.495
        613.2 381.077   632.1 381.659   650.9 381.951   669.8 382.387   688.7 382.533
        707.5 382.387   726.4 382.242   745.3 382.678   764.2 383.115   783.0 382.533
        801.9 381.223   820.8 379.767   839.6 379.039   858.5 379.330   877.4 379.913
        896.2 380.786   915.1 381.514   934.0 382.096   952.8 382.242   971.7 382.096
        990.6 381.951   1009.4 381.514   1028.3 380.932   1047.2 380.349   1066.0 379.767
        1084.9 379.767   1103.8 380.349   1122.6 381.077   1141.5 381.368   1160.4 381.514
        1179.2 381.659   1198.1 381.805   1217.0 381.951   1235.8 382.096   1254.7 381.659
        1273.6 381.368   1292.5 381.805   1311.3 382.387   1330.2 382.678   1349.1 381.223
        1367.9 380.058   1386.8 380.932   1405.7 382.242   1424.5 383.406   1443.4 383.261
        1462.3 382.096   1481.1 381.368   1500.0 380.932   1518.9 381.077   1537.7 380.786
        1556.6 380.495   1575.5 379.913   1594.3 379.767   1613.2 379.913   1632.1 380.640
        1650.9 381.805   1669.8 382.824   1688.7 383.261   1707.5 383.115   1726.4 382.824
        1745.3 382.242   1764.2 381.368   1783.0 380.786   1801.9 380.932   1820.8 381.077
        1839.6 380.786   1858.5 380.204   1877.4 379.767   1896.2 379.913   1915.1 380.058
        1934.0 380.058   1952.8 379.622   1971.7 379.185   1990.6 378.894   2009.4 379.330
        2028.3 379.767   2047.2 380.058   2066.0 380.349   2084.9 380.640   2103.8 380.932
        2122.6 381.223   2141.5 381.514   2160.4 381.805   2179.2 382.096   2198.1 381.805
        2217.0 381.514   2235.8 381.223   2254.7 381.223   2273.6 381.514   2292.5 381.223
        2311.3 380.932   2330.2 380.786   2349.1 381.077   2367.9 381.951   2386.8 382.824
        2405.7 383.988   2424.5 385.007   2443.4 385.007   2462.3 384.279   2481.1 383.552
        2500.0 382.678   2518.9 382.096   2537.7 381.514   2556.6 381.223   2575.5 380.932
        2594.3 380.640   2613.2 380.349   2632.1 380.349   2650.9 380.495   2669.8 380.640
        2688.7 380.495   2707.5 380.058   2726.4 379.622   2745.3 379.767   2764.2 380.349
        2783.0 380.932   2801.9 380.932   2820.8 380.786   2839.6 380.640   2858.5 380.349
        2877.4 380.495   2896.2 380.786   2915.1 381.368   2934.0 381.514   2952.8 381.223
        2971.7 380.932   2990.6 380.495   3009.4 379.913   3028.3 379.476   3047.2 379.767
        3066.0 380.204   3084.9 380.640   3103.8 380.640   3122.6 380.640   3141.5 380.640
        3160.4 380.640   3179.2 380.640   3198.1 381.077   3217.0 381.514   3235.8 381.951
        3254.7 381.223   3273.6 380.058   3292.5 380.349   3311.3 381.223   3330.2 381.805
        3349.1 381.951   3367.9 381.514   3386.8 381.077   3405.7 380.495   3424.5 379.913
        3443.4 379.913   3462.3 380.495   3481.1 380.786   3500.0 381.951   3518.9 382.678
        3537.7 382.969   3556.6 382.387   3575.5 381.659   3594.3 381.077   3613.2 380.786
        3632.1 381.368   3650.9 382.242   3669.8 382.969   3688.7 383.406   3707.5 382.824
        3726.4 382.242   3745.3 381.951   3764.2 382.533   3783.0 382.824   3801.9 382.242
        3820.8 381.659   3839.6 381.223   3858.5 381.223   3877.4 381.077   3896.2 380.932
        3915.1 380.932   3934.0 380.932   3952.8 381.659   3971.7 382.533   3990.6 383.115
        4009.4 382.242   4028.3 380.932   4047.2 381.077   4066.0 381.659   4084.9 381.951
        4103.8 381.368   4122.6 380.932   4141.5 381.223   4160.4 381.659   4179.2 381.951
        4198.1 381.805   4217.0 381.368   4235.8 380.932   4254.7 380.932   4273.6 381.223
        4292.5 381.223   4311.3 381.514   4330.2 381.514   4349.1 381.951   4367.9 382.387
        4386.8 382.533   4405.7 382.387   4424.5 382.242   4443.4 382.387   4462.3 382.533
        4481.1 382.969   4500.0 382.678   4518.9 382.096   4537.7 381.659   4556.6 381.659
        4575.5 381.659   4594.3 381.077   4613.2 380.349   4632.1 379.767   4650.9 379.913
        4669.8 380.058   4688.7 380.495   4707.5 380.932   4726.4 381.659   4745.3 381.951
        4764.2 381.659   4783.0 381.223   4801.9 380.932   4820.8 380.932   4839.6 381.077
        4858.5 381.951   4877.4 382.824   4896.2 383.115   4915.1 383.115   4934.0 383.261
        4952.8 383.697   4971.7 384.279   4990.6 384.571   5009.4 383.261   5028.3 381.805
        5047.2 381.223   5066.0 381.223   5084.9 381.514   5103.8 382.533   5122.6 383.406
        5141.5 382.969   5160.4 381.951   5179.2 381.514   5198.1 380.786   5217.0 381.077
        5235.8 381.077   5254.7 380.932   5311.3 380.786   5330.2 381.077   5349.1 381.077
        5367.9 381.951   5386.8 382.678   5405.7 383.843   5424.5 385.298   5443.4 385.153
        5462.3 383.843   5481.1 382.387   5500.0 381.514   5518.9 381.659   5537.7 381.951
        5556.6 382.096   5575.5 382.387   5594.3 382.824   5613.2 383.406   5632.1 383.261
        5650.9 382.824   5669.8 382.533   5688.7 382.242   5764.2 382.387   5783.0 382.387
        5801.9 380.786   5820.8 380.932   5839.6 380.640   5858.5 382.387   5877.4 383.406
        5896.2 383.115   5915.1 382.533   5934.0 382.242   5952.8 381.223   5971.7 380.932
        5990.6 380.786   6009.4 380.786   6028.3 381.077   6047.2 382.242   6066.0 382.533
        6084.9 382.824   6103.8 382.678   6122.6 382.242   6217.0 381.368   6235.8 381.368
        6292.5 380.786   6330.2 381.514   6349.1 381.514   6443.4 382.242   6462.3 382.533
        6481.1 383.115   6500.0 383.115   6518.9 382.969   6537.7 381.514   6556.6 381.368
        6575.5 381.368   6688.7 379.913   6745.3 380.495   6764.2 378.748   6783.0 378.603
        6801.9 378.894   6839.6 381.514   6858.5 381.368   6990.6 382.096   7122.6 379.913
        7179.2 381.514   7198.1 381.951   7217.0 382.387   7235.8 382.824   7254.7 382.678
        7292.5 380.349   7330.2 382.387   7349.1 382.387   7386.8 381.077   7575.5 381.514
        7594.3 381.368   7613.2 381.077   7801.9 381.368   7820.8 381.077   7877.4 379.476
    """,
    (5, 'rate_time', 'measurements'): """
        0.0 0.09211   21.3 0.02975   21.3 0.02608   35.5 0.02751   63.8 0.03240
        63.8 0.01304   92.2 0.01956   120.6 0.05767   120.6 0.00734   134.8 0.05910
        163.1 0.03179   191.5 0.04443   205.7 0.09822   205.7 0.05013   205.7 0.04687
        205.7 0.03872   248.2 0.06827   276.6 0.08111   283.7 0.07703   290.8 0.10515
        319.1 0.09211   319.1 0.07092   375.9 0.11840   375.9 0.08803   375.9 0.08518
        418.4 0.10271   418.4 0.08967   418.4 0.06643   446.8 0.10148   446.8 0.09557
        461.0 0.09700   489.4 0.13735   489.4 0.11147   517.7 0.09333   531.9 0.11656
        539.0 0.09741   546.1 0.11779   560.3 0.11086   588.7 0.11493   588.7 0.10189
        631.2 0.11738   631.2 0.11371   638.3 0.09007   659.6 0.08844   673.8 0.08763
        692.7 0.10583   716.3 0.09333   758.9 0.10597   758.9 0.09741   801.4 0.08946
        815.6 0.07295   822.7 0.09130   844.0 0.11575   844.0 0.09456   844.0 0.07988
        872.3 0.11697   872.3 0.08803   886.5 0.07907   907.8 0.09354   914.9 0.08457
        932.6 0.08956   985.8 0.06032   1028.4 0.09537   1028.4 0.07662   1042.6 0.08213
        1056.7 0.07377   1085.1 0.07744   1106.4 0.09130   1106.4 0.06684   1141.8 0.08640
        1170.2 0.06562   1198.6 0.09130   1198.6 0.08396   1212.8 0.07560   1241.1 0.07214
        1269.5 0.06643   1297.9 0.07988   1297.9 0.06888   1312.1 0.08865   1312.1 0.06358
        1340.4 0.06548   1354.6 0.07907   1383.0 0.06236   1411.3 0.08661   1411.3 0.07295
        1425.5 0.05543   1446.8 0.07418   1453.9 0.07785   1453.9 0.07092   1501.2 0.05849
        1505.9 0.06793   1524.8 0.10067   1539.0 0.05319   1574.5 0.09333   1595.7 0.06888
        1595.7 0.04687   1624.1 0.07907   1624.1 0.06358   1638.3 0.09456   1638.3 0.07031
        1666.7 0.05502   1666.7 0.04320   1695.0 0.07622   1709.2 0.07540   1709.2 0.05217
        1732.9 0.06725   1737.6 0.06358   1780.1 0.07092   1794.3 0.06236   1808.5 0.05991
        1851.1 0.05951   1879.4 0.06440   1893.6 0.05584   1907.8 0.04687   1922.0 0.05808
        1936.2 0.05502   1950.4 0.06969   1964.5 0.05461   1985.8 0.06908   1992.9 0.05278
        2014.2 0.06745   2014.2 0.04504   2049.6 0.06154   2078.0 0.04769   2085.1 0.05278
        2092.2 0.05665   2106.4 0.02975   2120.6 0.06277   2134.8 0.03994   2156.0 0.05747
        2163.1 0.05278   2191.5 0.05421   2191.5 0.03383   2205.7 0.07662   2227.0 0.05135
        2234.0 0.04809   2255.3 0.04524   2257.7 0.05557   2297.9 0.05665   2319.1 0.04239
        2319.1 0.04809   2347.5 0.02710   2361.7 0.05726   2383.0 0.04320   2418.4 0.04972
        2432.6 0.04320   2448.8 0.05252   2461.0 0.03872   2517.7 0.03342   2524.8 0.04524
        2560.3 0.03301   2574.5 0.03994   2588.7 0.05135   2602.8 0.03261   2624.1 0.04575
        2645.4 0.03831   2659.6 0.04341   2687.9 0.03790   2723.4 0.04932   2730.5 0.04809
        2730.5 0.02568   2758.9 0.03750   2801.4 0.04585   2808.5 0.03342   2808.5 0.02996
        2815.6 0.05339   2844.0 0.04402   2844.0 0.03505   2844.0 0.02568   2865.2 0.04300
        2900.7 0.03220   2914.9 0.02119   2929.1 0.03953   2936.2 0.02527   2943.3 0.05074
        2957.4 0.04198   2957.4 0.02670   3028.4 0.04687   3049.6 0.02547   3070.9 0.03261
        3198.6 0.03648   3198.6 0.02975   3231.7 0.03804   3241.1 0.01426   3262.4 0.03240
        3262.4 0.02649   3283.7 0.03016   3312.1 0.04279   3326.2 0.02568   3340.4 0.03668
        3361.7 0.01712   3397.2 0.03342   3418.4 0.02323   3418.4 0.02608   3468.1 0.02282
        3503.5 0.03077   3524.8 0.01304   3539.0 0.01997   3581.6 0.02975   3624.1 0.01753
        3638.3 0.01100   3645.4 0.02507   3695.0 0.01956   3770.7 0.00992   3780.1 0.03913
        3780.1 0.02649   3794.3 0.01753   3851.1 0.02568   3865.2 0.01141   3879.4 0.01630
        3936.2 0.02201   3950.4 0.01793   3978.7 0.02038   4049.6 0.00571   4063.8 0.01528
        4106.4 0.01671   4120.6 0.02282   4120.6 0.00897   4134.8 0.03464   4163.1 0.00285
        4191.5 0.01671   4241.1 0.00795   4255.3 0.00000   4283.7 0.00408   4290.8 0.01060
        4290.8 0.00917   4305.0 0.03118   4340.4 0.00489   4361.7 0.01223   4375.9 0.02649
        4375.9 0.01304   4390.1 0.01712   4404.3 0.00937   4432.6 0.00571   4446.8 0.02160
        4446.8 0.01426   4517.7 0.01508   4517.7 0.00285   4546.1 0.00815   4588.7 0.00163
        4687.9 0.00387   4744.7 0.00754   4758.9 0.01019   4773.0 0.01304   4815.6 0.00408
        4844.0 0.01630   4877.1 0.00421   4893.6 0.00897   4914.9 0.00285   4943.3 0.02160
        4957.4 0.00693   5014.2 0.02323   5031.2 0.00269   5035.5 0.00000   5113.5 0.00489
        5120.6 0.00163   5127.7 0.00734   5212.8 0.00326   5312.1 0.00897   5383.0 0.00897
        5383.0 0.00000   5390.1 0.00245   5411.3 0.00489   5453.9 0.00672   5482.3 0.01019
        5510.6 0.00000   5524.8 0.00285   5609.9 0.00489   5645.4 0.00734   5652.5 0.01019
        5751.8 0.00285   5766.0 0.00408   5808.5 0.00448   5886.5 0.00285   5950.4 0.00000
        5971.6 0.01834
    """,
    (5, 'rate_time', 'published_model'): """
        7.1 0.02242   21.3 0.02180   35.5 0.02160   49.6 0.02160   63.8 0.02201
        78.0 0.02384   92.2 0.02771   106.4 0.03118   120.6 0.03444   134.8 0.04076
        148.9 0.04483   163.1 0.05135   177.3 0.05971   191.5 0.06480   205.7 0.07112
        219.9 0.07642   234.0 0.08213   248.2 0.08885   262.4 0.09333   276.6 0.09639
        290.8 0.09863   305.0 0.10087   319.1 0.10210   333.3 0.10352   347.5 0.10454
        361.7 0.10556   375.9 0.10658   390.1 0.10801   404.3 0.10943   418.4 0.11106
        432.6 0.11249   446.8 0.11473   461.0 0.11636   475.2 0.11738   489.4 0.11901
        503.5 0.12003   517.7 0.12084   531.9 0.12146   546.1 0.12207   560.3 0.12268
        574.5 0.12309   588.7 0.12309   602.8 0.12268   617.0 0.12186   631.2 0.12084
        645.4 0.12023   659.6 0.11921   673.8 0.11779   687.9 0.11656   702.1 0.11575
        716.3 0.11453   730.5 0.11330   744.7 0.11208   758.9 0.11106   773.0 0.11004
        787.2 0.10923   801.4 0.10841   815.6 0.10760   829.8 0.10597   844.0 0.10475
        858.2 0.10352   872.3 0.10230   886.5 0.10108   900.7 0.10006   914.9 0.09863
        929.1 0.09761   943.3 0.09639   957.4 0.09537   971.6 0.09456   985.8 0.09333
        1000.0 0.09231   1014.2 0.09130   1028.4 0.09028   1042.6 0.08885   1056.7 0.08803
        1070.9 0.08702   1085.1 0.08620   1099.3 0.08518   1113.5 0.08396   1127.7 0.08335
        1141.8 0.08274   1156.0 0.08213   1170.2 0.08151   1184.4 0.08111   1198.6 0.08029
        1212.8 0.07948   1227.0 0.07886   1241.1 0.07805   1255.3 0.07723   1269.5 0.07601
        1283.7 0.07560   1297.9 0.07479   1312.1 0.07418   1326.2 0.07316   1340.4 0.07214
        1354.6 0.07153   1368.8 0.07071   1383.0 0.06990   1397.2 0.06908   1411.3 0.06868
        1425.5 0.06806   1439.7 0.06725   1453.9 0.06664   1468.1 0.06603   1482.3 0.06521
        1496.5 0.06480   1510.6 0.06440   1524.8 0.06378   1539.0 0.06338   1553.2 0.06277
        1567.4 0.06236   1581.6 0.06195   1595.7 0.06154   1609.9 0.06114   1624.1 0.06073
        1638.3 0.06012   1652.5 0.05971   1666.7 0.05889   1680.9 0.05849   1695.0 0.05767
        1709.2 0.05686   1723.4 0.05645   1737.6 0.05624   1751.8 0.05584   1766.0 0.05543
        1780.1 0.05502   1794.3 0.05461   1808.5 0.05421   1822.7 0.05360   1836.9 0.05319
        1851.1 0.05258   1865.2 0.05217   1879.4 0.05135   1893.6 0.05074   1907.8 0.05013
        1922.0 0.04993   1936.2 0.04932   1950.4 0.04891   1964.5 0.04870   1978.7 0.04850
        1992.9 0.04809   2007.1 0.04769   2021.3 0.04728   2035.5 0.04687   2049.6 0.04646
        2063.8 0.04606   2078.0 0.04565   2092.2 0.04524   2106.4 0.04483   2120.6 0.04443
        2134.8 0.04422   2148.9 0.04361   2163.1 0.04320   2177.3 0.04279   2191.5 0.04239
        2205.7 0.04198   2219.9 0.04178   2234.0 0.04096   2248.2 0.04055   2262.4 0.03994
        2276.6 0.03933   2290.8 0.03892   2305.0 0.03852   2319.1 0.03831   2333.3 0.03790
        2347.5 0.03770   2361.7 0.03770   2375.9 0.03729   2390.1 0.03729   2404.3 0.03689
        2418.4 0.03668   2432.6 0.03627   2446.8 0.03607   2461.0 0.03587   2475.2 0.03566
        2489.4 0.03587   2503.5 0.03566   2517.7 0.03546   2531.9 0.03525   2546.1 0.03525
        2560.3 0.03485   2574.5 0.03485   2588.7 0.03444   2602.8 0.03444   2617.0 0.03403
        2631.2 0.03403   2645.4 0.03362   2659.6 0.03342   2673.8 0.03322   2687.9 0.03322
        2702.1 0.03322   2716.3 0.03322   2730.5 0.03301   2744.7 0.03281   2758.9 0.03261
        2773.0 0.03220   2787.2 0.03199   2801.4 0.03179   2815.6 0.03159   2829.8 0.03118
        2844.0 0.03118   2858.2 0.03077   2872.3 0.03016   2886.5 0.02996   2900.7 0.02975
        2914.9 0.02934   2929.1 0.02914   2943.3 0.02914   2957.4 0.02873   2971.6 0.02873
        2985.8 0.02833   3000.0 0.02833   3014.2 0.02792   3028.4 0.02792   3042.6 0.02751
        3056.7 0.02751   3070.9 0.02710   3085.1 0.02690   3099.3 0.02649   3113.5 0.02608
        3127.7 0.02588   3141.8 0.02568   3156.0 0.02547   3170.2 0.02527   3184.4 0.02527
        3198.6 0.02486   3212.8 0.02445   3227.0 0.02425   3241.1 0.02405   3255.3 0.02364
        3269.5 0.02344   3283.7 0.02323   3297.9 0.02282   3312.1 0.02242   3326.2 0.02201
        3340.4 0.02160   3354.6 0.02140   3368.8 0.02099   3383.0 0.02079   3397.2 0.02038
        3411.3 0.02017   3425.5 0.01997   3439.7 0.01956   3453.9 0.01936   3468.1 0.01895
        3482.3 0.01875   3496.5 0.01834   3510.6 0.01793   3524.8 0.01753   3539.0 0.01732
        3553.2 0.01712   3567.4 0.01691   3581.6 0.01651   3595.7 0.01630   3609.9 0.01610
        3624.1 0.01569   3638.3 0.01569   3652.5 0.01549   3666.7 0.01508   3680.9 0.01447
        3695.0 0.01426   3709.2 0.01365   3723.4 0.01345   3737.6 0.01284   3751.8 0.01263
        3766.0 0.01223   3780.1 0.01182   3794.3 0.01141   3808.5 0.01100   3822.7 0.01039
        3836.9 0.00978   3851.1 0.00937   3865.2 0.00897   3879.4 0.00856   3893.6 0.00815
        3907.8 0.00774   3922.0 0.00713   3936.2 0.00672   3950.4 0.00611   3964.5 0.00571
        3978.7 0.00509   3992.9 0.00428   4007.1 0.00367   4021.3 0.00306   4035.5 0.00245
        4049.6 0.00163   4063.8 0.00102   4078.0 0.00061   4092.2 0.00041   4106.4 0.00020
        4120.6 0.00000   4134.8 0.00000   4148.9 0.00020   4163.1 0.00020   4177.3 0.00000
        4191.5 0.00020   4205.7 0.00020   4219.9 0.00000   4234.0 0.00000   4248.2 0.00000
        4262.4 0.00000   4276.6 0.00000   4290.8 0.00000   4305.0 0.00000   4319.1 0.00000
        4333.3 0.00000   4347.5 0.00000   4361.7 0.00000   4375.9 0.00000   4390.1 0.00000
        4404.3 0.00000   4418.4 0.00000   4432.6 0.00000   4446.8 0.00000   4461.0 0.00000
        4475.2 0.00000   4489.4 0.00000   4503.5 0.00000   4517.7 0.00000   4531.9 0.00000
        4546.1 0.00000   4560.3 0.00000   4574.5 0.00000   4588.7 0.00000   4602.8 0.00000
        4617.0 0.00000   4631.2 0.00000   4645.4 0.00000   4659.6 0.00000   4673.8 0.00000
        4687.9 0.00000   4702.1 0.00000   4716.3 0.00000   4730.5 0.00000   4744.7 0.00000
        4758.9 0.00000   4773.0 0.00000   4787.2 0.00000   4801.4 0.00000   4815.6 0.00000
        4829.8 0.00000   4844.0 0.00000   4858.2 0.00000   4872.3 0.00020   4886.5 0.00020
        4900.7 0.00000   4914.9 0.00000   4929.1 0.00000   4943.3 0.00000   4957.4 0.00000
        4971.6 0.00000   4985.8 0.00000   5000.0 0.00000   5014.2 0.00000   5028.4 0.00000
        5042.6 0.00000   5056.7 0.00000   5070.9 0.00000   5085.1 0.00000   5099.3 0.00000
        5113.5 0.00000   5127.7 0.00000   5141.8 0.00000   5156.0 0.00000   5170.2 0.00000
        5184.4 0.00000   5198.6 0.00000   5212.8 0.00000   5227.0 0.00000   5241.1 0.00000
        5255.3 0.00000   5269.5 0.00000   5283.7 0.00000   5297.9 0.00000   5312.1 0.00000
        5326.2 0.00000   5340.4 0.00000   5354.6 0.00000   5368.8 0.00000   5383.0 0.00000
        5397.2 0.00000   5411.3 0.00000   5425.5 0.00000   5439.7 0.00000   5453.9 0.00000
        5468.1 0.00000   5482.3 0.00000   5496.5 0.00000   5510.6 0.00000   5524.8 0.00000
        5539.0 0.00000   5553.2 0.00000   5567.4 0.00000   5581.6 0.00000   5595.7 0.00000
        5609.9 0.00000   5624.1 0.00000   5638.3 0.00000   5652.5 0.00000   5666.7 0.00000
        5680.9 0.00000   5695.0 0.00000   5709.2 0.00000   5723.4 0.00000   5737.6 0.00000
        5751.8 0.00000   5766.0 0.00000   5780.1 0.00000   5794.3 0.00000   5808.5 0.00000
        5822.7 0.00000   5836.9 0.00000   5851.1 0.00000   5865.2 0.00000   5879.4 0.00000
        5893.6 0.00000   5907.8 0.00000   5922.0 0.00000   5936.2 0.00000   5950.4 0.00000
        5964.5 0.00000   5978.7 0.00000   5992.9 0.00000
    """,
    (5, 'rate_moisture', 'measurements'): """
        0.00 0.00530   0.00 0.01291   0.00 0.02242   0.00 0.00000   0.88 0.01753
        1.47 0.02649   2.65 0.03098   2.65 0.00000   3.33 0.00477   3.44 0.00815
        3.83 0.01141   4.42 0.03464   4.42 0.02201   5.60 0.01365   10.32 0.01039
        10.91 0.02690   10.91 0.01793   11.50 0.03913   13.27 0.01100   15.62 0.02975
        16.21 0.01304   17.39 0.03077   18.57 0.02445   18.57 0.02038   19.75 0.03383
        20.93 0.01712   22.11 0.04279   22.41 0.03668   23.29 0.03301   23.88 0.02608
        23.88 0.01426   25.06 0.03729   26.24 0.02975   26.83 0.02527   30.37 0.03546
        30.37 0.03057   32.13 0.04687   32.72 0.03220   32.72 0.02649   34.49 0.04157
        35.08 0.05095   35.08 0.03953   35.08 0.02119   36.85 0.04279   37.74 0.02568
        38.03 0.04402   38.03 0.03464   38.42 0.03125   38.62 0.05339   39.80 0.04606
        40.39 0.03940   40.98 0.03261   42.75 0.04850   42.75 0.03383   42.75 0.02568
        44.81 0.04483   46.29 0.03750   48.64 0.05135   49.23 0.03913   49.53 0.04504
        50.41 0.03383   51.59 0.04646   51.59 0.03831   52.77 0.05258   53.36 0.04932
        54.25 0.03872   54.54 0.04279   55.13 0.05258   55.13 0.03587   56.31 0.03913
        56.60 0.04993   57.49 0.04320   58.08 0.02710   58.67 0.05706   60.44 0.04218
        61.03 0.05665   61.03 0.05217   62.21 0.05543   62.21 0.04341   63.38 0.04524
        63.97 0.04809   65.15 0.07662   65.74 0.05461   65.74 0.03383   67.32 0.05108
        68.10 0.05747   69.28 0.03994   69.87 0.06297   69.87 0.02975   71.93 0.05757
        72.23 0.04728   72.82 0.06684   72.82 0.05278   73.41 0.04687   74.59 0.06154
        75.47 0.05278   75.77 0.06766   75.77 0.04544   76.95 0.06888   78.71 0.05502
        78.71 0.05135   79.89 0.06969   80.19 0.05787   81.66 0.06358   82.25 0.05624
        82.84 0.06501   82.84 0.04687   84.61 0.05951   86.38 0.05502   88.74 0.06114
        88.74 0.06032   89.62 0.07092   90.51 0.05624   90.51 0.05421   92.57 0.06358
        92.57 0.05237   94.34 0.07560   94.63 0.06603   94.63 0.05828   95.22 0.04320
        96.40 0.05502   97.58 0.05665   98.76 0.09456   99.35 0.07907   100.53 0.06888
        101.12 0.04687   102.30 0.06317   103.48 0.09333   104.85 0.05312   106.43 0.10067
        106.72 0.05787   108.20 0.07010   108.20 0.06766   109.38 0.05951   109.96 0.07459
        110.85 0.06766   111.54 0.07757   112.32 0.07194   112.91 0.07295   112.91 0.05543
        114.09 0.08661   114.98 0.06786   115.86 0.06949   115.86 0.06236   117.04 0.07907
        117.92 0.06562   118.81 0.07459   119.99 0.08865   120.87 0.06358   121.17 0.07173
        121.76 0.07988   122.94 0.06888   123.82 0.06643   124.12 0.07703   125.59 0.07214
        127.36 0.07601   128.83 0.08396   130.60 0.08437   130.60 0.06562   133.25 0.08043
        135.32 0.08600   135.61 0.09130   136.50 0.07744   137.68 0.06684   139.45 0.09130
        139.45 0.08192   141.41 0.08858   141.51 0.07438   143.57 0.08253   144.16 0.09537
        144.16 0.07703   147.11 0.06032   147.41 0.09048   149.47 0.08885   150.06 0.09822
        152.42 0.09333   152.42 0.08457   153.01 0.09048   154.19 0.08885   155.37 0.07907
        155.96 0.11697   157.13 0.08722   158.31 0.09456   158.90 0.07988   159.79 0.11575
        161.26 0.07295   161.85 0.09130   163.03 0.10556   163.62 0.09619   164.80 0.08926
        165.98 0.10617   167.75 0.09822   171.88 0.11229   171.88 0.09333   174.23 0.10576
        176.00 0.08763   176.59 0.08844   177.77 0.11697   178.36 0.09048   180.13 0.10230
        180.72 0.11371   181.31 0.10271   182.49 0.09007   183.67 0.11493   184.26 0.10026
        185.44 0.09619   187.21 0.11086   188.38 0.09741   189.56 0.11779   190.15 0.10230
        191.33 0.09333   193.10 0.09741   194.28 0.13735   195.46 0.08885   196.05 0.11167
        197.23 0.09007   198.41 0.09537   199.00 0.09721   200.18 0.10148   200.77 0.10230
        201.95 0.06643   202.24 0.10576   204.01 0.09048   204.89 0.08803   206.07 0.11820
        207.25 0.10169   207.25 0.08518   209.32 0.08824   211.97 0.10475   211.97 0.07092
        213.15 0.09211   214.92 0.07703   216.10 0.08029   218.46 0.06827   219.63 0.08600
        220.22 0.05013   220.81 0.09822   220.81 0.03872   221.11 0.04646   221.85 0.04453
        222.95 0.03179   224.35 0.05849   224.35 0.00734   225.24 0.01936   225.53 0.01304
        227.30 0.09211   227.30 0.02894   227.89 0.02568
    """,
    (5, 'rate_moisture', 'published_model'): """
        0.29 0.00652   0.88 0.01121   1.47 0.01223   2.06 0.01345   2.65 0.01426
        3.24 0.01508   3.83 0.01630   4.42 0.01712   5.01 0.01773   5.60 0.01895
        6.19 0.01956   6.78 0.01997   7.37 0.02017   7.96 0.02058   8.55 0.02119
        9.14 0.02160   9.73 0.02221   10.32 0.02262   10.91 0.02323   11.50 0.02384
        12.09 0.02425   12.68 0.02466   13.27 0.02507   13.86 0.02568   14.45 0.02629
        15.04 0.02670   15.62 0.02710   16.21 0.02751   16.80 0.02751   17.39 0.02771
        17.98 0.02792   18.57 0.02833   19.16 0.02833   19.75 0.02873   20.34 0.02914
        20.93 0.02955   21.52 0.02955   22.11 0.03016   22.70 0.03057   23.29 0.03098
        23.88 0.03118   24.47 0.03159   25.06 0.03199   25.65 0.03220   26.24 0.03261
        26.83 0.03301   27.42 0.03322   28.01 0.03322   28.60 0.03322   29.19 0.03322
        29.78 0.03342   30.37 0.03362   30.96 0.03383   31.54 0.03403   32.13 0.03444
        32.72 0.03444   33.31 0.03485   33.90 0.03485   34.49 0.03525   35.08 0.03546
        35.67 0.03587   36.26 0.03607   36.85 0.03607   37.44 0.03607   38.03 0.03607
        38.62 0.03648   39.21 0.03668   39.80 0.03709   40.39 0.03729   40.98 0.03750
        41.57 0.03770   42.16 0.03770   42.75 0.03811   43.34 0.03852   43.93 0.03892
        44.52 0.03933   45.11 0.03994   45.70 0.04055   46.29 0.04096   46.88 0.04157
        47.46 0.04198   48.05 0.04239   48.64 0.04259   49.23 0.04300   49.82 0.04341
        50.41 0.04341   51.00 0.04381   51.59 0.04402   52.18 0.04443   52.77 0.04483
        53.36 0.04524   53.95 0.04565   54.54 0.04585   55.13 0.04626   55.72 0.04646
        56.31 0.04687   56.90 0.04687   57.49 0.04728   58.08 0.04769   58.67 0.04830
        59.26 0.04870   59.85 0.04891   60.44 0.04911   61.03 0.04932   61.62 0.04972
        62.21 0.05013   62.79 0.05054   63.38 0.05095   63.97 0.05135   64.56 0.05176
        65.15 0.05217   65.74 0.05258   66.33 0.05298   66.92 0.05319   67.51 0.05360
        68.10 0.05400   68.69 0.05421   69.28 0.05441   69.87 0.05461   70.46 0.05482
        71.05 0.05523   71.64 0.05543   72.23 0.05563   72.82 0.05604   73.41 0.05624
        74.00 0.05645   74.59 0.05686   75.18 0.05706   75.77 0.05767   76.36 0.05808
        76.95 0.05849   77.54 0.05889   78.12 0.05971   78.71 0.05991   79.30 0.06032
        79.89 0.06052   80.48 0.06073   81.07 0.06093   81.66 0.06114   82.25 0.06134
        82.84 0.06154   83.43 0.06195   84.02 0.06236   84.61 0.06277   85.20 0.06317
        85.79 0.06358   86.38 0.06399   86.97 0.06440   87.56 0.06460   88.15 0.06480
        88.74 0.06521   89.33 0.06562   89.92 0.06582   90.51 0.06603   91.10 0.06643
        91.69 0.06684   92.28 0.06725   92.87 0.06786   93.46 0.06827   94.04 0.06847
        94.63 0.06888   95.22 0.06888   95.81 0.06929   96.40 0.06969   96.99 0.07010
        97.58 0.07051   98.17 0.07092   98.76 0.07132   99.35 0.07173   99.94 0.07214
        100.53 0.07234   101.12 0.07275   101.71 0.07316   102.30 0.07377   102.89 0.07397
        103.48 0.07459   104.07 0.07499   104.66 0.07540   105.25 0.07560   105.84 0.07622
        106.43 0.07642   107.02 0.07703   107.61 0.07723   108.20 0.07785   108.79 0.07805
        109.38 0.07846   109.96 0.07886   110.55 0.07927   111.14 0.07948   111.73 0.07988
        112.32 0.08029   112.91 0.08049   113.50 0.08090   114.09 0.08131   114.68 0.08172
        115.27 0.08213   115.86 0.08253   116.45 0.08294   117.04 0.08335   117.63 0.08376
        118.22 0.08416   118.81 0.08457   119.40 0.08498   119.99 0.08539   120.58 0.08579
        121.17 0.08620   121.76 0.08661   122.35 0.08702   122.94 0.08742   123.53 0.08783
        124.12 0.08824   124.71 0.08865   125.29 0.08905   125.88 0.08946   126.47 0.08987
        127.06 0.09028   127.65 0.09068   128.24 0.09109   128.83 0.09150   129.42 0.09191
        130.01 0.09231   130.60 0.09272   131.19 0.09313   131.78 0.09354   132.37 0.09394
        132.96 0.09435   133.55 0.09476   134.14 0.09517   134.73 0.09557   135.32 0.09598
        135.91 0.09639   136.50 0.09680   137.09 0.09721   137.68 0.09761   138.27 0.09802
        138.86 0.09843   139.45 0.09884   140.04 0.09924   140.62 0.09965   141.21 0.10006
        141.80 0.10047   142.39 0.10087   142.98 0.10128   143.57 0.10169   144.16 0.10210
        144.75 0.10250   145.34 0.10291   145.93 0.10332   146.52 0.10373   147.11 0.10413
        147.70 0.10454   148.29 0.10495   148.88 0.10536   149.47 0.10576   150.06 0.10617
        150.65 0.10658   151.24 0.10699   151.83 0.10739   152.42 0.10780   153.01 0.10821
        153.60 0.10862   154.19 0.10902   154.78 0.10943   155.37 0.10984   155.96 0.11025
        156.54 0.11066   157.13 0.11106   157.72 0.11147   158.31 0.11188   158.90 0.11229
        159.49 0.11269   160.08 0.11310   160.67 0.11351   161.26 0.11392   161.85 0.11432
        162.44 0.11473   163.03 0.11534   163.62 0.11595   164.21 0.11636   164.80 0.11677
        165.39 0.11718   165.98 0.11758   166.57 0.11779   167.16 0.11820   167.75 0.11860
        168.34 0.11901   168.93 0.11901   169.52 0.11942   170.11 0.11983   170.70 0.12023
        171.29 0.12023   171.88 0.12064   172.46 0.12105   173.05 0.12105   173.64 0.12146
        174.23 0.12166   174.82 0.12186   175.41 0.12207   176.00 0.12227   176.59 0.12268
        177.18 0.12288   177.77 0.12309   178.36 0.12329   178.95 0.12349   179.54 0.12370
        180.13 0.12349   180.72 0.12329   181.31 0.12309   181.90 0.12288   182.49 0.12268
        183.08 0.12247   183.67 0.12227   184.26 0.12207   184.85 0.12186   185.44 0.12166
        186.03 0.12146   186.62 0.12125   187.21 0.12125   187.79 0.12084   188.38 0.12064
        188.97 0.12044   189.56 0.12023   190.15 0.12003   190.74 0.11983   191.33 0.11942
        191.92 0.11921   192.51 0.11881   193.10 0.11820   193.69 0.11758   194.28 0.11697
        194.87 0.11656   195.46 0.11575   196.05 0.11534   196.64 0.11493   197.23 0.11412
        197.82 0.11371   198.41 0.11290   199.00 0.11229   199.59 0.11147   200.18 0.11086
        200.77 0.11025   201.36 0.10943   201.95 0.10882   202.54 0.10841   203.12 0.10780
        203.71 0.10699   204.30 0.10658   204.89 0.10597   205.48 0.10536   206.07 0.10495
        206.66 0.10454   207.25 0.10413   207.84 0.10373   208.43 0.10332   209.02 0.10271
        209.61 0.10210   210.20 0.10169   210.79 0.10128   211.38 0.10067   211.97 0.10026
        212.56 0.09965   213.15 0.09863   213.74 0.09741   214.33 0.09659   214.92 0.09517
        215.51 0.09293   216.10 0.09028   216.69 0.08844   217.28 0.08640   217.87 0.08314
        218.46 0.07927   219.04 0.07723   219.63 0.07275   220.22 0.06929   220.81 0.06541
        221.40 0.06236   221.99 0.05828   222.58 0.05482   223.17 0.04993   223.76 0.04483
        224.35 0.03811   224.94 0.03444   225.53 0.03179   226.12 0.02649   226.71 0.02180
        227.30 0.02180   227.89 0.02242   228.48 0.02262
    """,
    (6, 'mass', 'measurements'): """
        0.0 55.162   41.8 55.100   53.2 55.174   85.8 55.074   100.0 55.146
        131.2 55.029   150.5 55.098   189.2 54.926   237.1 54.803   288.1 54.646
        339.8 54.483   394.6 54.336   443.8 54.169   486.9 54.045   538.0 53.903
        595.2 53.779   642.7 53.661   689.3 53.539   735.3 53.441   792.4 53.341
        841.0 53.223   888.2 53.125   934.2 53.031   992.6 52.933   1037.7 52.831
        1083.9 52.737   1132.1 52.639   1190.5 52.540   1238.5 52.445   1286.6 52.358
        1332.9 52.275   1390.3 52.185   1441.7 52.093   1487.0 52.020   1536.6 51.924
        1593.9 51.852   1643.4 51.778   1683.7 51.717   1707.8 51.703   1737.6 51.645
        1758.0 51.645   1789.1 51.601   1814.6 51.572   1843.2 51.543   1874.5 51.514
        1898.9 51.486   1930.3 51.449   1952.0 51.442   1988.4 51.428   2011.7 51.413
        2042.6 51.406   2072.1 51.399   2096.5 51.384   2127.0 51.370   2146.6 51.447
        2148.9 51.370   2194.0 51.347   2203.1 51.421   2242.1 51.413   2270.0 51.399
        2296.9 51.413   2329.0 51.413   2350.2 51.413   2400.7 51.360   2446.8 51.360
        2492.9 51.360   2539.0 51.321   2542.6 51.399   2599.3 51.360   2645.4 51.321
        2648.9 51.399   2691.5 51.399   2695.0 51.321   2741.1 51.360   2797.9 51.399
        2801.4 51.321   2847.5 51.360   2893.6 51.360   2939.7 51.360   3000.0 51.356
    """,
    (6, 'mass', 'published_model'): """
        3.5 55.152   10.6 55.152   17.7 55.145   24.8 55.145   31.9 55.145
        39.0 55.138   46.1 55.138   53.2 55.130   60.3 55.130   67.4 55.130
        74.5 55.130   81.6 55.116   88.7 55.116   95.7 55.109   102.8 55.101
        109.9 55.087   117.0 55.087   124.1 55.087   131.2 55.072   138.3 55.065
        145.4 55.058   152.5 55.036   159.6 55.036   166.7 55.022   173.8 55.007
        180.9 55.007   187.9 54.993   195.0 54.978   202.1 54.964   209.2 54.949
        216.3 54.928   223.4 54.906   230.5 54.899   237.6 54.877   244.7 54.855
        251.8 54.841   258.9 54.812   266.0 54.797   273.0 54.783   280.1 54.761
        287.2 54.746   294.3 54.725   301.4 54.710   308.5 54.688   315.6 54.659
        322.7 54.645   329.8 54.616   336.9 54.601   344.0 54.580   351.1 54.565
        358.2 54.551   365.2 54.522   372.3 54.507   379.4 54.493   386.5 54.471
        393.6 54.457   400.7 54.435   407.8 54.413   414.9 54.391   422.0 54.362
        429.1 54.333   436.2 54.304   443.3 54.290   450.4 54.268   457.4 54.239
        464.5 54.225   471.6 54.196   478.7 54.167   485.8 54.152   492.9 54.130
        500.0 54.109   507.1 54.087   514.2 54.065   521.3 54.036   528.4 54.022
        535.5 54.007   542.6 53.986   549.6 53.971   556.7 53.949   563.8 53.935
        570.9 53.920   578.0 53.906   585.1 53.891   592.2 53.877   599.3 53.862
        606.4 53.848   613.5 53.826   620.6 53.812   627.7 53.790   634.8 53.768
        641.8 53.754   648.9 53.739   656.0 53.725   663.1 53.703   670.2 53.681
        677.3 53.659   684.4 53.645   691.5 53.623   698.6 53.609   705.7 53.594
        712.8 53.580   719.9 53.551   727.0 53.536   734.0 53.522   741.1 53.507
        748.2 53.486   755.3 53.478   762.4 53.471   769.5 53.457   776.6 53.442
        783.7 53.428   790.8 53.428   797.9 53.413   805.0 53.391   812.1 53.377
        819.1 53.355   826.2 53.341   833.3 53.319   840.4 53.304   847.5 53.290
        854.6 53.275   861.7 53.254   868.8 53.232   875.9 53.217   883.0 53.210
        890.1 53.196   897.2 53.181   904.3 53.167   911.3 53.152   918.4 53.130
        925.5 53.123   932.6 53.109   939.7 53.094   946.8 53.087   953.9 53.080
        961.0 53.065   968.1 53.051   975.2 53.036   982.3 53.022   989.4 53.014
        996.5 53.007   1003.5 52.986   1010.6 52.971   1017.7 52.949   1024.8 52.928
        1031.9 52.913   1039.0 52.899   1046.1 52.884   1053.2 52.862   1060.3 52.841
        1067.4 52.826   1074.5 52.819   1081.6 52.804   1088.7 52.790   1095.7 52.775
        1102.8 52.761   1109.9 52.739   1117.0 52.725   1124.1 52.717   1131.2 52.703
        1138.3 52.688   1145.4 52.674   1152.5 52.667   1159.6 52.645   1166.7 52.645
        1173.8 52.630   1180.9 52.616   1187.9 52.609   1195.0 52.601   1202.1 52.587
        1209.2 52.572   1216.3 52.551   1223.4 52.536   1230.5 52.529   1237.6 52.514
        1244.7 52.500   1251.8 52.486   1258.9 52.471   1266.0 52.457   1273.0 52.457
        1280.1 52.442   1287.2 52.428   1294.3 52.420   1301.4 52.406   1308.5 52.391
        1315.6 52.370   1322.7 52.355   1329.8 52.348   1336.9 52.333   1344.0 52.319
        1351.1 52.312   1358.2 52.297   1365.2 52.283   1372.3 52.268   1379.4 52.254
        1386.5 52.254   1393.6 52.239   1400.7 52.225   1407.8 52.217   1414.9 52.203
        1422.0 52.196   1429.1 52.181   1436.2 52.174   1443.3 52.159   1450.4 52.152
        1457.4 52.138   1464.5 52.130   1471.6 52.116   1478.7 52.109   1485.8 52.094
        1492.9 52.080   1500.0 52.065   1507.1 52.058   1514.2 52.043   1521.3 52.029
        1528.4 52.014   1535.5 52.007   1542.6 51.993   1549.6 51.978   1556.7 51.971
        1563.8 51.957   1570.9 51.949   1578.0 51.935   1585.1 51.935   1592.2 51.928
        1599.3 51.913   1606.4 51.906   1613.5 51.891   1620.6 51.884   1627.7 51.870
        1634.8 51.862   1641.8 51.855   1648.9 51.841   1656.0 51.833   1663.1 51.826
        1670.2 51.819   1677.3 51.812   1684.4 51.804   1691.5 51.797   1698.6 51.790
        1705.7 51.775   1712.8 51.768   1719.9 51.761   1727.0 51.746   1734.0 51.732
        1741.1 51.725   1748.2 51.717   1755.3 51.710   1762.4 51.710   1769.5 51.696
        1776.6 51.688   1783.7 51.681   1790.8 51.681   1797.9 51.681   1805.0 51.667
        1812.1 51.659   1819.1 51.645   1826.2 51.630   1833.3 51.623   1840.4 51.616
        1847.5 51.601   1854.6 51.594   1861.7 51.587   1868.8 51.580   1875.9 51.572
        1883.0 51.565   1890.1 51.558   1897.2 51.551   1904.3 51.543   1911.3 51.536
        1918.4 51.529   1925.5 51.522   1932.6 51.522   1939.7 51.507   1946.8 51.507
        1953.9 51.500   1961.0 51.500   1968.1 51.493   1975.2 51.493   1982.3 51.493
        1989.4 51.493   1996.5 51.478   2003.5 51.478   2010.6 51.478   2017.7 51.478
        2024.8 51.464   2031.9 51.464   2039.0 51.464   2046.1 51.464   2053.2 51.449
        2060.3 51.449   2067.4 51.449   2074.5 51.449   2081.6 51.435   2088.7 51.435
        2095.7 51.435   2102.8 51.435   2109.9 51.420   2117.0 51.420   2124.1 51.420
        2131.2 51.413   2138.3 51.413   2145.4 51.406   2152.5 51.406   2159.6 51.399
        2166.7 51.391   2173.8 51.391   2180.9 51.391   2187.9 51.391   2195.0 51.384
        2202.1 51.384   2209.2 51.377   2216.3 51.377   2223.4 51.370   2230.5 51.362
        2237.6 51.362   2244.7 51.362   2251.8 51.355   2258.9 51.355   2266.0 51.355
        2273.0 51.355   2280.1 51.355   2287.2 51.355   2294.3 51.355   2301.4 51.355
        2308.5 51.355   2315.6 51.355   2322.7 51.355   2329.8 51.355   2336.9 51.355
        2344.0 51.355   2351.1 51.355   2358.2 51.355   2365.2 51.362   2372.3 51.362
        2379.4 51.362   2386.5 51.355   2393.6 51.355   2400.7 51.355   2407.8 51.355
        2414.9 51.362   2422.0 51.362   2429.1 51.362   2436.2 51.355   2443.3 51.355
        2450.4 51.355   2457.4 51.355   2464.5 51.362   2471.6 51.362   2478.7 51.355
        2485.8 51.355   2492.9 51.355   2500.0 51.355   2507.1 51.355   2514.2 51.362
        2521.3 51.362   2528.4 51.355   2535.5 51.355   2542.6 51.355   2549.6 51.355
        2556.7 51.362   2563.8 51.362   2570.9 51.362   2578.0 51.362   2585.1 51.355
        2592.2 51.355   2599.3 51.355   2606.4 51.355   2613.5 51.355   2620.6 51.362
        2627.7 51.362   2634.8 51.355   2641.8 51.355   2648.9 51.355   2656.0 51.355
        2663.1 51.362   2670.2 51.362   2677.3 51.362   2684.4 51.355   2691.5 51.355
        2698.6 51.355   2705.7 51.355   2712.8 51.362   2719.9 51.362   2727.0 51.355
        2734.0 51.355   2741.1 51.355   2748.2 51.355   2755.3 51.355   2762.4 51.362
        2769.5 51.362   2776.6 51.362   2783.7 51.355   2790.8 51.355   2797.9 51.355
        2805.0 51.355   2812.1 51.355   2819.1 51.362   2826.2 51.362   2833.3 51.355
        2840.4 51.355   2847.5 51.355   2854.6 51.355   2861.7 51.355   2868.8 51.362
        2875.9 51.362   2883.0 51.355   2890.1 51.355   2897.2 51.355   2904.3 51.355
        2911.3 51.362   2918.4 51.362   2925.5 51.355   2932.6 51.355   2939.7 51.355
        2946.8 51.355   2953.9 51.355   2961.0 51.362   2968.1 51.362   2975.2 51.362
        2982.3 51.362   2989.4 51.355   2996.5 51.355
    """,
    (6, 'surface', 'measurements'): """
        0.0 295.723   49.3 293.860   88.3 295.965   112.9 297.368   157.9 306.281
        170.2 318.421   216.5 324.316   282.7 327.404   304.6 324.035   343.8 325.439
        376.0 327.544   413.9 328.947   455.5 331.053   492.9 333.158   515.4 333.860
        534.9 336.667   567.4 338.070   606.1 340.175   644.0 342.982   679.5 345.088
        717.2 347.895   754.6 349.298   794.9 351.404   831.0 354.211   870.0 356.316
        908.4 357.719   946.3 359.825   983.0 361.930   1020.6 363.684   1051.9 364.035
        1082.7 367.544   1115.5 368.246   1154.3 370.351   1192.0 371.053   1229.0 372.807
        1266.4 374.561   1302.9 375.965   1344.0 378.070   1381.3 379.123   1418.0 380.175
        1455.5 381.930   1495.0 382.982   1531.0 385.088   1571.0 385.789   1608.1 386.491
        1645.9 388.596   1682.7 390.702   1720.2 393.158   1759.2 395.263   1797.5 397.018
        1834.7 400.526   1858.2 400.175   1884.2 403.684   1918.9 405.088   1958.2 407.544
        1997.4 410.351   2033.3 412.456   2070.4 414.561   2106.0 415.965   2147.4 417.368
        2184.4 418.772   2220.0 420.175   2258.5 421.579   2297.9 422.281   2337.6 423.684
        2375.1 424.386   2409.8 425.088   2449.2 425.789   2485.0 426.491   2487.9 430.000
        2524.8 427.193   2528.0 430.702   2562.6 427.895   2564.7 431.404   2591.0 431.404
        2593.9 427.895   2633.6 432.368   2638.3 428.596   2685.6 432.456   2723.4 432.807
        2754.1 432.807   2799.1 433.509   2836.9 434.211   2874.7 433.509   2884.2 434.912
        2915.4 433.509   2948.8 434.211   2988.2 434.912   3027.9 435.263   3059.1 435.614
        3090.6 436.316   3139.5 435.965   3182.0 435.614   3215.1 435.965   3253.2 435.614
        3290.5 436.316   3328.6 436.316   3366.4 436.316   3404.3 436.316   3440.5 436.316
        3481.2 436.316   3517.7 436.316   3554.5 436.316   3593.0 436.316   3632.0 437.018
        3669.0 437.018   3705.7 436.667   3744.7 437.018   3783.3 437.018   3820.6 437.018
        3857.9 437.018   3895.2 437.018   3933.8 437.018   3972.8 436.667   4000.0 436.316
    """,
    (6, 'surface', 'published_model'): """
        4.7 294.211   14.2 294.211   23.6 294.912   33.1 295.263   42.6 295.614
        52.0 296.316   61.5 297.018   70.9 298.070   80.4 299.474   89.8 300.526
        99.3 301.930   108.7 302.982   118.2 304.386   127.7 306.491   137.1 308.246
        146.6 310.000   156.0 311.404   165.5 312.456   174.9 314.211   184.4 315.614
        193.9 317.018   203.3 319.123   212.8 320.175   222.2 320.877   231.7 322.281
        241.1 323.333   250.6 324.386   260.0 324.386   269.5 324.737   279.0 325.088
        288.4 325.439   297.9 325.789   307.3 326.842   316.8 327.544   326.2 328.246
        335.7 328.947   345.2 329.298   354.6 329.298   364.1 330.000   373.5 330.000
        383.0 330.000   392.4 330.702   401.9 331.053   411.3 331.404   420.8 332.105
        430.3 332.456   439.7 333.158   449.2 334.211   458.6 334.912   468.1 335.614
        477.5 336.667   487.0 337.368   496.5 338.070   505.9 338.772   515.4 339.123
        524.8 339.825   534.3 340.175   543.7 340.877   553.2 341.579   562.6 342.281
        572.1 342.982   581.6 343.684   591.0 344.035   600.5 344.737   609.9 345.789
        619.4 346.491   628.8 347.193   638.3 347.544   647.8 348.246   657.2 349.298
        666.7 350.000   676.1 351.404   685.6 351.754   695.0 352.807   704.5 353.509
        713.9 353.509   723.4 354.211   732.9 354.561   742.3 354.912   751.8 355.263
        761.2 355.965   770.7 356.316   780.1 356.316   789.6 356.667   799.1 357.018
        808.5 357.719   818.0 358.070   827.4 358.772   836.9 359.123   846.3 359.825
        855.8 360.175   865.2 361.228   874.7 361.579   884.2 362.281   893.6 362.982
        903.1 363.333   912.5 364.035   922.0 364.737   931.4 364.737   940.9 365.439
        950.4 365.789   959.8 365.789   969.3 365.789   978.7 366.491   988.2 366.842
        997.6 367.544   1007.1 367.895   1016.5 368.596   1026.0 369.649   1035.5 370.000
        1044.9 370.000   1054.4 370.351   1063.8 370.702   1073.3 370.702   1082.7 371.053
        1092.2 371.404   1101.7 371.404   1111.1 372.105   1120.6 372.456   1130.0 372.807
        1139.5 373.509   1148.9 373.860   1158.4 374.211   1167.8 374.912   1177.3 375.263
        1186.8 375.614   1196.2 375.965   1205.7 376.316   1215.1 376.316   1224.6 377.018
        1234.0 377.018   1243.5 377.368   1253.0 377.719   1262.4 378.421   1271.9 378.772
        1281.3 379.123   1290.8 379.825   1300.2 379.825   1309.7 380.175   1319.1 380.526
        1328.6 381.228   1338.1 381.228   1347.5 381.930   1357.0 382.281   1366.4 382.632
        1375.9 382.982   1385.3 383.684   1394.8 384.035   1404.3 384.035   1413.7 384.737
        1423.2 384.737   1432.6 385.088   1442.1 385.439   1451.5 385.789   1461.0 386.140
        1470.4 386.491   1479.9 387.193   1489.4 387.895   1498.8 388.246   1508.3 388.947
        1517.7 389.649   1527.2 390.351   1536.6 390.702   1546.1 391.404   1555.6 391.754
        1565.0 392.105   1574.5 392.456   1583.9 392.807   1593.4 393.158   1602.8 393.509
        1612.3 394.211   1621.7 394.561   1631.2 394.912   1640.7 395.614   1650.1 395.614
        1659.6 396.316   1669.0 397.018   1678.5 397.018   1687.9 397.719   1697.4 398.421
        1706.9 398.421   1716.3 399.123   1725.8 399.825   1735.2 399.825   1744.7 400.526
        1754.1 401.228   1763.6 401.228   1773.0 401.930   1782.5 402.632   1792.0 402.632
        1801.4 403.333   1810.9 404.035   1820.3 404.386   1829.8 404.737   1839.2 405.439
        1848.7 406.140   1858.2 406.140   1867.6 406.842   1877.1 407.544   1886.5 408.246
        1896.0 408.246   1905.4 408.947   1914.9 409.649   1924.3 410.000   1933.8 410.351
        1943.3 411.053   1952.7 411.754   1962.2 412.456   1971.6 413.158   1981.1 413.860
        1990.5 414.211   2000.0 414.561   2009.5 415.263   2018.9 415.614   2028.4 416.316
        2037.8 416.667   2047.3 417.368   2056.7 417.719   2066.2 418.070   2075.7 418.421
        2085.1 419.123   2094.6 419.123   2104.0 419.123   2113.5 419.474   2122.9 419.825
        2132.4 419.825   2141.8 419.825   2151.3 420.526   2160.8 420.877   2170.2 421.228
        2179.7 421.930   2189.1 422.281   2198.6 422.632   2208.0 422.632   2217.5 423.333
        2227.0 423.333   2236.4 423.333   2245.9 424.035   2255.3 424.035   2264.8 424.035
        2274.2 424.737   2283.7 424.737   2293.1 424.737   2302.6 425.088   2312.1 425.439
        2321.5 425.439   2331.0 426.140   2340.4 426.140   2349.9 426.140   2359.3 426.491
        2368.8 426.842   2378.3 426.842   2387.7 426.842   2397.2 426.842   2406.6 427.544
        2416.1 427.544   2425.5 427.544   2435.0 428.246   2444.4 428.246   2453.9 428.246
        2463.4 428.246   2472.8 428.246   2482.3 428.246   2491.7 428.246   2501.2 428.596
        2510.6 428.596   2520.1 428.947   2529.6 429.298   2539.0 429.298   2548.5 429.298
        2557.9 429.298   2567.4 429.298   2576.8 429.298   2586.3 429.298   2595.7 429.649
        2605.2 429.649   2614.7 430.000   2624.1 430.351   2633.6 430.351   2643.0 430.351
        2652.5 430.351   2661.9 430.351   2671.4 430.351   2680.9 430.351   2690.3 430.351
        2699.8 430.351   2709.2 430.351   2718.7 430.351   2728.1 430.351   2737.6 430.351
        2747.0 430.351   2756.5 431.053   2766.0 431.053   2775.4 431.404   2784.9 431.404
        2794.3 431.404   2803.8 431.404   2813.2 431.404   2822.7 431.404   2832.2 431.404
        2841.6 431.404   2851.1 431.404   2860.5 431.404   2870.0 431.404   2879.4 431.404
        2888.9 431.404   2898.3 431.404   2907.8 431.404   2917.3 431.404   2926.7 431.404
        2936.2 431.404   2945.6 431.404   2955.1 431.404   2964.5 431.404   2974.0 431.404
        2983.5 431.404   2992.9 431.754   3002.4 431.754   3011.8 432.105   3021.3 432.456
        3030.7 432.456   3040.2 432.456   3049.6 432.807   3059.1 432.807   3068.6 433.158
        3078.0 433.158   3087.5 432.807   3096.9 432.807   3106.4 432.807   3115.8 432.807
        3125.3 432.807   3134.8 432.807   3144.2 432.807   3153.7 433.158   3163.1 433.158
        3172.6 432.807   3182.0 432.807   3191.5 432.807   3200.9 432.807   3210.4 432.807
        3219.9 432.807   3229.3 432.807   3238.8 432.807   3248.2 432.807   3257.7 432.807
        3267.1 432.807   3276.6 432.807   3286.1 432.807   3295.5 432.807   3305.0 432.807
        3314.4 432.807   3323.9 433.158   3333.3 432.807   3342.8 433.158   3352.2 433.158
        3361.7 432.807   3371.2 433.158   3380.6 433.509   3390.1 433.509   3399.5 433.509
        3409.0 433.509   3418.4 433.509   3427.9 433.509   3437.4 433.509   3446.8 433.509
        3456.3 433.509   3465.7 433.509   3475.2 433.509   3484.6 433.509   3494.1 433.509
        3503.5 433.509   3513.0 433.509   3522.5 433.158   3531.9 433.509   3541.4 433.509
        3550.8 433.509   3560.3 433.158   3569.7 433.509   3579.2 433.509   3588.7 433.509
        3598.1 433.509   3607.6 433.509   3617.0 433.158   3626.5 433.509   3635.9 433.509
        3645.4 433.509   3654.8 433.509   3664.3 433.509   3673.8 433.509   3683.2 433.509
        3692.7 433.509   3702.1 433.509   3711.6 433.509   3721.0 433.509   3730.5 433.509
        3740.0 433.509   3749.4 433.509   3758.9 433.509   3768.3 433.509   3777.8 433.509
        3787.2 433.509   3796.7 433.509   3806.1 433.509   3815.6 433.158   3825.1 433.509
        3834.5 433.509   3844.0 433.509   3853.4 433.158   3862.9 433.509   3872.3 434.211
        3881.8 434.561   3891.3 434.211   3900.7 434.211   3910.2 434.211   3919.6 434.211
        3929.1 434.211   3938.5 434.211   3948.0 434.211   3957.4 434.211   3966.9 434.211
        3976.4 434.211   3985.8 434.211   3995.3 434.211
    """,
    (6, 'surface', 'gas'): """
        23.6 335.965   33.1 321.228   42.6 323.684   52.0 327.544   61.5 338.421
        70.9 346.842   80.4 357.719   89.8 365.789   99.3 376.316   108.7 384.035
        118.2 393.158   127.7 400.877   137.1 409.649   146.6 415.614   156.0 421.930
        165.5 426.842   174.9 433.158   184.4 437.368   193.9 440.526   203.3 441.930
        212.8 443.333   222.2 444.035   231.7 445.088   241.1 444.737   250.6 443.333
        260.0 442.281   269.5 441.228   279.0 439.825   288.4 438.421   297.9 437.018
        307.3 435.614   316.8 433.860   326.2 432.456   335.7 430.702   345.2 429.649
        354.6 429.649   364.1 430.000   373.5 430.000   383.0 430.351   392.4 430.702
        401.9 430.702   411.3 431.053   420.8 431.404   430.3 431.404   439.7 431.754
        449.2 431.754   458.6 431.754   468.1 431.754   477.5 431.754   487.0 431.754
        496.5 432.105   505.9 432.456   515.4 432.807   524.8 433.158   534.3 433.509
        543.7 433.860   553.2 433.860   562.6 433.509   572.1 433.509   581.6 433.158
        591.0 433.158   600.5 432.807   609.9 432.807   619.4 432.807   628.8 432.807
        638.3 432.807   647.8 432.807   657.2 432.456   666.7 432.105   676.1 431.754
        685.6 431.754   695.0 432.105   704.5 432.456   713.9 433.158   723.4 433.509
        732.9 433.860   742.3 433.860   751.8 433.860   761.2 433.509   770.7 433.158
        780.1 433.158   789.6 433.158   799.1 432.807   808.5 432.456   818.0 432.456
        827.4 432.105   836.9 431.754   846.3 431.754   855.8 431.754   865.2 432.105
        874.7 432.456   884.2 432.456   893.6 432.807   903.1 433.158   912.5 433.158
        922.0 433.509   931.4 433.860   940.9 433.860   950.4 434.211   959.8 434.211
        969.3 434.211   978.7 434.211   988.2 433.860   997.6 433.158   1007.1 433.158
        1016.5 432.456   1026.0 432.105   1035.5 431.754   1044.9 431.754   1054.4 432.105
        1063.8 432.456   1073.3 432.456   1082.7 432.456   1092.2 432.807   1101.7 433.158
        1111.1 433.158   1120.6 433.509   1130.0 433.860   1139.5 433.860   1148.9 433.860
        1158.4 433.860   1167.8 433.158   1177.3 433.158   1186.8 433.158   1196.2 433.158
        1205.7 433.158   1215.1 433.509   1224.6 433.860   1234.0 433.860   1243.5 433.860
        1253.0 433.860   1262.4 433.158   1271.9 433.158   1281.3 433.158   1290.8 432.807
        1300.2 432.807   1309.7 432.807   1319.1 432.807   1328.6 432.807   1338.1 432.807
        1347.5 432.807   1357.0 433.158   1366.4 433.158   1375.9 433.509   1385.3 433.860
        1394.8 433.860   1404.3 433.860   1413.7 433.509   1423.2 433.158   1432.6 433.158
        1442.1 433.158   1451.5 433.158   1461.0 433.158   1470.4 433.509   1479.9 433.860
        1489.4 433.860   1498.8 434.211   1508.3 434.211   1517.7 434.211   1527.2 434.211
        1536.6 434.211   1546.1 434.211   1555.6 434.211   1565.0 434.211   1574.5 434.211
        1583.9 434.211   1593.4 434.211   1602.8 434.211   1612.3 434.211   1621.7 434.211
        1631.2 434.211   1640.7 434.211   1650.1 434.211   1659.6 434.211   1669.0 434.211
        1678.5 434.211   1687.9 434.211   1697.4 434.211   1706.9 434.561   1716.3 434.561
        1725.8 434.912   1735.2 435.263   1744.7 435.263   1754.1 434.561   1763.6 434.561
        1773.0 434.561   1782.5 434.211   1792.0 434.211   1801.4 434.561   1810.9 434.561
        1820.3 434.912   1829.8 435.263   1839.2 435.263   1848.7 434.912   1858.2 434.561
        1867.6 434.561   1877.1 434.561   1886.5 434.211   1896.0 434.211   1905.4 434.211
        1914.9 434.211   1924.3 434.211   1933.8 434.211   1943.3 433.860   1952.7 433.509
        1962.2 433.158   1971.6 432.456   1981.1 432.105   1990.5 431.754   2000.0 431.754
        2009.5 432.105   2018.9 432.456   2028.4 432.807   2037.8 432.807   2047.3 433.158
        2056.7 433.509   2066.2 433.509   2075.7 433.860   2085.1 433.860   2094.6 434.211
        2104.0 434.561   2113.5 434.561   2122.9 434.561   2132.4 434.912   2141.8 435.263
        2151.3 435.263   2160.8 434.912   2170.2 434.561   2179.7 434.561   2189.1 434.211
        2198.6 434.211   2208.0 434.211   2217.5 434.211   2227.0 434.211   2236.4 434.211
        2245.9 434.211   2255.3 434.211   2264.8 434.211   2274.2 434.211   2283.7 434.211
        2293.1 434.211   2302.6 434.561   2312.1 434.561   2321.5 434.912   2331.0 435.263
        2340.4 434.912   2349.9 434.912   2359.3 434.561   2368.8 434.561   2378.3 434.561
        2387.7 434.211   2397.2 434.211   2406.6 434.211   2416.1 434.211   2425.5 434.211
        2435.0 434.211   2444.4 434.211   2453.9 434.211   2463.4 434.211   2472.8 434.211
        2482.3 434.211   2491.7 434.211   2501.2 434.211   2510.6 434.211   2520.1 434.211
        2529.6 434.211   2539.0 434.211   2548.5 434.211   2557.9 434.211   2567.4 434.211
        2576.8 434.211   2586.3 434.211   2595.7 434.211   2605.2 434.211   2614.7 434.211
        2624.1 434.211   2633.6 433.860   2643.0 433.860   2652.5 433.509   2661.9 433.509
        2671.4 433.509   2766.0 433.509   2775.4 434.211   2784.9 434.211   2794.3 434.211
        2803.8 434.211   2907.8 434.211   2917.3 434.211   3352.2 434.912   3475.2 434.912
        3503.5 434.912   3531.9 434.211   3579.2 434.912   3626.5 434.211   3635.9 434.211
        3702.1 434.912   3825.1 434.912   3881.8 432.807   3891.3 432.807   3900.7 432.807
    """,
    (6, 'center', 'measurements'): """
        0.0 293.895   16.1 292.733   56.7 292.733   95.6 293.895   116.6 303.004
        120.9 294.477   163.1 301.744   173.5 313.573   225.4 321.366   280.5 324.903
        315.2 322.384   333.0 327.035   359.3 324.419   372.6 328.198   408.2 329.360
        445.4 331.105   479.9 333.430   505.9 334.012   532.6 336.232   576.8 339.244
        615.3 337.334   657.2 340.407   692.5 342.151   727.5 344.477   758.7 345.640
        796.5 347.965   828.1 349.419   868.9 351.453   908.5 353.198   926.7 357.849
        954.1 355.407   974.0 360.174   1012.9 361.919   1043.6 362.500   1086.8 364.244
        1127.2 365.407   1164.2 366.860   1202.5 368.314   1238.8 369.477   1276.1 371.221
        1313.6 371.802   1352.2 372.384   1389.5 372.965   1427.2 373.547   1466.8 374.128
        1489.4 375.581   1536.1 373.547   1569.3 374.709   1607.0 375.872   1644.3 377.616
        1672.2 378.198   1684.5 382.849   1720.7 384.593   1754.1 385.756   1781.6 390.498
        1816.8 395.858   1904.0 399.128   1937.2 401.453   1966.5 402.035   1978.9 406.105
        2013.8 407.267   2053.7 409.593   2089.5 411.628   2113.5 411.628   2139.0 414.826
        2174.6 415.698   2212.4 417.151   2251.1 418.314   2288.6 420.058   2324.7 421.221
        2362.9 422.384   2402.8 422.674   2440.5 423.547   2474.7 424.709   2515.4 425.581
        2552.8 426.453   2590.3 426.453   2627.8 427.035   2664.0 427.616   2704.1 428.198
        2742.3 428.198   2780.1 428.779   2818.0 428.779   2854.2 429.360   2892.3 429.942
        2933.3 429.942   2965.6 429.942   2988.2 433.430   3007.1 430.523   3026.0 433.430
        3044.9 430.523   3063.8 433.430   3082.7 430.523   3092.2 433.430   3117.7 431.105
        3147.4 431.686   3198.2 431.686   3237.2 431.686   3243.5 434.593   3272.5 431.686
        3290.8 434.593   3303.1 431.686   3340.1 435.174   3379.6 435.174   3415.3 435.174
        3445.6 435.174   3494.1 435.392   3498.8 432.267   3536.6 432.267   3544.1 435.174
        3574.5 432.267   3586.0 435.174   3612.3 432.267   3624.9 435.174   3650.1 432.267
        3659.6 435.174   3687.9 432.267   3690.8 435.174   3737.6 435.756   3773.0 435.756
        3810.9 435.756   3848.7 435.756   3886.5 435.756   3925.4 435.756   3961.7 435.756
        4000.0 435.029
    """,
    (6, 'center', 'published_model'): """
        4.7 293.895   14.2 293.895   23.6 294.186   33.1 294.477   42.6 294.767
        52.0 294.767   61.5 295.349   70.9 295.640   80.4 296.221   89.8 296.802
        99.3 297.384   108.7 298.256   118.2 299.128   127.7 300.291   137.1 302.326
        146.6 303.779   156.0 305.523   165.5 306.977   174.9 308.140   184.4 309.593
        193.9 311.628   203.3 313.372   212.8 315.116   222.2 316.279   231.7 317.442
        241.1 318.605   250.6 319.767   260.0 320.640   269.5 321.221   279.0 322.093
        288.4 322.674   297.9 323.547   307.3 324.419   316.8 324.419   326.2 325.000
        335.7 325.581   345.2 325.581   354.6 326.163   364.1 326.163   373.5 326.163
        383.0 326.453   392.4 326.744   401.9 327.035   411.3 327.326   420.8 327.907
        430.3 328.198   439.7 328.779   449.2 329.360   458.6 329.942   468.1 330.523
        477.5 331.105   487.0 331.395   496.5 331.977   505.9 332.558   515.4 332.849
        524.8 333.430   534.3 333.721   543.7 334.012   553.2 334.884   562.6 335.465
        572.1 336.337   581.6 337.209   591.0 337.791   600.5 338.953   609.9 339.535
        619.4 340.116   628.8 340.988   638.3 341.860   647.8 342.442   657.2 343.314
        666.7 343.895   676.1 344.477   685.6 345.058   695.0 345.640   704.5 346.221
        713.9 346.802   723.4 347.384   732.9 347.965   742.3 348.256   751.8 348.837
        761.2 349.128   770.7 349.709   780.1 350.000   789.6 350.581   799.1 350.872
        808.5 351.453   818.0 351.744   827.4 352.326   836.9 352.616   846.3 352.907
        855.8 353.488   865.2 353.779   874.7 354.070   884.2 354.651   893.6 354.942
        903.1 355.233   912.5 355.814   922.0 355.814   931.4 356.395   940.9 356.686
        950.4 356.977   959.8 357.558   969.3 357.558   978.7 358.140   988.2 358.430
        997.6 358.721   1007.1 359.302   1016.5 359.884   1026.0 359.884   1035.5 360.465
        1044.9 360.465   1054.4 361.047   1063.8 361.337   1073.3 361.628   1082.7 361.919
        1092.2 362.209   1101.7 362.209   1111.1 362.791   1120.6 362.791   1130.0 363.081
        1139.5 363.372   1148.9 363.372   1158.4 363.953   1167.8 364.244   1177.3 364.535
        1186.8 365.116   1196.2 365.116   1205.7 365.698   1215.1 365.698   1224.6 365.698
        1234.0 366.279   1243.5 366.279   1253.0 366.279   1262.4 366.860   1271.9 366.860
        1281.3 367.442   1290.8 367.442   1300.2 367.733   1309.7 368.023   1319.1 368.314
        1328.6 368.605   1338.1 368.895   1347.5 369.186   1357.0 369.186   1366.4 369.186
        1375.9 369.767   1385.3 369.767   1394.8 370.058   1404.3 370.349   1413.7 370.349
        1423.2 370.640   1432.6 370.930   1442.1 370.930   1451.5 371.512   1461.0 371.512
        1470.4 371.512   1479.9 372.093   1489.4 372.674   1498.8 373.256   1508.3 374.419
        1517.7 375.872   1527.2 376.744   1536.6 377.326   1546.1 377.907   1555.6 378.198
        1565.0 378.488   1574.5 378.488   1583.9 378.779   1593.4 379.070   1602.8 379.070
        1612.3 379.070   1621.7 379.651   1631.2 379.651   1640.7 379.651   1650.1 379.651
        1659.6 379.651   1669.0 379.651   1678.5 379.651   1687.9 379.651   1697.4 379.651
        1706.9 379.651   1716.3 379.651   1725.8 379.651   1735.2 379.651   1744.7 379.651
        1754.1 379.651   1763.6 379.651   1773.0 379.942   1782.5 381.395   1792.0 382.849
        1801.4 384.012   1810.9 386.919   1820.3 389.535   1829.8 391.279   1839.2 393.895
        1848.7 396.512   1858.2 398.256   1867.6 399.419   1877.1 401.163   1886.5 402.326
        1896.0 403.488   1905.4 404.360   1914.9 405.523   1924.3 406.105   1933.8 406.686
        1943.3 407.558   1952.7 408.140   1962.2 409.012   1971.6 409.302   1981.1 409.884
        1990.5 410.465   2000.0 411.047   2009.5 411.919   2018.9 412.209   2028.4 412.791
        2037.8 413.372   2047.3 413.663   2056.7 414.244   2066.2 414.826   2075.7 415.116
        2085.1 415.407   2094.6 415.988   2104.0 416.570   2113.5 416.570   2122.9 417.151
        2132.4 417.733   2141.8 418.314   2151.3 418.314   2160.8 418.895   2170.2 419.477
        2179.7 419.767   2189.1 420.058   2198.6 420.349   2208.0 420.640   2217.5 420.930
        2227.0 420.930   2236.4 421.512   2245.9 421.512   2255.3 421.802   2264.8 422.384
        2274.2 422.674   2283.7 423.256   2293.1 423.256   2302.6 423.837   2312.1 423.837
        2321.5 423.837   2331.0 424.419   2340.4 424.419   2349.9 424.419   2359.3 424.419
        2368.8 425.000   2378.3 425.000   2387.7 425.000   2397.2 425.291   2406.6 425.581
        2416.1 425.581   2425.5 425.581   2435.0 426.163   2444.4 426.163   2453.9 426.453
        2463.4 426.744   2472.8 426.744   2482.3 426.744   2491.7 427.326   2501.2 427.326
        2510.6 427.616   2520.1 427.907   2529.6 427.907   2539.0 428.198   2548.5 428.488
        2557.9 428.488   2567.4 428.779   2576.8 429.070   2586.3 429.070   2595.7 429.070
        2605.2 429.070   2614.7 429.070   2624.1 429.070   2633.6 429.070   2643.0 429.070
        2652.5 429.651   2661.9 429.651   2671.4 429.651   2680.9 429.651   2690.3 429.942
        2699.8 430.233   2709.2 430.233   2718.7 430.233   2728.1 430.233   2737.6 430.233
        2747.0 430.233   2756.5 430.233   2766.0 430.814   2775.4 430.814   2784.9 430.814
        2794.3 430.814   2803.8 430.814   2813.2 430.814   2822.7 430.814   2832.2 430.814
        2841.6 431.105   2851.1 431.395   2860.5 431.395   2870.0 431.977   2879.4 431.977
        2888.9 431.977   2898.3 431.977   2907.8 431.977   2917.3 431.977   2926.7 431.977
        2936.2 431.977   2945.6 431.977   2955.1 431.977   2964.5 431.977   2974.0 431.977
        2983.5 431.686   2992.9 431.686   3002.4 431.686   3011.8 431.686   3021.3 431.686
        3030.7 431.686   3040.2 431.686   3049.6 431.686   3059.1 431.686   3068.6 431.686
        3078.0 431.686   3087.5 431.977   3096.9 431.977   3106.4 432.267   3115.8 432.558
        3125.3 432.558   3134.8 432.849   3144.2 432.849   3153.7 433.140   3163.1 433.140
        3172.6 432.849   3182.0 432.849   3191.5 432.849   3200.9 432.849   3210.4 432.849
        3219.9 432.849   3229.3 432.849   3238.8 432.849   3248.2 432.849   3257.7 432.849
        3267.1 432.849   3276.6 432.849   3286.1 432.849   3295.5 432.849   3305.0 432.849
        3314.4 432.849   3323.9 433.140   3333.3 432.849   3342.8 432.849   3352.2 433.140
        3361.7 432.849   3371.2 432.849   3380.6 432.849   3390.1 432.849   3399.5 432.849
        3409.0 432.849   3418.4 432.849   3427.9 432.849   3437.4 432.849   3446.8 432.849
        3456.3 432.849   3465.7 433.140   3475.2 433.430   3484.6 433.430   3494.1 433.430
        3503.5 433.721   3513.0 433.721   3522.5 433.430   3531.9 434.012   3541.4 434.012
        3550.8 434.012   3560.3 434.012   3569.7 433.721   3579.2 433.721   3588.7 433.721
        3598.1 433.721   3607.6 433.721   3617.0 433.430   3626.5 434.012   3635.9 434.012
        3645.4 434.012   3654.8 433.430   3664.3 433.721   3673.8 433.721   3683.2 433.721
        3692.7 433.721   3702.1 433.721   3711.6 433.430   3721.0 433.140   3730.5 433.430
        3740.0 433.430   3749.4 433.430   3758.9 433.430   3768.3 433.430   3777.8 433.430
        3787.2 433.430   3796.7 433.430   3806.1 433.430   3815.6 433.140   3825.1 433.430
        3834.5 433.430   3844.0 433.430   3853.4 433.140   3862.9 433.430   3872.3 434.012
        3881.8 434.302   3891.3 434.012   3900.7 434.012   3910.2 434.012   3919.6 434.012
        3929.1 434.012   3938.5 434.012   3948.0 434.012   3957.4 434.012   3966.9 434.012
        3976.4 434.012   3985.8 434.012   3995.3 434.012
    """,
    (6, 'center', 'gas'): """
        23.6 336.047   33.1 320.930   42.6 322.674   52.0 326.744   61.5 336.047
        70.9 345.349   80.4 356.105   89.8 364.826   99.3 374.709   108.7 382.267
        118.2 391.570   127.7 399.128   137.1 407.558   146.6 414.244   156.0 420.349
        165.5 425.872   174.9 432.267   184.4 436.628   193.9 439.826   203.3 441.570
        212.8 442.733   222.2 443.895   231.7 445.058   241.1 444.477   250.6 443.605
        260.0 441.860   269.5 440.698   279.0 439.535   288.4 438.081   297.9 436.628
        307.3 435.465   316.8 433.721   326.2 432.267   335.7 430.523   345.2 429.360
        354.6 429.070   364.1 429.360   373.5 429.651   383.0 429.651   392.4 429.942
        401.9 430.233   411.3 430.523   420.8 430.523   430.3 430.814   439.7 430.814
        449.2 431.105   458.6 431.395   468.1 431.395   477.5 431.686   487.0 431.977
        496.5 432.267   505.9 432.558   515.4 432.849   524.8 433.140   534.3 433.430
        543.7 433.721   553.2 433.721   562.6 433.721   572.1 433.430   581.6 433.140
        591.0 433.140   600.5 432.849   609.9 432.849   619.4 432.849   628.8 432.849
        638.3 432.849   647.8 432.849   657.2 432.558   666.7 432.558   676.1 432.267
        685.6 431.977   695.0 431.977   704.5 432.558   713.9 432.849   723.4 433.140
        732.9 433.721   742.3 433.721   751.8 433.721   761.2 433.430   770.7 433.430
        780.1 433.140   789.6 433.140   799.1 432.849   808.5 432.558   818.0 432.558
        827.4 432.267   836.9 431.977   846.3 431.977   855.8 431.977   865.2 432.267
        874.7 432.558   884.2 432.558   893.6 432.849   903.1 433.140   912.5 433.140
        922.0 433.430   931.4 433.721   940.9 433.721   950.4 434.012   959.8 434.012
        969.3 434.012   978.7 434.012   988.2 433.721   997.6 433.721   1007.1 433.140
        1016.5 432.558   1026.0 432.558   1035.5 431.977   1044.9 431.977   1054.4 432.267
        1063.8 432.267   1073.3 432.558   1082.7 432.558   1092.2 432.849   1101.7 432.849
        1111.1 433.140   1120.6 433.430   1130.0 433.721   1139.5 433.721   1148.9 433.721
        1158.4 433.721   1167.8 433.430   1177.3 433.140   1186.8 433.140   1196.2 433.140
        1205.7 433.140   1215.1 433.430   1224.6 433.721   1234.0 433.721   1243.5 433.721
        1253.0 433.721   1262.4 433.430   1271.9 433.140   1281.3 433.140   1290.8 432.849
        1300.2 432.849   1309.7 432.849   1319.1 432.849   1328.6 432.849   1338.1 432.849
        1347.5 432.849   1357.0 433.140   1366.4 433.140   1375.9 433.430   1385.3 433.721
        1394.8 433.721   1404.3 433.721   1413.7 433.430   1423.2 433.140   1432.6 433.140
        1442.1 433.140   1451.5 433.140   1461.0 433.140   1470.4 433.430   1479.9 433.721
        1489.4 433.721   1498.8 434.012   1508.3 434.012   1517.7 434.012   1527.2 434.012
        1536.6 434.012   1546.1 434.012   1555.6 434.012   1565.0 434.012   1574.5 434.012
        1583.9 434.012   1593.4 434.012   1602.8 434.012   1612.3 434.012   1621.7 434.012
        1631.2 434.012   1640.7 434.012   1650.1 434.012   1659.6 434.012   1669.0 434.012
        1678.5 434.012   1687.9 434.012   1697.4 434.012   1706.9 434.302   1716.3 434.302
        1725.8 434.593   1735.2 434.593   1744.7 434.884   1754.1 434.593   1763.6 434.302
        1773.0 434.302   1782.5 434.012   1792.0 434.012   1801.4 434.302   1810.9 434.302
        1820.3 434.593   1829.8 434.884   1839.2 434.884   1848.7 434.593   1858.2 434.302
        1867.6 434.302   1877.1 434.302   1886.5 434.012   1896.0 434.012   1905.4 434.012
        1914.9 434.012   1924.3 434.012   1933.8 434.012   1943.3 433.721   1952.7 433.721
        1962.2 433.140   1971.6 432.558   1981.1 432.558   1990.5 431.977   2000.0 431.977
        2009.5 432.267   2018.9 432.558   2028.4 432.558   2037.8 432.849   2047.3 433.140
        2056.7 433.140   2066.2 433.430   2075.7 433.721   2085.1 433.721   2094.6 434.012
        2104.0 434.302   2113.5 434.302   2122.9 434.302   2132.4 434.593   2141.8 434.593
        2151.3 434.593   2160.8 434.593   2170.2 434.302   2179.7 434.302   2189.1 434.012
        2198.6 434.012   2208.0 434.012   2217.5 434.012   2227.0 434.012   2236.4 434.012
        2245.9 434.012   2255.3 434.012   2264.8 434.012   2274.2 434.012   2283.7 434.012
        2293.1 434.012   2302.6 434.302   2312.1 434.884   2321.5 435.174   2331.0 435.465
        2340.4 435.756   2349.9 435.465   2359.3 435.174   2368.8 434.884   2378.3 434.593
        2387.7 434.302   2397.2 434.012   2406.6 434.012   2416.1 434.012   2425.5 434.012
        2435.0 434.012   2444.4 434.012   2453.9 434.012   2463.4 434.012   2472.8 434.012
        2482.3 434.012   2491.7 434.012   2501.2 434.012   2510.6 434.012   2520.1 434.012
        2529.6 434.012   2539.0 434.012   2548.5 434.012   2557.9 434.012   2567.4 434.012
        2576.8 434.012   2586.3 434.012   2595.7 434.012   2605.2 434.012   2614.7 434.012
        2624.1 434.012   2633.6 434.012   2643.0 433.721   2652.5 433.721   2661.9 433.430
        2671.4 433.140   2680.9 433.140   2690.3 433.140   2699.8 432.849   2709.2 432.849
        2718.7 432.849   2728.1 432.849   2737.6 432.849   2747.0 432.849   2756.5 433.140
        2766.0 433.430   2775.4 433.721   2784.9 433.721   2794.3 434.012   2803.8 434.012
        2813.2 434.012   2822.7 434.012   2832.2 434.012   2841.6 434.012   2851.1 434.012
        2860.5 434.012   2870.0 434.012   2879.4 434.012   2888.9 434.012   2898.3 434.012
        2907.8 434.012   2917.3 434.012   2926.7 434.012   2936.2 434.012   2945.6 434.012
        2955.1 434.012   2964.5 434.012   2974.0 434.012   2983.5 434.012   2992.9 434.012
        3002.4 434.012   3011.8 434.012   3021.3 434.012   3030.7 434.012   3040.2 434.012
        3049.6 434.012   3059.1 434.302   3068.6 434.302   3078.0 434.593   3087.5 434.884
        3096.9 434.884   3106.4 434.884   3115.8 435.174   3125.3 435.174   3134.8 435.174
        3163.1 434.593   3172.6 434.593   3200.9 434.012   3219.9 434.012   3229.3 434.012
        3248.2 434.012   3257.7 434.012   3267.1 434.012   3276.6 434.012   3286.1 434.012
        3380.6 434.012   3399.5 434.012   3418.4 434.012   3437.4 434.012   3446.8 434.012
        3475.2 434.593   3484.6 434.593   3550.8 434.012   3579.2 434.593   3635.9 434.012
        3673.8 434.593   3749.4 434.012   3758.9 434.012   3768.3 434.012   3777.8 434.012
        3787.2 434.012   3862.9 434.012   3881.8 432.849   3891.3 432.849   3910.2 432.849
    """,
    (6, 'middle', 'measurements'): """
        0.0 293.605   19.2 292.151   56.6 292.733   94.3 294.477   113.2 304.070
        117.9 294.477   158.4 302.699   175.8 312.626   245.3 321.644   273.6 324.709
        312.5 322.674   354.2 324.709   385.8 326.453   419.8 331.105   466.0 332.558
        500.0 333.430   523.6 332.849   547.4 335.786   604.9 337.500   635.1 341.570
        670.5 342.151   700.9 343.314   738.1 345.640   773.3 347.674   811.5 349.709
        849.4 350.872   890.2 352.616   920.3 355.523   964.2 357.267   998.1 357.267
        1023.6 357.849   1027.9 362.500   1070.3 363.081   1103.2 364.826   1139.3 365.988
        1177.5 367.733   1220.4 368.895   1253.1 369.477   1294.0 370.349   1328.0 371.802
        1353.8 372.674   1392.1 372.965   1422.0 372.384   1459.0 374.128   1501.0 375.291
        1538.6 377.616   1574.8 379.360   1613.2 381.105   1652.6 383.430   1688.2 385.756
        1712.3 385.465   1747.7 388.521   1785.4 392.151   1820.4 394.186   1860.1 396.802
        1895.1 399.128   1919.8 399.128   1935.7 403.098   1984.1 406.105   2019.0 407.267
        2057.2 409.302   2095.7 410.756   2130.7 413.081   2169.1 414.826   2205.4 415.988
        2246.0 417.733   2282.0 418.895   2320.8 420.640   2357.8 421.512   2395.7 422.384
        2434.3 423.256   2472.6 423.837   2509.3 424.128   2547.7 425.291   2585.1 425.872
        2623.2 426.453   2660.4 427.035   2696.8 427.035   2737.1 427.907   2774.2 428.198
        2810.0 428.198   2849.8 428.779   2887.4 428.779   2925.3 428.779   2961.3 429.360
        2998.6 429.360   3038.5 429.360   3075.2 429.942   3111.1 430.523   3152.5 430.523
        3188.7 430.523   3227.5 430.523   3264.8 430.523   3300.3 430.814   3342.8 431.686
        3374.5 431.105   3416.4 431.105   3453.1 431.686   3488.8 431.686   3529.9 431.686
        3565.2 431.686   3603.8 431.395   3642.3 431.686   3677.5 431.686   3717.8 431.686
        3753.9 431.686   3792.5 431.395   3831.9 431.686   3864.8 431.686   3906.7 431.686
        3943.4 431.395   3982.5 431.686   4000.0 431.977
    """,
    (6, 'middle', 'published_model'): """
        4.7 293.895   14.2 294.186   23.6 294.186   33.0 294.767   42.5 295.058
        51.9 295.349   61.3 295.640   70.8 296.221   80.2 298.547   89.6 298.837
        99.1 299.128   108.5 299.128   117.9 301.744   127.4 302.907   136.8 304.070
        146.2 304.651   155.7 306.395   165.1 307.849   174.5 309.302   184.0 311.337
        193.4 313.953   202.8 314.535   212.3 315.407   221.7 315.988   231.1 316.860
        240.6 319.186   250.0 319.767   259.4 320.058   268.9 322.965   278.3 323.256
        287.7 323.547   297.2 323.547   306.6 324.419   316.0 325.000   325.5 325.000
        334.9 325.581   344.3 325.872   353.8 325.581   372.6 327.907   382.1 327.616
        391.5 327.907   400.9 327.907   419.8 329.360   429.2 329.651   438.7 329.651
        448.1 329.942   457.5 330.233   467.0 330.814   476.4 330.814   485.8 331.105
        495.3 331.686   504.7 331.686   514.2 333.140   523.6 334.593   533.0 334.884
        542.5 334.884   551.9 335.465   561.3 338.081   570.8 338.081   580.2 338.372
        589.6 339.244   599.1 339.826   608.5 340.407   617.9 340.698   627.4 340.698
        636.8 343.605   646.2 343.895   655.7 343.605   665.1 343.895   674.5 346.221
        684.0 346.512   693.4 346.802   702.8 346.802   712.3 347.384   721.7 347.965
        731.1 348.256   740.6 348.837   750.0 348.837   759.4 348.837   768.9 351.453
        778.3 351.453   787.7 351.744   797.2 351.744   806.6 351.744   825.5 352.616
        834.9 352.907   844.3 353.198   853.8 353.779   863.2 354.360   872.6 354.942
        882.1 355.523   891.5 356.105   900.9 356.105   910.4 355.523   919.8 357.849
        929.2 357.849   938.7 357.849   948.1 358.140   957.5 357.849   985.8 358.721
        995.3 358.721   1004.7 359.012   1014.2 359.302   1023.6 359.884   1033.0 359.884
        1042.5 360.465   1051.9 360.756   1061.3 361.047   1070.8 361.047   1099.1 363.081
        1108.5 362.791   1117.9 362.791   1127.4 362.791   1155.7 364.244   1165.1 364.535
        1174.5 364.826   1184.0 365.116   1193.4 365.698   1202.8 365.698   1212.3 366.279
        1221.7 366.570   1231.1 366.570   1240.6 366.279   1268.9 367.733   1278.3 368.023
        1287.7 367.733   1297.2 367.733   1325.5 368.895   1334.9 369.186   1344.3 369.477
        1353.8 370.349   1363.2 370.930   1372.6 371.512   1382.1 372.093   1391.5 372.093
        1400.9 374.709   1410.4 374.709   1419.8 374.419   1429.2 375.000   1438.7 375.000
        1448.1 375.000   1457.5 377.035   1467.0 376.744   1476.4 377.035   1485.8 377.616
        1495.3 378.198   1504.7 378.779   1514.2 379.360   1523.6 379.942   1533.0 382.558
        1542.5 382.849   1551.9 382.849   1561.3 382.849   1570.8 384.302   1580.2 385.756
        1589.6 385.756   1599.1 386.047   1608.5 386.919   1617.9 387.500   1627.4 387.791
        1636.8 388.081   1646.2 388.372   1655.7 388.372   1665.1 391.279   1674.5 391.279
        1684.0 391.279   1693.4 391.279   1702.8 391.279   1712.3 393.314   1721.7 392.733
        1731.1 393.023   1740.6 393.314   1750.0 393.605   1759.4 394.186   1768.9 394.767
        1778.3 395.349   1787.7 395.349   1797.2 395.349   1806.6 398.547   1816.0 398.547
        1825.5 398.547   1834.9 398.837   1844.3 401.453   1853.8 402.035   1863.2 402.616
        1872.6 403.198   1882.1 404.070   1891.5 404.651   1900.9 404.942   1910.4 407.558
        1919.8 408.140   1929.2 408.140   1938.7 408.430   1948.1 409.012   1957.5 410.465
        1967.0 410.465   1976.4 410.756   1985.8 411.047   1995.3 411.628   2004.7 412.209
        2014.2 412.791   2023.6 413.081   2033.0 413.081   2042.5 413.081   2051.9 415.407
        2061.3 415.698   2070.8 415.407   2080.2 415.698   2089.6 415.407   2099.1 417.733
        2108.5 417.733   2117.9 417.733   2127.4 417.733   2136.8 418.314   2146.2 418.895
        2155.7 419.186   2165.1 419.477   2174.5 420.058   2184.0 420.058   2193.4 419.477
        2212.3 421.802   2221.7 421.512   2231.1 421.802   2240.6 421.802   2268.9 422.965
        2278.3 422.965   2287.7 423.256   2297.2 423.547   2306.6 423.547   2316.0 424.128
        2325.5 424.709   2334.9 424.709   2344.3 425.291   2353.8 425.291   2372.6 426.163
        2382.1 426.163   2391.5 426.163   2400.9 426.163   2410.4 426.453   2438.7 427.616
        2448.1 427.326   2457.5 427.326   2467.0 427.616   2476.4 427.907   2485.8 427.907
        2495.3 427.907   2504.7 427.907   2514.2 427.907   2523.6 427.907   2533.0 428.198
        2542.5 428.198   2561.3 429.070   2570.8 428.779   2580.2 429.070   2589.6 429.070
        2599.1 429.070   2608.5 429.070   2617.9 429.942   2627.4 429.942   2636.8 430.233
        2646.2 430.233   2655.7 430.233   2665.1 430.233   2674.5 430.233   2684.0 430.233
        2693.4 430.233   2702.8 430.233   2712.3 430.233   2731.1 431.105   2740.6 431.105
        2750.0 431.105   2759.4 430.814   2768.9 430.814   2778.3 431.105   2806.6 431.105
        2816.0 430.814   2825.5 430.814   2834.9 430.814   2844.3 431.105   2853.8 431.395
        2863.2 431.395   2872.6 431.686   2882.1 431.977   2891.5 431.977   2900.9 431.977
        2919.8 431.977   2929.2 431.977   2938.7 431.977   2948.1 431.977   2957.5 431.977
        2985.8 431.977   2995.3 431.977   3004.7 431.977   3014.2 431.977   3023.6 431.977
        3033.0 431.977   3042.5 431.977   3051.9 431.977   3061.3 431.977   3070.8 431.977
        3080.2 431.977   3117.9 432.849   3127.4 432.849   3136.8 433.140   3146.2 433.140
        3155.7 432.849   3174.5 433.140   3184.0 432.849   3193.4 432.849   3202.8 432.849
        3212.3 432.849   3221.7 432.849   3231.1 432.849   3240.6 432.849   3250.0 432.849
        3259.4 432.849   3268.9 432.849   3306.6 432.849   3316.0 432.849   3325.5 433.140
        3334.9 433.140   3372.6 432.849   3382.1 432.849   3391.5 432.849   3400.9 432.849
        3410.4 433.140   3419.8 433.430   3429.2 433.430   3438.7 434.012   3448.1 434.012
        3457.5 433.430   3476.4 434.012   3485.8 433.721   3495.3 433.721   3504.7 433.721
        3514.2 433.721   3551.9 434.593   3561.3 434.012   3570.8 433.430   3580.2 433.721
        3589.6 433.721   3599.1 433.721   3608.5 433.721   3617.9 433.430   3627.4 434.012
        3636.8 434.012   3646.2 434.012   3665.1 434.012   3674.5 433.721   3684.0 433.721
        3693.4 433.721   3702.8 433.721   3712.3 433.721   3740.6 434.012   3750.0 434.012
        3759.4 434.012   3768.9 434.012   3778.3 434.012   3787.7 434.012   3797.2 434.012
        3806.6 434.012   3816.0 433.430   3825.5 433.721   3834.9 434.012   3863.2 434.593
        3872.6 434.593   3882.1 434.302   3891.5 434.012   3900.9 434.012   3919.8 434.012
        3929.2 434.012   3938.7 434.012   3948.1 434.012   3957.5 434.012   3967.0 434.012
        3976.4 434.012   3985.8 434.012   3995.3 434.012
    """,
    (6, 'middle', 'gas'): """
        23.6 321.221   33.0 320.930   42.5 323.547   51.9 331.105   61.3 339.826
        70.8 351.163   80.2 359.593   89.6 370.640   99.1 378.198   108.5 387.500
        117.9 394.767   127.4 404.360   136.8 410.465   146.2 418.023   155.7 422.674
        165.1 429.070   174.5 434.012   184.0 438.372   193.4 440.407   202.8 441.570
        212.3 442.151   221.7 443.314   231.1 443.895   240.6 444.767   250.0 444.186
        259.4 442.733   268.9 440.988   278.3 439.244   287.7 437.500   297.2 436.047
        306.6 434.302   316.0 433.140   325.5 431.395   334.9 430.233   344.3 429.070
        353.8 429.360   363.2 429.651   372.6 429.651   382.1 429.942   391.5 430.233
        400.9 430.233   410.4 430.523   419.8 430.814   429.2 430.814   438.7 431.105
        448.1 431.105   457.5 431.395   467.0 431.395   476.4 431.686   485.8 431.686
        495.3 431.977   504.7 432.267   514.2 432.558   523.6 433.140   533.0 433.430
        542.5 433.721   551.9 433.721   561.3 433.430   570.8 433.140   580.2 433.140
        589.6 432.849   599.1 432.849   608.5 432.849   617.9 432.849   627.4 432.849
        636.8 432.849   646.2 432.558   655.7 432.558   665.1 432.267   674.5 431.977
        684.0 431.977   693.4 432.267   702.8 432.558   712.3 432.849   721.7 433.140
        731.1 433.430   740.6 433.721   750.0 433.721   759.4 433.721   768.9 433.430
        778.3 433.140   787.7 433.140   797.2 432.849   806.6 432.558   816.0 432.558
        825.5 432.267   834.9 431.977   844.3 431.977   853.8 432.267   863.2 432.558
        872.6 432.558   882.1 432.849   891.5 433.140   900.9 433.140   910.4 433.430
        919.8 433.721   929.2 433.721   938.7 434.012   948.1 434.012   957.5 434.012
        967.0 434.012   976.4 434.012   985.8 434.012   995.3 433.721   1004.7 433.721
        1014.2 433.140   1023.6 432.558   1033.0 432.558   1042.5 431.977   1051.9 431.977
        1061.3 432.267   1070.8 432.558   1080.2 432.849   1089.6 432.849   1099.1 433.140
        1108.5 433.140   1117.9 433.430   1127.4 433.721   1136.8 433.721   1146.2 433.721
        1155.7 433.430   1165.1 433.140   1174.5 433.140   1184.0 433.140   1193.4 433.140
        1202.8 433.140   1212.3 433.430   1221.7 433.430   1231.1 433.721   1240.6 433.721
        1250.0 433.721   1259.4 433.721   1268.9 433.430   1278.3 433.140   1287.7 433.140
        1297.2 432.849   1306.6 432.849   1316.0 432.849   1325.5 432.849   1334.9 432.849
        1344.3 433.140   1353.8 433.140   1363.2 433.430   1372.6 433.721   1382.1 433.721
        1391.5 433.721   1400.9 433.721   1410.4 433.430   1419.8 433.140   1429.2 433.140
        1438.7 433.140   1448.1 433.140   1457.5 433.140   1467.0 433.430   1476.4 433.430
        1485.8 433.721   1495.3 433.721   1504.7 434.012   1514.2 434.012   1523.6 434.012
        1533.0 434.012   1542.5 434.012   1551.9 434.012   1561.3 434.012   1570.8 434.012
        1580.2 434.012   1589.6 434.012   1599.1 434.012   1608.5 434.012   1617.9 434.012
        1627.4 434.012   1636.8 434.012   1646.2 434.012   1655.7 434.012   1665.1 434.012
        1674.5 434.012   1684.0 434.012   1693.4 434.012   1702.8 434.302   1712.3 434.302
        1721.7 434.302   1731.1 434.593   1740.6 434.593   1750.0 434.593   1759.4 434.593
        1768.9 434.302   1778.3 434.302   1787.7 434.012   1797.2 434.012   1806.6 434.012
        1816.0 434.302   1825.5 434.593   1834.9 434.593   1844.3 434.884   1853.8 434.593
        1863.2 434.302   1872.6 434.302   1882.1 434.012   1891.5 434.012   1900.9 434.012
        1910.4 434.012   1919.8 434.012   1929.2 434.012   1938.7 433.721   1948.1 433.430
        1957.5 433.140   1967.0 432.849   1976.4 432.558   1985.8 432.267   1995.3 431.977
        2004.7 431.977   2014.2 432.267   2023.6 432.558   2033.0 432.558   2042.5 432.849
        2051.9 433.140   2061.3 433.140   2070.8 433.430   2080.2 433.721   2089.6 433.721
        2099.1 434.012   2108.5 434.302   2117.9 434.302   2127.4 434.593   2136.8 434.884
        2146.2 434.593   2155.7 434.302   2165.1 434.302   2174.5 434.012   2184.0 434.012
        2193.4 434.012   2202.8 434.012   2212.3 434.012   2221.7 434.012   2231.1 434.012
        2240.6 434.012   2250.0 434.012   2259.4 434.012   2268.9 434.012   2278.3 434.012
        2287.7 434.012   2297.2 434.012   2306.6 434.302   2316.0 434.884   2325.5 435.174
        2334.9 435.465   2344.3 435.465   2353.8 435.465   2363.2 434.884   2372.6 434.593
        2382.1 434.302   2391.5 434.012   2400.9 434.012   2410.4 434.012   2419.8 434.012
        2429.2 434.012   2438.7 434.012   2448.1 434.012   2457.5 434.012   2467.0 434.012
        2476.4 434.012   2485.8 434.012   2495.3 434.012   2504.7 434.012   2514.2 434.012
        2523.6 434.012   2533.0 434.012   2542.5 434.012   2551.9 434.012   2561.3 434.012
        2570.8 434.012   2580.2 434.012   2589.6 434.012   2599.1 434.012   2608.5 434.012
        2617.9 434.012   2627.4 434.012   2636.8 434.012   2646.2 433.721   2655.7 433.721
        2665.1 433.140   2674.5 433.140   2684.0 433.140   2693.4 432.849   2702.8 432.849
        2712.3 432.849   2721.7 432.849   2731.1 432.849   2740.6 432.849   2750.0 432.849
        2759.4 433.140   2768.9 433.140   2778.3 433.430   2787.7 433.721   2797.2 433.721
        2806.6 434.012   2816.0 434.012   2825.5 434.012   2834.9 434.012   2844.3 434.012
        2853.8 434.012   2863.2 434.012   2872.6 434.012   2882.1 434.012   2891.5 434.012
        2900.9 434.012   2910.4 434.012   2919.8 434.012   2929.2 434.012   2938.7 434.012
        2948.1 434.012   2957.5 434.012   2967.0 434.012   2976.4 434.012   2985.8 434.012
        2995.3 434.012   3004.7 434.012   3014.2 434.012   3023.6 434.012   3033.0 434.012
        3042.5 434.012   3051.9 434.012   3061.3 434.302   3070.8 434.302   3080.2 434.593
        3089.6 434.884   3099.1 434.884   3108.5 434.884   3117.9 434.884   3127.4 434.884
        3136.8 434.884   3146.2 434.884   3155.7 434.593   3165.1 434.302   3174.5 434.302
        3184.0 434.012   3193.4 434.012   3202.8 434.012   3212.3 434.012   3221.7 434.012
        3231.1 434.012   3240.6 434.012   3259.4 434.012   3268.9 434.012   3278.3 434.012
        3287.7 434.012   3297.2 434.012   3316.0 434.593   3325.5 434.593   3334.9 434.593
        3344.3 434.884   3353.8 434.593   3363.2 434.302   3372.6 434.593   3382.1 434.012
        3391.5 434.012   3400.9 434.012   3410.4 434.012   3419.8 434.012   3429.2 434.012
        3438.7 434.012   3467.0 434.593   3476.4 434.593   3485.8 434.593   3523.6 434.593
        3533.0 434.302   3542.5 434.012   3551.9 434.012   3589.6 435.174   3599.1 434.884
        3636.8 434.012   3655.7 434.593   3665.1 434.593   3674.5 434.593   3684.0 435.174
        3693.4 434.593   3702.8 434.593   3712.3 434.593   3721.7 434.593   3731.1 434.302
        3750.0 434.012   3759.4 434.012   3768.9 434.012   3778.3 434.012   3787.7 434.012
        3797.2 434.012   3834.9 434.593   3844.3 434.884   3853.8 434.302   3863.2 434.012
        3938.7 432.849
    """,
    (6, 'rate_time', 'measurements'): """
        0.0 0.01853   3.5 0.02725   10.6 0.00327   27.2 0.03161   46.1 0.04106
        60.3 0.05342   81.6 0.07049   121.3 0.10560   131.2 0.11882   152.5 0.14208
        159.6 0.14535   166.7 0.15734   187.9 0.18387   202.1 0.21403   212.8 0.20894
        223.4 0.21911   237.6 0.20203   244.7 0.22347   258.9 0.22856   266.0 0.23510
        280.1 0.21039   294.3 0.23147   308.5 0.24310   315.6 0.23219   329.8 0.23438
        329.8 0.22275   351.1 0.23946   379.4 0.21693   386.5 0.23074   400.7 0.21766
        448.0 0.18302   464.5 0.20821   471.6 0.18641   492.9 0.21911   528.4 0.16824
        535.5 0.19077   542.6 0.18823   556.7 0.15952   563.8 0.18496   588.7 0.18023
        592.2 0.17442   617.0 0.17006   656.0 0.16533   656.0 0.15007   684.4 0.17406
        705.7 0.16679   727.0 0.15516   734.0 0.15298   755.3 0.13481   762.4 0.16461
        790.8 0.14426   797.9 0.15225   822.7 0.14644   840.4 0.15589   847.5 0.12754
        854.6 0.15516   861.7 0.14244   871.2 0.13166   886.5 0.14062   918.4 0.15734
        922.0 0.13990   953.9 0.15007   953.9 0.13154   989.4 0.14426   1010.6 0.14353
        1010.6 0.13917   1031.9 0.14426   1060.3 0.14898   1067.4 0.12682   1074.5 0.13554
        1092.2 0.14898   1131.2 0.13917   1131.2 0.13263   1152.5 0.14062   1166.7 0.15007
        1173.8 0.11519   1193.6 0.13394   1202.1 0.13772   1209.2 0.12754   1223.4 0.13263
        1244.7 0.14062   1255.3 0.11664   1258.9 0.13336   1280.1 0.13118   1294.3 0.12500
        1305.0 0.12972   1315.6 0.14535   1340.4 0.11846   1344.0 0.13263   1379.4 0.13699
        1400.7 0.12609   1404.3 0.13154   1436.2 0.12028   1457.4 0.13917   1457.4 0.11664
        1471.6 0.12318   1482.3 0.11156   1514.2 0.12064   1528.4 0.11737   1549.6 0.11010
        1563.8 0.10538   1585.1 0.10211   1592.2 0.12028   1599.3 0.11882   1615.8 0.11107
        1648.9 0.10356   1656.0 0.12246   1656.0 0.10501   1677.3 0.09266   1684.4 0.11301
        1691.5 0.09702   1727.0 0.10065   1727.0 0.08830   1776.6 0.08612   1787.2 0.09484
        1797.9 0.06940   1815.6 0.07631   1833.3 0.06577   1858.2 0.07667   1883.0 0.05632
        1918.4 0.03815   1932.6 0.04397   1946.8 0.03670   1968.1 0.02217   1982.3 0.03234
        1989.4 0.02725   1996.5 0.02144   2013.0 0.01853   2031.9 0.02798   2053.2 0.01635
        2060.3 0.02798   2078.0 0.01308   2102.8 0.00763   2106.4 0.02580   2131.2 0.02071
        2152.5 0.01199   2163.1 0.01999   2187.9 0.01853   2187.9 0.00836   2195.0 0.01635
        2223.4 0.00545   2226.2 0.01185   2244.7 0.00618   2280.1 0.01999   2315.6 0.01635
        2319.1 0.00509   2336.9 0.00400   2351.1 0.01490   2358.2 0.01163   2400.7 0.00545
        2422.0 0.00981   2446.8 0.00400   2453.9 0.01126   2495.3 0.00569   2528.4 0.01126
        2578.0 0.00545   2599.3 0.00981   2648.9 0.00908   2648.9 0.00000   2695.0 0.00400
        2727.0 0.00000   2734.0 0.00690   2758.9 0.00472   2797.9 0.01999   2819.1 0.01126
        2893.6 0.00436   2961.0 0.00545
    """,
    (6, 'rate_time', 'published_model'): """
        3.5 0.01926   10.6 0.01999   17.7 0.02108   24.8 0.02253   31.9 0.02362
        39.0 0.02580   46.1 0.02980   53.2 0.03161   60.3 0.03706   67.4 0.04033
        74.5 0.04469   81.6 0.05015   88.7 0.05560   95.7 0.05959   102.8 0.06686
        109.9 0.07086   117.0 0.07776   124.1 0.08503   131.2 0.09012   138.3 0.09811
        145.4 0.10356   152.5 0.11047   159.6 0.11737   166.7 0.12427   173.8 0.13045
        180.9 0.13808   187.9 0.14390   195.0 0.14935   202.1 0.15516   209.2 0.16061
        216.3 0.16570   223.4 0.16860   230.5 0.17224   237.6 0.17551   244.7 0.17805
        251.8 0.18132   258.9 0.18423   266.0 0.18677   273.0 0.18895   280.1 0.19113
        287.2 0.19331   294.3 0.19477   301.4 0.19658   308.5 0.19804   315.6 0.19949
        322.7 0.20022   329.8 0.20167   336.9 0.20240   344.0 0.20385   351.1 0.20494
        358.2 0.20603   365.2 0.20712   372.3 0.20821   379.4 0.20930   386.5 0.21039
        393.6 0.21148   400.7 0.21185   407.8 0.21148   414.9 0.21003   422.0 0.20894
        429.1 0.20749   436.2 0.20603   443.3 0.20494   450.4 0.20349   457.4 0.20167
        464.5 0.20022   471.6 0.19804   478.7 0.19658   485.8 0.19404   492.9 0.19295
        500.0 0.19077   507.1 0.18859   514.2 0.18641   521.3 0.18387   528.4 0.18169
        535.5 0.17987   542.6 0.17842   549.6 0.17624   556.7 0.17442   563.8 0.17297
        570.9 0.17115   578.0 0.16897   585.1 0.16824   592.2 0.16642   599.3 0.16497
        606.4 0.16352   613.5 0.16170   620.6 0.16061   627.7 0.15952   634.8 0.15807
        641.8 0.15661   648.9 0.15589   656.0 0.15516   663.1 0.15407   670.2 0.15298
        677.3 0.15189   684.4 0.15080   691.5 0.14971   698.6 0.14789   705.7 0.14717
        712.8 0.14571   719.9 0.14499   727.0 0.14390   734.0 0.14281   741.1 0.14208
        748.2 0.14099   755.3 0.14062   762.4 0.13990   769.5 0.13953   776.6 0.13917
        783.7 0.13808   790.8 0.13772   797.9 0.13735   805.0 0.13699   812.1 0.13626
        819.1 0.13590   826.2 0.13554   833.3 0.13517   840.4 0.13481   847.5 0.13481
        854.6 0.13517   861.7 0.13517   868.8 0.13590   875.9 0.13590   883.0 0.13626
        890.1 0.13663   897.2 0.13663   904.3 0.13663   911.3 0.13663   918.4 0.13699
        925.5 0.13699   932.6 0.13699   939.7 0.13699   946.8 0.13663   953.9 0.13663
        961.0 0.13590   968.1 0.13590   975.2 0.13590   982.3 0.13517   989.4 0.13517
        996.5 0.13445   1003.5 0.13408   1010.6 0.13336   1017.7 0.13263   1024.8 0.13190
        1031.9 0.13118   1039.0 0.13045   1046.1 0.13009   1053.2 0.12972   1060.3 0.12972
        1067.4 0.12972   1074.5 0.12972   1081.6 0.12972   1088.7 0.12972   1095.7 0.12936
        1102.8 0.12936   1109.9 0.12863   1117.0 0.12863   1124.1 0.12791   1131.2 0.12791
        1138.3 0.12754   1145.4 0.12645   1152.5 0.12573   1159.6 0.12500   1166.7 0.12427
        1173.8 0.12318   1180.9 0.12246   1187.9 0.12137   1195.0 0.12064   1202.1 0.12028
        1209.2 0.11991   1216.3 0.11991   1223.4 0.11991   1230.5 0.11991   1237.6 0.11991
        1244.7 0.11991   1251.8 0.11991   1258.9 0.11991   1266.0 0.11991   1273.0 0.11919
        1280.1 0.11919   1287.2 0.11882   1294.3 0.11882   1301.4 0.11810   1308.5 0.11737
        1315.6 0.11701   1322.7 0.11664   1329.8 0.11592   1336.9 0.11519   1344.0 0.11446
        1351.1 0.11446   1358.2 0.11301   1365.2 0.11265   1372.3 0.11192   1379.4 0.11156
        1386.5 0.11083   1393.6 0.11010   1400.7 0.10938   1407.8 0.10865   1414.9 0.10828
        1422.0 0.10792   1429.1 0.10756   1436.2 0.10719   1443.3 0.10683   1450.4 0.10647
        1457.4 0.10610   1464.5 0.10574   1471.6 0.10538   1478.7 0.10501   1485.8 0.10465
        1492.9 0.10392   1500.0 0.10320   1507.1 0.10211   1514.2 0.10102   1521.3 0.09993
        1528.4 0.09920   1535.5 0.09847   1542.6 0.09738   1549.6 0.09702   1556.7 0.09666
        1563.8 0.09593   1570.9 0.09593   1578.0 0.09557   1585.1 0.09520   1592.2 0.09484
        1599.3 0.09484   1606.4 0.09411   1613.5 0.09375   1620.6 0.09302   1627.7 0.09266
        1634.8 0.09193   1641.8 0.09121   1648.9 0.09048   1656.0 0.08939   1663.1 0.08866
        1670.2 0.08794   1677.3 0.08721   1684.4 0.08648   1691.5 0.08576   1698.6 0.08467
        1705.7 0.08394   1712.8 0.08321   1719.9 0.08285   1727.0 0.08249   1734.0 0.08176
        1741.1 0.08103   1748.2 0.08031   1755.3 0.07958   1762.4 0.07885   1769.5 0.07776
        1776.6 0.07667   1783.7 0.07558   1790.8 0.07522   1797.9 0.07449   1805.0 0.07376
        1812.1 0.07304   1819.1 0.07267   1826.2 0.07195   1833.3 0.07158   1840.4 0.07086
        1847.5 0.06977   1854.6 0.06904   1861.7 0.06759   1868.8 0.06650   1875.9 0.06541
        1883.0 0.06432   1890.1 0.06323   1897.2 0.06250   1904.3 0.06141   1911.3 0.06068
        1918.4 0.06032   1925.5 0.05996   1932.6 0.05850   1939.7 0.05669   1946.8 0.05487
        1953.9 0.05269   1961.0 0.04978   1968.1 0.04724   1975.2 0.04433   1982.3 0.04142
        1989.4 0.03924   1996.5 0.03743   2003.5 0.03597   2010.6 0.03525   2017.7 0.03597
        2024.8 0.03634   2031.9 0.03670   2039.0 0.03743   2046.1 0.03779   2053.2 0.03779
        2060.3 0.03779   2067.4 0.03779   2074.5 0.03779   2081.6 0.03779   2088.7 0.03779
        2095.7 0.03743   2102.8 0.03670   2109.9 0.03634   2117.0 0.03561   2124.1 0.03488
        2131.2 0.03416   2138.3 0.03343   2145.4 0.03234   2152.5 0.03125   2159.6 0.03016
        2166.7 0.02943   2173.8 0.02871   2180.9 0.02725   2187.9 0.02653   2195.0 0.02507
        2202.1 0.02398   2209.2 0.02289   2216.3 0.02144   2223.4 0.01999   2230.5 0.01890
        2237.6 0.01672   2244.7 0.01562   2251.8 0.01344   2258.9 0.01199   2266.0 0.00981
        2273.0 0.00836   2280.1 0.00581   2287.2 0.00509   2294.3 0.00363   2301.4 0.00254
        2308.5 0.00218   2315.6 0.00182   2322.7 0.00145   2329.8 0.00109   2336.9 0.00073
        2344.0 0.00073   2351.1 0.00036   2358.2 0.00036   2365.2 0.00073   2372.3 0.00073
        2379.4 0.00073   2386.5 0.00036   2393.6 0.00036   2400.7 0.00036   2407.8 0.00036
        2414.9 0.00036   2422.0 0.00073   2429.1 0.00036   2436.2 0.00036   2443.3 0.00036
        2450.4 0.00036   2457.4 0.00036   2464.5 0.00036   2471.6 0.00036   2478.7 0.00036
        2485.8 0.00036   2492.9 0.00073   2500.0 0.00073   2507.1 0.00036   2514.2 0.00036
        2521.3 0.00036   2528.4 0.00036   2535.5 0.00036   2542.6 0.00036   2549.6 0.00036
        2556.7 0.00073   2563.8 0.00073   2570.9 0.00073   2578.0 0.00036   2585.1 0.00036
        2592.2 0.00036   2599.3 0.00036   2606.4 0.00036   2613.5 0.00036   2620.6 0.00036
        2627.7 0.00036   2634.8 0.00036   2641.8 0.00036   2648.9 0.00036   2656.0 0.00036
        2663.1 0.00036   2670.2 0.00036   2677.3 0.00036   2684.4 0.00036   2691.5 0.00036
        2698.6 0.00036   2705.7 0.00036   2712.8 0.00036   2719.9 0.00036   2727.0 0.00036
        2734.0 0.00036   2741.1 0.00036   2748.2 0.00036   2755.3 0.00036   2762.4 0.00036
        2769.5 0.00036   2776.6 0.00073   2783.7 0.00073   2790.8 0.00036   2797.9 0.00036
        2805.0 0.00036   2812.1 0.00036   2819.1 0.00036   2826.2 0.00036   2833.3 0.00073
        2840.4 0.00036   2847.5 0.00036   2854.6 0.00036   2861.7 0.00036   2868.8 0.00036
        2875.9 0.00036   2883.0 0.00036   2890.1 0.00036   2897.2 0.00036   2904.3 0.00036
        2911.3 0.00036   2918.4 0.00036   2925.5 0.00036   2932.6 0.00036   2939.7 0.00036
        2946.8 0.00036   2953.9 0.00036   2961.0 0.00036   2968.1 0.00073   2975.2 0.00073
        2982.3 0.00073   2989.4 0.00073   2996.5 0.00073
    """,
    (6, 'rate_moisture', 'measurements'): """
        0.00 0.00581   0.00 0.01999   0.00 0.01526   1.59 0.00327   2.23 0.01054
        2.87 0.00763   3.50 0.01490   4.14 0.01853   4.78 0.02253   5.41 0.02725
        5.73 0.03270   6.05 0.04397   6.37 0.04179   7.32 0.05632   8.17 0.05996
        11.14 0.07667   11.78 0.06577   12.74 0.07086   13.69 0.07449   16.88 0.09484
        17.51 0.08612   18.79 0.08285   18.79 0.07885   20.70 0.10065   21.97 0.08830
        22.82 0.08539   23.88 0.09920   25.15 0.09702   25.79 0.11301   27.06 0.09230
        28.34 0.12246   28.97 0.10574   30.25 0.10356   31.52 0.09266   33.11 0.11119
        34.39 0.10211   35.34 0.11882   36.62 0.12100   37.57 0.10211   38.53 0.10574
        39.80 0.11010   42.35 0.11737   44.26 0.12028   47.12 0.12246   48.08 0.11156
        50.62 0.13917   51.26 0.11664   52.75 0.12003   55.72 0.12028   57.31 0.13154
        58.90 0.12609   59.22 0.11119   62.09 0.13699   62.41 0.11410   65.27 0.13190
        66.54 0.11810   69.30 0.14523   70.37 0.12827   71.64 0.12464   72.28 0.13045
        75.71 0.11650   75.78 0.13445   78.01 0.14062   80.55 0.13263   81.83 0.12682
        83.42 0.13336   85.01 0.13772   85.65 0.13481   87.56 0.11519   88.20 0.15007
        90.74 0.14062   92.02 0.13263   94.56 0.13917   95.84 0.13190   97.75 0.14898
        101.25 0.13554   104.12 0.14898   107.30 0.14426   109.21 0.13917   110.17 0.13517
        112.08 0.12972   113.67 0.14426   116.21 0.15007   118.12 0.13118   118.76 0.15007
        120.04 0.13263   123.22 0.15734   123.54 0.13990   127.04 0.14062   128.31 0.13190
        130.86 0.15516   131.50 0.14281   132.77 0.12754   134.68 0.15625   135.96 0.14644
        137.23 0.13699   139.46 0.15225   142.32 0.14426   142.96 0.13917   145.51 0.16461
        146.57 0.13433   149.33 0.15371   153.15 0.14898   153.79 0.16679   156.97 0.17406
        160.15 0.16461   162.06 0.16679   163.34 0.16097   165.25 0.16315   167.48 0.17006
        169.71 0.16315   171.62 0.17914   174.16 0.17406   176.07 0.18169   177.35 0.18496
        179.26 0.15952   181.17 0.18786   182.44 0.19077   184.35 0.16824   185.94 0.18314
        187.54 0.18859   190.72 0.21911   191.99 0.19586   194.54 0.18568   195.81 0.20821
        198.36 0.20203   200.27 0.18278   202.50 0.21766   204.73 0.21621   206.64 0.21039
        208.55 0.21911   210.88 0.21669   213.01 0.23074   214.92 0.21766   219.38 0.23946
        221.29 0.21548   224.47 0.23438   226.70 0.22275   228.93 0.23219   230.84 0.24310
        232.75 0.23074   235.29 0.21039   238.48 0.23438   240.39 0.22856   242.30 0.23583
        244.85 0.22347   246.76 0.20203   248.67 0.21911   251.21 0.20894   253.12 0.21403
        256.31 0.18423   258.86 0.15770   260.13 0.14571   261.40 0.14172   263.31 0.11882
        264.59 0.10538   267.13 0.07449   267.77 0.07086   267.77 0.01890   269.04 0.00327
        270.00 0.02725
    """,
    (6, 'rate_moisture', 'published_model'): """
        0.00 0.02471   0.32 0.01599   0.96 0.02616   1.59 0.02943   2.23 0.03270
        2.87 0.03488   3.50 0.03670   4.14 0.03743   4.78 0.03779   5.41 0.03779
        6.05 0.03743   6.69 0.03670   7.32 0.03597   7.96 0.03888   8.60 0.04215
        9.23 0.04615   9.87 0.04978   10.51 0.05342   11.14 0.05959   11.78 0.06032
        12.42 0.06105   13.05 0.06177   13.69 0.06323   14.33 0.06432   14.96 0.06577
        15.60 0.06759   16.24 0.06868   16.88 0.07013   17.51 0.07122   18.15 0.07158
        18.79 0.07231   19.42 0.07304   20.06 0.07376   20.70 0.07413   21.33 0.07522
        21.97 0.07594   22.61 0.07740   23.24 0.07849   23.88 0.07958   24.52 0.08031
        25.15 0.08140   25.79 0.08176   26.43 0.08249   27.06 0.08321   27.70 0.08394
        28.34 0.08394   28.97 0.08467   29.61 0.08539   30.25 0.08612   30.88 0.08685
        31.52 0.08757   32.16 0.08830   32.79 0.08903   33.43 0.08975   34.07 0.09048
        34.71 0.09121   35.34 0.09193   35.98 0.09193   36.62 0.09266   37.25 0.09339
        37.89 0.09411   38.53 0.09411   39.16 0.09484   39.80 0.09520   40.44 0.09520
        41.07 0.09593   41.71 0.09593   42.35 0.09629   42.98 0.09666   43.62 0.09702
        44.26 0.09775   44.89 0.09811   45.53 0.09884   46.17 0.09956   46.80 0.10029
        47.44 0.10102   48.08 0.10174   48.71 0.10247   49.35 0.10320   49.99 0.10356
        50.62 0.10429   51.26 0.10465   51.90 0.10501   52.54 0.10538   53.17 0.10538
        53.81 0.10574   54.45 0.10610   55.08 0.10647   55.72 0.10683   56.36 0.10683
        56.99 0.10719   57.63 0.10756   58.27 0.10756   58.90 0.10828   59.54 0.10828
        60.18 0.10901   60.81 0.10901   61.45 0.10938   62.09 0.11010   62.72 0.11083
        63.36 0.11156   64.00 0.11192   64.63 0.11228   65.27 0.11337   65.91 0.11374
        66.54 0.11446   67.18 0.11483   67.82 0.11555   68.46 0.11555   69.09 0.11628
        69.73 0.11664   70.37 0.11701   71.00 0.11737   71.64 0.11773   72.28 0.11810
        72.91 0.11846   73.55 0.11846   74.19 0.11919   74.82 0.11919   75.46 0.11919
        76.10 0.11919   76.73 0.11955   77.37 0.11991   78.01 0.11991   78.64 0.11991
        79.28 0.11991   79.92 0.11991   80.55 0.11991   81.19 0.11991   81.83 0.11991
        82.46 0.11991   83.10 0.11991   83.74 0.11991   84.38 0.11991   85.01 0.11991
        85.65 0.11991   86.29 0.12028   86.92 0.12064   87.56 0.12137   88.20 0.12173
        88.83 0.12246   89.47 0.12318   90.11 0.12391   90.74 0.12427   91.38 0.12500
        92.02 0.12573   92.65 0.12609   93.29 0.12682   93.93 0.12718   94.56 0.12754
        95.20 0.12791   95.84 0.12791   96.47 0.12791   97.11 0.12827   97.75 0.12863
        98.38 0.12863   99.02 0.12900   99.66 0.12936   100.29 0.12936   100.93 0.12972
        101.57 0.12972   102.21 0.12972   102.84 0.12936   103.48 0.12936   104.12 0.12972
        104.75 0.12972   105.39 0.12972   106.03 0.12972   106.66 0.12972   107.30 0.12972
        107.94 0.13009   108.57 0.13045   109.21 0.13081   109.85 0.13154   110.48 0.13154
        111.12 0.13227   111.76 0.13227   112.39 0.13299   113.03 0.13336   113.67 0.13372
        114.30 0.13408   114.94 0.13445   115.58 0.13481   116.21 0.13517   116.85 0.13517
        117.49 0.13517   118.12 0.13590   118.76 0.13590   119.40 0.13590   120.04 0.13626
        120.67 0.13626   121.31 0.13663   121.95 0.13663   122.58 0.13663   123.22 0.13663
        123.86 0.13663   124.49 0.13663   125.13 0.13663   125.77 0.13663   126.40 0.13663
        127.04 0.13663   127.68 0.13663   128.31 0.13663   128.95 0.13663   129.59 0.13663
        130.22 0.13663   130.86 0.13663   131.50 0.13626   132.13 0.13590   132.77 0.13590
        133.41 0.13590   134.04 0.13517   134.68 0.13517   135.32 0.13517   135.96 0.13445
        136.59 0.13445   137.23 0.13445   137.87 0.13445   138.50 0.13481   139.14 0.13517
        139.78 0.13517   140.41 0.13554   141.05 0.13590   141.69 0.13590   142.32 0.13590
        142.96 0.13626   143.60 0.13663   144.23 0.13663   144.87 0.13735   145.51 0.13808
        146.14 0.13808   146.78 0.13881   147.42 0.13881   148.05 0.13917   148.69 0.13990
        149.33 0.14026   149.96 0.14062   150.60 0.14099   151.24 0.14135   151.88 0.14208
        152.51 0.14244   153.15 0.14317   153.79 0.14353   154.42 0.14426   155.06 0.14499
        155.70 0.14535   156.33 0.14608   156.97 0.14644   157.61 0.14717   158.24 0.14789
        158.88 0.14862   159.52 0.14935   160.15 0.14971   160.79 0.15044   161.43 0.15080
        162.06 0.15153   162.70 0.15225   163.34 0.15225   163.97 0.15298   164.61 0.15371
        165.25 0.15443   165.88 0.15443   166.52 0.15516   167.16 0.15589   167.79 0.15661
        168.43 0.15698   169.07 0.15770   169.71 0.15843   170.34 0.15879   170.98 0.15952
        171.62 0.16025   172.25 0.16097   172.89 0.16170   173.53 0.16206   174.16 0.16279
        174.80 0.16315   175.44 0.16388   176.07 0.16497   176.71 0.16570   177.35 0.16642
        177.98 0.16751   178.62 0.16824   179.26 0.16933   179.89 0.17006   180.53 0.17078
        181.17 0.17188   181.80 0.17297   182.44 0.17333   183.08 0.17442   183.71 0.17515
        184.35 0.17624   184.99 0.17696   185.62 0.17805   186.26 0.17878   186.90 0.17951
        187.54 0.18060   188.17 0.18132   188.81 0.18241   189.45 0.18314   190.08 0.18423
        190.72 0.18496   191.36 0.18605   191.99 0.18677   192.63 0.18786   193.27 0.18895
        193.90 0.18968   194.54 0.19041   195.18 0.19113   195.81 0.19186   196.45 0.19259
        197.09 0.19331   197.72 0.19404   198.36 0.19477   199.00 0.19549   199.63 0.19622
        200.27 0.19695   200.91 0.19767   201.54 0.19840   202.18 0.19913   202.82 0.19985
        203.46 0.20058   204.09 0.20131   204.73 0.20203   205.37 0.20276   206.00 0.20349
        206.64 0.20422   207.28 0.20458   207.91 0.20531   208.55 0.20603   209.19 0.20603
        209.82 0.20676   210.46 0.20712   211.10 0.20749   211.73 0.20821   212.37 0.20858
        213.01 0.20894   213.64 0.20967   214.28 0.21003   214.92 0.21039   215.55 0.21076
        216.19 0.21112   216.83 0.21148   217.46 0.21221   218.10 0.21221   218.74 0.21221
        219.38 0.21185   220.01 0.21112   220.65 0.21039   221.29 0.21003   221.92 0.20967
        222.56 0.20894   223.20 0.20821   223.83 0.20749   224.47 0.20712   225.11 0.20676
        225.74 0.20603   226.38 0.20531   227.02 0.20494   227.65 0.20458   228.29 0.20385
        228.93 0.20312   229.56 0.20276   230.20 0.20240   230.84 0.20167   231.47 0.20131
        232.11 0.20094   232.75 0.20022   233.38 0.19949   234.02 0.19949   234.66 0.19876
        235.29 0.19804   235.93 0.19804   236.57 0.19731   237.21 0.19658   237.84 0.19622
        238.48 0.19549   239.12 0.19440   239.75 0.19368   240.39 0.19259   241.03 0.19150
        241.66 0.19077   242.30 0.18932   242.94 0.18859   243.57 0.18714   244.21 0.18641
        244.85 0.18532   245.48 0.18423   246.12 0.18350   246.76 0.18205   247.39 0.18060
        248.03 0.17914   248.67 0.17805   249.30 0.17660   249.94 0.17478   250.58 0.17297
        251.21 0.17115   251.85 0.16933   252.49 0.16788   253.12 0.16570   253.76 0.16497
        254.40 0.16279   255.04 0.16061   255.67 0.15698   256.31 0.15298   256.95 0.14935
        257.58 0.14426   258.22 0.13953   258.86 0.13263   259.49 0.12791   260.13 0.12246
        260.77 0.11628   261.40 0.10974   262.04 0.10465   262.68 0.09956   263.31 0.09230
        263.95 0.08685   264.59 0.08067   265.22 0.07267   265.86 0.06831   266.50 0.05778
        267.13 0.05269   267.77 0.04542   268.41 0.03743   269.04 0.02980   269.68 0.02471
        270.00 0.01962
    """,
}


PAPER_AXES = {
    2: ((13000, 50, 55), (16000, 290, 360), (16000, 290, 360), (16000, 290, 360)),
    4: ((14000, 50, 55), (16000, 290, 360), (16000, 290, 360), (16000, 290, 360), (12500, 0, 0.1), (270, 0, 0.1)),
    5: ((6000, 51, 56), (8000, 300, 400), (8000, 300, 400), (8000, 300, 400), (6000, 0, 0.14), (250, 0, 0.14)),
    6: ((3000, 51, 56), (4000, 250, 450), (4000, 250, 450), (4000, 250, 450), (3000, 0, 0.25), (270, 0, 0.25)),
}


def read_literature_series(figure: int, panel: str, series: str) -> np.ndarray:
    return np.fromstring(LITERATURE_SERIES[figure, panel, series], sep=" ").reshape(-1, 2)


def drying_reference_case(case: str, density_source: str = "specimen") -> tuple[DryingConfig, np.ndarray]:
    diameter_mm, gas_C, critical, transition_end, beta, re, alpha, duration, initial_K = DRYING_CASE_PARAMETERS[case]
    d = diameter_mm * 1e-3
    volume = math.pi * d**3 / 6.0
    mass0_g, dry_mass_g = DRYING_WEIGHED_MASS_G[case]
    mass0_kg = 1e-3 * mass0_g
    dry_mass_kg = 1e-3 * dry_mass_g
    config = DryingConfig(
        diameter_m=d, dry_density_kg_m3=dry_mass_kg / volume if density_source == "specimen" else None,
        initial_water_wet_fraction=(mass0_kg - dry_mass_kg) / mass0_kg,
        initial_temperature_K=initial_K, gas_temperature_K=gas_C + 273.15,
        porosity=0.25, critical_water_kg_m3=critical, transition_end_water_kg_m3=transition_end,
        reynolds=re, mass_transfer_alpha=alpha, diffusion_beta=beta,
        duration_s=duration, output_step_s=10.0, max_step_s=10.0,
    )
    figure = PAPER_CASE_FIGURES[case][-1]
    return config, read_literature_series(figure, "mass", "measurements")


def axisymmetric_temperature_probes(history: AxisymmetricDryingHistory):
    weights = np.diff(history.mu_faces)
    mean_radial = np.average(history.temperature_K, axis=2, weights=weights)
    radii = history.radial_centers_m
    core = (radii[1]**2 * mean_radial[:, 0] - radii[0]**2 * mean_radial[:, 1]) / (radii[1]**2 - radii[0]**2)
    middle = np.array([np.interp(0.5 * history.radial_faces_m[-1], radii, line) for line in mean_radial])
    surface = np.average(history.surface_temperature_K, axis=1, weights=weights)
    return core, middle, surface


def save_axisymmetric_drying_results(history: AxisymmetricDryingHistory, output: Path,
                                     reference: np.ndarray | None, make_plots: bool):
    time = history.time_s
    mass0 = history.dry_mass_kg + history.water_mass_kg[0]
    pellet_mass = mass0 - history.outflow_water_kg
    core, middle, surface = axisymmetric_temperature_probes(history)
    upstream = history.upstream_index
    columns = {
        "time_s": time,
        "pellet_mass_g": 1e3 * pellet_mass,
        "liquid_water_g": 1e3 * history.water_mass_kg,
        "pore_water_vapour_g": 1e3 * history.vapour_mass_kg,
        "liquid_water_wet_basis_pct": 100.0 * history.water_mass_kg / pellet_mass,
        "net_mass_loss_pct": 100.0 * history.outflow_water_kg / mass0,
        "core_temperature_C": core - 273.15,
        "middle_temperature_C": middle - 273.15,
        "surface_mean_temperature_C": surface - 273.15,
        "upstream_surface_band_temperature_C": history.surface_temperature_K[:, upstream] - 273.15,
        "downstream_surface_band_temperature_C": history.surface_temperature_K[:, -1 - upstream] - 273.15,
        "gas_temperature_K": history.gas_temperature_K,
        "evaporation_mg_s": 1e6 * history.evaporation_rate_kg_s,
        "film_evaporation_mg_s": 1e6 * history.film_evaporation_rate_kg_s,
        "internal_evaporation_mg_s": 1e6 * history.internal_evaporation_rate_kg_s,
        "wet_surface_fraction": history.wet_surface_fraction,
        "outlet_water_vapour_mg_s": 1e6 * history.outlet_vapour_rate_kg_s,
        "outlet_pressure_driven_water_vapour_mg_s": 1e6 * history.outlet_pressure_rate_kg_s,
        "net_outlet_water_g": 1e3 * history.outflow_water_kg,
        "water_balance_residual_kg": history.mass_balance_residual_kg,
        "surface_heat_W": history.surface_heat_W,
        "latent_heat_W": history.latent_heat_W,
        "energy_residual_W": history.energy_residual_W,
    }
    with (output / "drying_history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(zip(*columns.values()))

    s = history.radial_centers_m[:, None]
    mu = history.mu_centers[None, :]
    np.savez_compressed(
        output / "drying_axisymmetric_fields.npz",
        time_s=time, radial_faces_m=history.radial_faces_m, radial_centers_m=s[:, 0],
        mu_faces=history.mu_faces, mu_centers=mu[0], volumes_m3=history.volumes_m3,
        r_m=s * np.sqrt(1.0 - mu**2), z_m=s * mu,
        temperature_K=history.temperature_K, initial_water_kg_m3_pellet=history.initial_water_kg_m3,
        water_kg_m3_pellet=history.water_kg_m3, vapour_density_kg_m3_pore=history.vapour_density_kg_m3,
        liquid_water_mass_kg=history.water_mass_kg, pore_water_vapour_mass_kg=history.vapour_mass_kg,
        pellet_mass_kg=pellet_mass, surface_temperature_K=history.surface_temperature_K,
        gas_temperature_K=history.gas_temperature_K, front_water_fraction=history.options.front_water_fraction,
        wet_surface_fraction=history.wet_surface_fraction,
        film_evaporation_rate_kg_s=history.film_evaporation_rate_kg_s,
        internal_evaporation_rate_kg_s=history.internal_evaporation_rate_kg_s,
    )
    save_drying_mass_comparison(time, pellet_mass, output, reference)
    if make_plots:
        current_panels = {
            key: {"current_model": data} for key, data in paper_model_coordinates(history, history).items()
        }
        plot_drying_panels(current_panels, output / "drying_history.png")


def axisymmetric_front_times(history: AxisymmetricDryingHistory) -> np.ndarray | None:
    level = history.options.front_water_fraction * history.initial_water_kg_m3
    has_front = (history.water_kg_m3.min(axis=(1, 2)) < level) & (history.water_kg_m3.max(axis=(1, 2)) > level)
    indices = np.flatnonzero(has_front)
    if not indices.size:
        return None
    sample = np.rint(np.linspace(0, indices.size - 1, min(indices.size, 4))).astype(int)
    last = min(indices[-1] + 1, len(history.time_s) - 1)
    return np.unique(history.time_s[np.r_[0, indices[sample], last]])


def save_axisymmetric_drying_fronts(history: AxisymmetricDryingHistory, output: Path,
                                    times: np.ndarray, make_plots: bool) -> None:
    level = history.options.front_water_fraction
    upstream = history.upstream_index
    n_columns = min(3, len(times))
    n_rows = math.ceil(len(times) / n_columns)
    radius_m = history.radial_faces_m[-1]
    coord = np.linspace(-1.0, 1.0, 401)
    xx, zz = np.meshgrid(coord, coord)
    radial = np.hypot(xx, zz)
    mu = np.divide(zz, radial, out=np.zeros_like(radial), where=radial > 0.0)
    inside = radial <= 1.0
    sample_points = np.column_stack((radial[inside] * radius_m, mu[inside]))
    interpolator_grid = (
        np.r_[0.0, history.radial_centers_m, radius_m],
        np.r_[-1.0, history.mu_centers, 1.0],
    )
    fraction_removed = np.zeros(len(times))
    if history.water_mass_kg[0] > 0.0:
        fraction_removed = 1.0 - np.interp(times, history.time_s, history.water_mass_kg) / history.water_mass_kg[0]

    snapshots = []
    rows = []
    for time, removed in zip(times, fraction_removed):
        right = min(np.searchsorted(history.time_s, time, side="right"), len(history.time_s) - 1)
        left = max(right - 1, 0)
        weight = (time - history.time_s[left]) / (history.time_s[right] - history.time_s[left])
        values = (1.0 - weight) * history.water_kg_m3[left] + weight * history.water_kg_m3[right]
        normalized = values / history.initial_water_kg_m3 if history.initial_water_kg_m3 > 0.0 else np.zeros_like(values)
        extended = np.pad(normalized, 1, mode="edge")
        extended[0] = np.average(normalized[0], weights=np.diff(history.mu_faces))
        interpolator = RegularGridInterpolator(interpolator_grid, extended, bounds_error=False, fill_value=None)
        field = np.full_like(radial, np.nan)
        field[inside] = interpolator(sample_points)
        has_front = float(np.nanmin(field)) < level < float(np.nanmax(field))
        below_threshold = history.volumes_m3[normalized <= level].sum() / history.volumes_m3.sum()
        rows.append((time, 100.0 * removed, level, int(has_front), below_threshold,
                     float(normalized[-1, upstream]), float(normalized[-1, -1 - upstream])))
        if make_plots:
            snapshots.append((time, removed, field, has_front))

    np.savetxt(
        output / "drying_front_snapshots.csv", rows, delimiter=",", fmt="%.9g", comments="",
        header="time_s,initial_liquid_water_removed_pct,front_water_fraction,front_present,"
               "dry_volume_fraction_at_threshold,upstream_surface_band_water_over_initial,"
               "downstream_surface_band_water_over_initial",
    )
    if not make_plots:
        return

    directional = history.gas_direction is not None
    with plt.rc_context(PAPER_FONT_STYLE):
        fig, axes = plt.subplots(n_rows, n_columns, figsize=(2.85 * n_columns + 0.65, 2.72 * n_rows),
                                 squeeze=False, layout="constrained")
        for i, (ax, (time, removed, field, has_front)) in enumerate(zip(axes.flat, snapshots), 1):
            ax.set(xlim=(-1.06, 1.06), ylim=(-1.06, 1.06), aspect="equal")
            ax.axis("off")
            image = ax.pcolormesh(xx, zz, field, shading="auto", cmap="jet", vmin=0.0, vmax=1.0)
            ax.add_patch(Circle((0, 0), 1.0, fill=False, edgecolor="#242424", lw=0.8))
            if has_front:
                ax.contour(xx, zz, field, levels=[level], colors="white", linewidths=1.0)
            removed_label = f"{100.0 * removed:.2f}".rstrip("0").rstrip(".")
            if has_front and removed_label == "100":
                removed_label = ">99.99"
            ax.set_title(f"({chr(96 + i) if len(times) <= 26 else i})  {time:.1f} s  |  {removed_label}% removed",
                         fontweight="bold", fontsize=10)
        active_axes = list(axes.flat)[:len(snapshots)]
        for ax in list(axes.flat)[len(snapshots):]:
            ax.set_visible(False)
        colorbar = fig.colorbar(image, ax=active_axes, shrink=0.90, pad=0.025, aspect=22)
        colorbar.set_label(r"Local liquid water fraction, $W/W_0$")
        note = rf"White line  $W/W_0={level:g}$"
        if directional:
            note += "    |    Upward gas flow" if history.gas_direction == "up" else "    |    Downward gas flow"
        fig.supxlabel(note, fontsize=10)
        fig.savefig(output / "drying_front_snapshots.png", dpi=300, facecolor="white")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(6.5, 4.4), layout="constrained")
        ax.set(xlim=(-1.23, 1.1), ylim=(-1.08, 1.1), xlabel=r"$x/R_p$", ylabel=r"$z/R_p$", aspect="equal")
        ax.add_patch(Circle((0, 0), 1.0, fill=False, edgecolor="#242424", lw=1.05))
        ax.axvline(0.0, color="0.7", lw=0.7, ls=":")
        active = [(time, field) for time, _, field, has_front in snapshots if has_front]
        colors = plt.get_cmap("viridis")(np.linspace(0.08, 0.84, len(active)))
        lines = []
        for (time, field), color in zip(active, colors):
            ax.contour(xx, zz, field, levels=[level], colors=[color], linewidths=1.6)
            lines.append(Line2D([0], [0], color=color, lw=1.6, label=f"{time:.1f} s"))
        if directional:
            arrow_start, arrow_end = (0.26, 0.83) if history.gas_direction == "up" else (0.83, 0.26)
            ax.annotate("", xy=(-1.11, arrow_end), xytext=(-1.11, arrow_start),
                        arrowprops=dict(arrowstyle="-|>", color="#242424", lw=1.0))
            ax.text(-1.12, 0.90, "Gas", ha="center", va="bottom", fontsize=9)
        if lines:
            ax.legend(handles=lines, title=rf"$W/W_0={level:g}$",
                      loc="center left", bbox_to_anchor=(1.03, 0.5), frameon=False)
        else:
            ax.text(0.0, 0.0, "No front at the selected times", ha="center", va="center", fontsize=10)
        fig.savefig(output / "drying_front_evolution.png", dpi=300, facecolor="white")
        plt.close(fig)


def save_drying_mass_comparison(time: np.ndarray, pellet_mass_kg: np.ndarray, output: Path,
                               reference: np.ndarray | None) -> None:
    if reference is not None:
        reference = reference[(reference[:, 0] >= time[0]) & (reference[:, 0] <= time[-1])]
        if reference.size:
            calculated_mass = np.interp(reference[:, 0], time, pellet_mass_kg * 1e3)
            error = calculated_mass - reference[:, 1]
            observed_loss = reference[0, 1] - reference[:, 1]
            calculated_loss = calculated_mass[0] - calculated_mass
            np.savetxt(
                output / "literature_mass_comparison.csv",
                np.column_stack((reference, calculated_mass, error, observed_loss, calculated_loss,
                                 calculated_loss - observed_loss)),
                delimiter=",", comments="",
                header=("time_s,literature_mass_g,computed_mass_g,error_g,"
                        "literature_mass_loss_g,computed_mass_loss_g,mass_loss_error_g"),
            )
            print(f"Literature mass comparison (n={error.size}): RMSE={np.sqrt(np.mean(error**2)):.3f} g")


def save_drying_results(history: DryingHistory | AxisymmetricDryingHistory, output: Path,
                        reference: np.ndarray | None = None, make_plots: bool = True):
    output.mkdir(parents=True, exist_ok=True)
    if isinstance(history, AxisymmetricDryingHistory):
        save_axisymmetric_drying_results(history, output, reference, make_plots)
        return
    times = history.time_s
    temperatures = history.temperature_K
    r_centers = history.centers_m
    radius = history.faces_m[-1]
    water_mass = history.water_mass_kg
    pellet_mass = history.dry_mass_kg + water_mass
    loss_percent = 100.0 * (pellet_mass[0] - pellet_mass) / pellet_mass[0]
    front_radius = np.array([f.wet_radius_m for f in history.frames])
    film_weight = np.array([f.film_weight for f in history.frames])
    rate = np.array([f.drying_rate_kg_s for f in history.frames])
    film = np.array([f.film_rate_kg_s for f in history.frames])
    diffusion = np.array([f.diffusion_rate_kg_s for f in history.frames])
    darcy = np.array([f.darcy_rate_kg_s for f in history.frames])
    surface = np.array([f.surface_temperature_K for f in history.frames])
    gas = np.array([f.gas_temperature_K for f in history.frames])
    front_K = np.array([f.front_temperature_K for f in history.frames])
    core = temperatures[:, 0]
    mid = np.array([np.interp(radius / 2.0, r_centers, temp) for temp in temperatures])
    water_radial = np.stack([f.water_kg_m3 for f in history.frames])

    columns = {
        "time_s": times,
        "pellet_mass_g": pellet_mass * 1e3,
        "water_mass_g": water_mass * 1e3,
        "water_wet_basis_pct": 100.0 * water_mass / pellet_mass,
        "net_mass_loss_pct": loss_percent,
        "water_remaining_fraction": water_mass / water_mass[0] if water_mass[0] > 0.0 else np.zeros_like(times),
        "core_temperature_C": core - 273.15,
        "mid_temperature_C": mid - 273.15,
        "surface_temperature_C": surface - 273.15,
        "gas_temperature_K": gas,
        "wet_front_temperature_C": np.where(front_radius > 0.0, front_K - 273.15, np.nan),
        "wet_core_radius_mm": front_radius * 1e3,
        "surface_film_weight": film_weight,
        "total_evaporation_mg_s": rate * 1e6,
        "film_evaporation_mg_s": film * 1e6,
        "diffusion_evaporation_mg_s": diffusion * 1e6,
        "darcy_evaporation_mg_s": darcy * 1e6,
        "heat_in_W": np.array([f.heat_in_W for f in history.frames]),
        "latent_power_W": np.array([f.latent_heat_W for f in history.frames]),
        "vapour_sensible_power_W": np.array([f.vapour_sensible_W for f in history.frames]),
        "energy_residual_W": np.array([f.energy_residual_W for f in history.frames]),
    }
    with (output / "drying_history.csv").open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(columns)
        writer.writerows(zip(*columns.values()))

    np.savez_compressed(
        output / "drying_radial_fields.npz",
        time_s=times, r_faces_m=history.faces_m, r_centers_m=r_centers, temperature_K=temperatures,
        surface_temperature_K=surface, gas_temperature_K=gas,
        water_kg_m3_pellet=water_radial, water_mass_kg=water_mass,
        wet_core_radius_m=front_radius, pellet_mass_kg=pellet_mass,
    )

    save_drying_mass_comparison(times, pellet_mass, output, reference)

    if not make_plots:
        return

    current_panels = {
        key: {"current_model": data} for key, data in paper_model_coordinates(history, history).items()
    }
    plot_drying_panels(current_panels, output / "drying_history.png")
    with plt.rc_context(PAPER_FONT_STYLE):
        fig, axes = plt.subplots(2, 1, figsize=(8.5, 5.3), sharex=True, layout="constrained")
        time_edges = np.r_[times[0], 0.5 * (times[1:] + times[:-1]), times[-1]]
        for name, ax, field, label in (
            ("a", axes[0], temperatures - 273.15, "Temperature (°C)"),
            ("b", axes[1], water_radial, "Liquid water (kg/m³ pellet)"),
        ):
            heatmap = ax.pcolormesh(time_edges, history.faces_m / radius, field.T, cmap="turbo", shading="flat")
            fig.colorbar(heatmap, ax=ax, label=label, pad=0.02)
            ax.set_ylabel(r"$r/R_p$")
            ax.set_ylim(0.0, 1.0)
            ax.set_title(f"({name})", loc="left", fontweight="bold")
        valid_front = (front_radius > 0.0) & (front_radius < radius)
        if np.any(valid_front):
            axes[1].plot(times, np.where(valid_front, front_radius / radius, np.nan),
                         color="white", lw=1.1, ls="--", label="Wet front")
            axes[1].legend(frameon=True)
        axes[-1].set_xlabel("Time (s)")
        fig.savefig(output / "drying_radial_fields.png", dpi=300)
        plt.close(fig)


PAPER_PANELS = {
    "mass": ("time_s", "pellet_mass_g", "Time (s)", "Pellet weight (g)"),
    "surface": ("time_s", "surface_temperature_K", "Time (s)", "Pellet surface temperature (K)"),
    "center": ("time_s", "center_temperature_K", "Time (s)", "Pellet center temperature (K)"),
    "middle": ("time_s", "middle_temperature_K", "Time (s)", "Pellet middle temperature (K)"),
    "rate_time": ("time_s", "drying_rate_kg_m3_s", "Time (s)",
                  r"Drying rate (kg water·m$^{-3}_{\mathrm{pellet}}$·s$^{-1}$)"),
    "rate_moisture": ("water_kg_m3_pellet", "drying_rate_kg_m3_s",
                      r"Moisture (kg water·m$^{-3}$ pellet)",
                      r"Drying rate (kg water·m$^{-3}_{\mathrm{pellet}}$·s$^{-1}$)"),
}
PAPER_X_TICK_STEP = {
    2: (2000, 5000, 5000, 5000),
    4: (5000, 5000, 5000, 5000, 2000, 50),
    5: (1000, 2000, 2000, 2000, 1000, 50),
    6: (500, 1000, 1000, 1000, 500, 50),
}
PAPER_Y_TICK_STEP = {
    2: (1, 10, 10, 10),
    4: (1, 10, 10, 10, 0.02, 0.02),
    5: (1, 20, 20, 20, 0.02, 0.02),
    6: (1, 50, 50, 50, 0.05, 0.05),
}
PAPER_FONT_STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 10.5, "axes.labelweight": "bold",
    "mathtext.fontset": "stix",
    "xtick.direction": "in", "ytick.direction": "in",
}
DRYING_REFERENCE = "Tsukerman et al. (2007)"
DRYING_REFERENCE_DOI = "10.1016/j.minpro.2007.06.004"
PAPER_SERIES_STYLE = {
    "measurements": dict(color="#2149e6", marker="o", ls="none", ms=2.6, clip_on=False,
                         label=f"{DRYING_REFERENCE}\nExperimental data"),
    "published_model": dict(color="#d62728", lw=1.55, label=f"{DRYING_REFERENCE}\nModel prediction"),
    "gas": dict(color="#222222", lw=0.8, label=f"{DRYING_REFERENCE}\nMeasured gas temperature"),
    "current_model": dict(color="#13835b", lw=1.6, ls="-.", label="V6.9\nModel prediction"),
}


def select_front_times(history: DryingHistory | AxisymmetricDryingHistory,
                       requested: list[float] | None) -> np.ndarray:
    time = history.time_s
    if requested is not None:
        times = np.unique(np.asarray(requested, dtype=float))
        if not times.size or not np.isfinite(times).all() or times[0] < time[0] or times[-1] > time[-1]:
            raise ValueError(f"Front snapshot times must lie within {time[0]:g}–{time[-1]:g} s.")
        return times
    if isinstance(history, AxisymmetricDryingHistory):
        times = axisymmetric_front_times(history)
        if times is not None:
            return times
    water_removed = history.water_mass_kg[0] - history.water_mass_kg
    if water_removed[-1] <= 0:
        return np.linspace(time[0], time[-1], 6)
    levels = water_removed[-1] * np.array([0.0, 0.25, 0.50, 0.75, 0.90, 1.0])
    recorded_levels, first = np.unique(water_removed, return_index=True)
    return np.interp(levels, recorded_levels, time[first])


def save_drying_fronts(history: DryingHistory | AxisymmetricDryingHistory, output: Path, times: np.ndarray,
                       make_plots: bool = True) -> None:
    if isinstance(history, AxisymmetricDryingHistory):
        save_axisymmetric_drying_fronts(history, output, times, make_plots)
        return
    pellet_radius_m = history.faces_m[-1]
    wet_radius_m = np.interp(times, history.time_s, [frame.wet_radius_m for frame in history.frames])
    water_mass_kg = np.interp(times, history.time_s, history.water_mass_kg)
    wet_volume_m3 = (4.0 / 3.0) * math.pi * wet_radius_m**3
    wet_concentration = np.divide(
        water_mass_kg, wet_volume_m3, out=np.zeros_like(water_mass_kg), where=wet_volume_m3 > 0.0
    )
    initial_water = history.water_mass_kg[0]
    removal_pct = 100.0 * (1.0 - water_mass_kg / initial_water) if initial_water > 0.0 else np.zeros_like(times)
    radius_ratio = wet_radius_m / pellet_radius_m
    np.savetxt(
        output / "drying_front_snapshots.csv",
        np.column_stack((times, wet_radius_m * 1e3, radius_ratio, water_mass_kg, wet_concentration, removal_pct)),
        delimiter=",", fmt="%.8g", comments="",
        header="time_s,wet_core_radius_mm,wet_core_radius_over_pellet_radius,water_mass_kg,"
               "wet_core_water_kg_m3_pellet,initial_water_removed_pct",
    )
    if not make_plots:
        return

    with plt.rc_context(PAPER_FONT_STYLE):
        n_columns = min(3, len(times))
        n_rows = math.ceil(len(times) / n_columns)
        fig, axes = plt.subplots(n_rows, n_columns, figsize=(3.0 * n_columns + 0.9, 2.5 * n_rows),
                                 squeeze=False, layout="constrained")
        cmap = plt.get_cmap("jet")
        color_limit = max(float(wet_concentration.max()), initial_water / ((4.0 / 3.0) * math.pi * pellet_radius_m**3), 1.0)
        colors = plt.Normalize(0.0, color_limit)
        for i, (ax, time, ratio, concentration, removal) in enumerate(
                zip(axes.flat, times, radius_ratio, wet_concentration, removal_pct), 1):
            ax.add_patch(Circle((0, 0), 1.0, facecolor=cmap(colors(0)), edgecolor="#222222", lw=0.8))
            if ratio > 1e-9:
                ax.add_patch(Circle(
                    (0, 0), ratio, facecolor=cmap(colors(concentration)),
                    edgecolor="#222222" if ratio >= 0.999 else "white",
                    linestyle="-" if ratio >= 0.999 else "--", lw=0.85,
                ))
            ax.set(xlim=(-1.08, 1.08), ylim=(-1.13, 1.06), aspect="equal")
            ax.axis("off")
            label = chr(96 + i) if len(times) <= 26 else str(i)
            ax.set_title(f"({label})  {time:.1f} s   |   {removal:.0f}% removed", fontweight="bold", fontsize=9.5)
            ax.text(0.5, 0.0, rf"$R_{{w}}/R_p={ratio:.2f}$", transform=ax.transAxes,
                    ha="center", va="top", fontsize=10)
        used_axes = list(axes.flat)[:len(times)]
        for ax in list(axes.flat)[len(times):]:
            ax.set_visible(False)
        scale = plt.cm.ScalarMappable(norm=colors, cmap=cmap)
        colorbar = fig.colorbar(scale, ax=used_axes, shrink=0.9, aspect=21, pad=0.03)
        colorbar.set_label(r"Liquid water (kg·m$^{-3}$ pellet)")
        colorbar.ax.ticklabel_format(style="plain")
        fig.savefig(output / "drying_front_snapshots.png", dpi=300, facecolor="white")
        plt.close(fig)


def temperature_specimen(case: str, figure: int, weighed: DryingConfig, end_override: float | None,
                         options: AxisymmetricDryingOptions | None = None,
                         exterior: ExteriorFlowOptions | RectangularGasOptions | None = None
                         ) -> DryingHistory | AxisymmetricDryingHistory:
    diameter_mm, initial_mass_g = DRYING_TEMPERATURE_SPECIMENS[case]
    diameter_m = diameter_mm / 1000.0
    volume_m3 = math.pi * diameter_m**3 / 6.0
    dry_mass_kg = initial_mass_g * 1e-3 * (1.0 - weighed.initial_water_wet_fraction)
    gas_profile = read_literature_series(figure, "center", "gas")
    duration_s = max(
        read_literature_series(figure, panel, "measurements")[-1, 0]
        for panel in ("surface", "center", "middle")
    )
    dry_density = None if weighed.dry_density_kg_m3 is None else dry_mass_kg / volume_m3
    config = replace(weighed, diameter_m=diameter_m, dry_density_kg_m3=dry_density,
                     duration_s=duration_s if end_override is None else end_override)
    build_exterior = not (isinstance(exterior, RectangularGasOptions) and options is not None
                          and options.exterior_transfer != "resolved")
    if not build_exterior:
        print(f"Drying case {case}: using the reference-film boundary for the temperature specimen.", flush=True)
    return simulate_drying(config, options, gas_profile, exterior, build_exterior=build_exterior,
                           progress_label=f"Drying case {case}, temperature specimen")


def paper_model_coordinates(weighed: DryingHistory | AxisymmetricDryingHistory,
                            measured: DryingHistory | AxisymmetricDryingHistory) -> dict[str, np.ndarray]:
    if isinstance(weighed, AxisymmetricDryingHistory):
        volume_m3 = weighed.volumes_m3.sum()
        mass_g = 1e3 * (weighed.dry_mass_kg + weighed.water_mass_kg[0] - weighed.outflow_water_kg)
        drying_rate = weighed.outlet_vapour_rate_kg_s / volume_m3
    else:
        volume_m3 = (4.0 / 3.0) * math.pi * weighed.faces_m[-1]**3
        mass_g = (weighed.water_mass_kg + weighed.dry_mass_kg) * 1e3
        drying_rate = np.array([frame.drying_rate_kg_s for frame in weighed.frames]) / volume_m3
    if isinstance(measured, AxisymmetricDryingHistory):
        center, middle, surface = axisymmetric_temperature_probes(measured)
    else:
        surface = np.array([frame.surface_temperature_K for frame in measured.frames])
        center = measured.temperature_K[:, 0]
        middle = np.array([
            np.interp(measured.faces_m[-1] / 2.0, measured.centers_m, temp)
            for temp in measured.temperature_K
        ])
    return {
        "mass": np.column_stack((weighed.time_s, mass_g)),
        "surface": np.column_stack((measured.time_s, surface)),
        "center": np.column_stack((measured.time_s, center)),
        "middle": np.column_stack((measured.time_s, middle)),
        "rate_time": np.column_stack((weighed.time_s, drying_rate)),
        "rate_moisture": np.column_stack((weighed.water_mass_kg / volume_m3, drying_rate)),
    }


def experimental_error_metrics(case: str, density_source: str, figure: int,
                               weighed: DryingHistory | AxisymmetricDryingHistory,
                               measured: DryingHistory | AxisymmetricDryingHistory) -> list[tuple]:
    calculated = paper_model_coordinates(weighed, measured)
    rows = []
    for panel in ("mass", "surface", "middle", "center"):
        reference = read_literature_series(figure, panel, "measurements")
        series = calculated[panel]
        mask = (reference[:, 0] >= series[0, 0]) & (reference[:, 0] <= series[-1, 0])
        if not np.any(mask):
            continue
        time, observed = reference[mask].T
        predicted = np.interp(time, series[:, 0], series[:, 1])
        unit = "g" if panel == "mass" else "K"
        error = predicted - observed
        residuals = [(panel, error)]
        if panel == "mass":
            residuals.append(("mass_loss", error[0] - error))
        for quantity, e in residuals:
            rows.append((case, density_source, figure, quantity, unit, e.size,
                         float(np.sqrt(np.mean(e**2))), float(np.mean(np.abs(e))), float(np.mean(e))))
    return rows


def save_experimental_error_summary(output: Path, rows: list[tuple]) -> None:
    with (output / "experimental_error_summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("case", "density_source", "paper_figure", "quantity", "unit",
                         "samples", "rmse", "mae", "bias_predicted_minus_measured"))
        writer.writerows(rows)


def save_paper_comparison(figure: int, tag: str, weighed: DryingHistory | AxisymmetricDryingHistory,
                          measured: DryingHistory | AxisymmetricDryingHistory,
                          output: Path, make_plots: bool, coupled: bool = False) -> None:
    limits = PAPER_AXES[figure]
    panels = list(PAPER_PANELS)[:len(limits)]
    calculated = paper_model_coordinates(weighed, measured)
    plot_series = {}
    for key in panels:
        series = {
            label: read_literature_series(figure, key, label)
            for label in ("measurements", "published_model", "gas")
            if (figure, key, label) in LITERATURE_SERIES
        }
        series["current_model"] = calculated[key]
        plot_series[key] = series

    with (output / f"{tag}_data.csv").open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(("source_figure", "panel", "series", "x_quantity", "x_value", "y_quantity", "y_value",
                         "source_citation", "source_doi"))
        for key, series in plot_series.items():
            x_quantity, y_quantity, _, _ = PAPER_PANELS[key]
            for name, data in series.items():
                quantity = "gas_temperature_K" if name == "gas" else y_quantity
                citation = ("V6.9 coupled gas-pellet" if coupled else "V6.9") if name == "current_model" else DRYING_REFERENCE
                doi = "" if name == "current_model" else DRYING_REFERENCE_DOI
                writer.writerows(
                    (figure, key, name, x_quantity, f"{xx:.9g}", quantity, f"{yy:.9g}", citation, doi)
                    for xx, yy in data
                )

    if not make_plots:
        return
    plot_drying_panels(plot_series, output / f"{tag}.png", figure, coupled)


def plot_drying_panels(plot_series: dict[str, dict[str, np.ndarray]], path: Path,
                       figure: int | None = None, coupled: bool = False) -> None:
    with plt.rc_context(PAPER_FONT_STYLE):
        n_rows = len(plot_series) // 2
        label_rows = int(figure is not None)
        fig = plt.figure(figsize=(10.3, 3.04 * n_rows + 0.68 * label_rows), layout="constrained")
        grid = fig.add_gridspec(n_rows + label_rows, 2, height_ratios=[0.22] * label_rows + [1] * n_rows)
        if figure is not None:
            legend_ax = fig.add_subplot(grid[0, :])
            legend_ax.set_axis_off()
            handles = [Line2D([0], [0], **style) for style in PAPER_SERIES_STYLE.values()]
            if coupled:
                handles[-1].set_label("V6.9\nCoupled gas–pellet")
            legend_ax.legend(handles=handles, loc="center", ncol=4, frameon=False,
                             fontsize=9.6, handlelength=2.2, columnspacing=1.5)
        for i, (key, series) in enumerate(plot_series.items()):
            ax = fig.add_subplot(grid[i // 2 + label_rows, i % 2])
            _, _, xlabel, ylabel = PAPER_PANELS[key]
            if figure is not None:
                xmax, ymin, ymax = PAPER_AXES[figure][i]
                xstep = PAPER_X_TICK_STEP[figure][i]
                ystep = PAPER_Y_TICK_STEP[figure][i]
                if key == "mass":
                    mass_g = series["current_model"][:, 1]
                    ymin = min(ymin, ystep * math.floor(float(mass_g.min()) / ystep))
                    ymax = max(ymax, ystep * math.ceil(float(mass_g.max()) / ystep))
                ax.set(xlim=(0, xmax), ylim=(ymin, ymax))
                ax.set_xticks(np.arange(0, xmax + 0.01, xstep))
                ax.set_yticks(np.arange(ymin, ymax + 0.01 * ystep, ystep))
            for name, data in series.items():
                x = data[:, 0]
                y = data[:, 1]
                if name == "gas" and figure is not None:
                    axis_width = PAPER_AXES[figure][i][0]
                    breaks = np.flatnonzero(np.diff(x) > 0.03 * axis_width) + 1
                    x = np.insert(x, breaks, np.nan)
                    y = np.insert(y, breaks, np.nan)
                ax.plot(x, y, **PAPER_SERIES_STYLE[name], zorder=3 if name == "published_model" else 2)
            if figure is None:
                ax.set_xlim(left=0)
                if key.startswith("rate"):
                    ax.set_ylim(bottom=0)
            ax.set(xlabel=xlabel, ylabel=ylabel)
            ax.tick_params(top=True, right=True)
            ax.set_title(f"({chr(97 + i)})", loc="left", fontsize=11, fontweight="bold", pad=3)
        fig.savefig(path, dpi=300, facecolor="white")
        plt.close(fig)


def drying_cli(args) -> None:
    options = None
    if args.drying_model == "axisymmetric":
        options = AxisymmetricDryingOptions(
            angular_cells=args.angular_cells, transfer_asymmetry=args.transfer_asymmetry,
            liquid_diffusivity_m2_s=args.liquid_diffusivity,
            phase_change_coefficient_s_inv=args.phase_change_coefficient,
            front_water_fraction=args.front_water_fraction,
            exterior_transfer=args.drying_surface_transfer,
        )
        options.validate()
    overrides = {
        "diameter_m": None if args.diameter_mm is None else args.diameter_mm / 1000.0,
        "initial_water_wet_fraction": args.initial_water,
        "dry_density_kg_m3": args.dry_density,
        "initial_temperature_K": None if args.initial_temp_c is None else args.initial_temp_c + 273.15,
        "gas_temperature_K": None if args.gas_temp_c is None else args.gas_temp_c + 273.15,
        "gas_velocity_m_s": args.gas_velocity,
        "gas_humidity_ratio": args.humidity_ratio,
        "pressure_Pa": args.pressure_pa,
        "critical_water_kg_m3": args.critical_water,
        "transition_end_water_kg_m3": args.transition_end_water,
        "reynolds": args.reynolds,
        "mass_transfer_alpha": args.alpha,
        "diffusion_beta": args.beta,
        "darcy_coefficient_s": args.darcy_coefficient,
        "emissivity": args.emissivity,
        "radiation_temperature_K": None if args.radiation_temp_c is None else args.radiation_temp_c + 273.15,
        "cells": args.radial_cells,
        "duration_s": args.end_s,
        "output_step_s": args.output_step_s,
        "max_step_s": args.max_step_s,
    }
    overrides = {name: value for name, value in overrides.items() if value is not None}
    if args.gas_velocity is not None and args.reynolds is None:
        overrides["reynolds"] = None
    density_source = args.density_source
    directory_name = "single_pellet_bed_thermal_results"
    if options is None:
        directory_name += "_radial"
    if density_source == "bed":
        directory_name += "_bed_density"
    if isinstance(args.exterior, RectangularGasOptions):
        directory_name += "_rectangular_ns_centered"
        directory_name += "_resolved" if options and options.exterior_transfer == "resolved" else "_reference_film"
    elif args.exterior is not None:
        directory_name += "_external"
        if options and options.exterior_transfer == "reference-film":
            directory_name += "_reference_film"
    default_root = SCRIPT_DIR / directory_name
    metrics = []
    if args.drying_case == "all":
        output = args.output or default_root
        run_drying_case("custom", output / "custom", overrides, args.front_times_s, not args.no_plots, options,
                        exterior=args.exterior, mesh_only=args.mesh_only)
        mesh_overrides = {key: overrides[key] for key in ("cells",) if key in overrides}
        for case in PAPER_CASE_FIGURES:
            metrics.extend(run_drying_case(case, output / case, mesh_overrides, None, not args.no_plots, options,
                                           density_source, exterior=args.exterior, mesh_only=args.mesh_only))
    else:
        output = args.output or default_root / args.drying_case
        metrics = run_drying_case(args.drying_case, output, overrides, args.front_times_s,
                                  not args.no_plots, options, density_source, exterior=args.exterior,
                                  mesh_only=args.mesh_only)
    if metrics:
        save_experimental_error_summary(output, metrics)


def run_drying_case(case: str, output: Path, overrides: dict, requested_front_times: list[float] | None,
                    make_plots: bool, options: AxisymmetricDryingOptions | None = None,
                    density_source: str = "specimen",
                    exterior: ExteriorFlowOptions | RectangularGasOptions | None = None,
                    mesh_only: bool = False) -> list[tuple]:
    reference = None
    if case == "custom":
        config = DryingConfig()
    else:
        config, reference = drying_reference_case(case, density_source)
    config = replace(config, **overrides)
    if set(overrides) - {"cells", "duration_s", "output_step_s", "max_step_s"}:
        reference = None

    if options is None and exterior is not None:
        raise ValueError("--external-domain requires --drying-model axisymmetric.")
    if isinstance(exterior, RectangularGasOptions):
        exterior = replace(exterior, case=case)
        if mesh_only:
            config.validate()
            save_rectangular_mesh_only(config.diameter_m, config.cells, options.angular_cells, exterior,
                                       output, make_plots)
            return []
    model = DryingPellet(config) if options is None else AxisymmetricDryingPellet(config, options, exterior=exterior)
    mesh = f"{config.cells} radial cells" if options is None else f"{config.cells} x {options.angular_cells} axisymmetric cells"
    resolved_boundary = exterior is not None and model.use_resolved_exterior
    reynolds = model.exterior.reynolds if resolved_boundary else model.reynolds
    print(f"Drying case {case}: d={config.diameter_m * 1000:g} mm, "
          f"gas={config.gas_temperature_K - 273.15:g} °C, Re={reynolds:.1f}, "
          f"humidity ratio={config.gas_humidity_ratio:g} kg/kg, {mesh}.")
    if exterior is not None:
        boundary = "resolved" if resolved_boundary else "reference-film"
        print(f"Drying surface transfer: {boundary}. Gas inlet U={model.exterior.inlet_velocity_m_s:.5g} m/s, "
              f"Re(d_p)={model.exterior.reynolds:.1f}. Reference-film Re={model.reynolds:g}, "
              f"alpha={config.mass_transfer_alpha:g}.")
    print(f"Initial water={100.0 * config.initial_water_wet_fraction:.3f} wt%, "
          f"Wc1={model.critical_water:.3f}, Wc2={model.transition_end:.3f} kg/m³ pellet.")
    print(f"Dry-mass density={model.dry_density_kg_m3:.2f} kg/m³ pellet, "
          f"initial pellet mass={1e3 * model.volume_m3 * (model.dry_density_kg_m3 + config.initial_water_kg_m3):.4f} g.")
    if options is None:
        history = model.simulate()
    else:
        label = f"Drying case {case}, weighing specimen" if reference is not None else f"Drying case {case}"
        history = model.simulate(progress_label=label)
    front_times = select_front_times(history, requested_front_times)

    if history.water_mass_kg[0] > 0.0:
        remain = history.water_mass_kg / history.water_mass_kg[0]
        if np.min(remain) <= 0.01:
            stop = int(np.flatnonzero(remain <= 0.01)[0])
            t99 = np.interp(0.01, remain[stop-1:stop+1][::-1], history.time_s[stop-1:stop+1][::-1])
            print(f"99% of initial free water removed at {t99:.2f} s.")
        else:
            print(f"Removed {100.0 * (1.0 - remain[-1]):.2f}% of initial free water by {history.time_s[-1]:g} s.")
    if isinstance(history, AxisymmetricDryingHistory):
        mass_residual = np.max(np.abs(history.mass_balance_residual_kg))
        print(f"Maximum water balance residual: {mass_residual:.3e} kg.")
        max_residual = np.max(np.abs(history.energy_residual_W))
    else:
        max_residual = max(abs(frame.energy_residual_W) for frame in history.frames)
    print(f"Maximum discrete heat balance residual: {max_residual:.3e} W.")
    save_drying_results(history, output, reference, make_plots)
    save_drying_fronts(history, output, front_times, make_plots)
    if exterior is not None:
        save_coupled_results(history, model.exterior, output, make_plots, requested_front_times, model)

    metrics = []
    if reference is not None:
        figures = PAPER_CASE_FIGURES[case]
        if options is not None:
            measured_end = overrides.get("duration_s")
            if measured_end is None:
                measured_end = max(
                    read_literature_series(figure, panel, "measurements")[-1, 0]
                    for figure in figures for panel in ("surface", "center", "middle")
                )
            print(f"Drying case {case}: solving temperature specimen to {measured_end:g} s.", flush=True)
            thermal_result = temperature_specimen(case, figures[-1], config, measured_end, options, exterior)
            save_drying_results(thermal_result, output / "temperature_test", make_plots=False)
        for figure in figures:
            sharp = figure == 2
            mass_result = history
            if options is None:
                figure_config = replace(config, transition_end_water_kg_m3=config.transition[0]) if sharp else config
                mass_result = simulate_drying(figure_config, None) if sharp else history
                thermal_result = temperature_specimen(case, figure, figure_config, overrides.get("duration_s"))
                if not sharp:
                    save_drying_results(thermal_result, output / "temperature_test", make_plots=False)
            suffix = "_sharp" if sharp else ""
            tag = f"paper_Fig{figure:02d}_{case}{suffix}"
            save_paper_comparison(figure, tag, mass_result, thermal_result, output, make_plots, resolved_boundary)
            print(f"Paper Fig. {figure}: saved digitized values and current model curves.")
            if figure == figures[-1]:
                metrics = experimental_error_metrics(case, density_source, figure, mass_result, thermal_result)
    print(f"Drying results: {output.resolve()}")
    return metrics





OX_MW_MAGNETITE = 3.0 * 0.055845 + 2.0 * MW_O2
OX_MW_HEMATITE = 2.0 * 0.055845 + 1.5 * MW_O2
OX_OXYGEN_PER_KG_MAGNETITE = MW_O2 / (4.0 * OX_MW_MAGNETITE)
OX_HEAT_J_MOL_O2 = 472000.0
OX_SCM_FIT_CASES = ("kumar-873", "kumar-1073")
OX_SCM_FIT_END_S = 1000.0
OX_GRAIN_FIT_CASES = ("kumar-873", "kumar-1073", "kumar-015", "kumar-030")
OX_GRAIN_FIT_END_S = 3600.0
OX_KINETIC_REFERENCE_K = 873.0
OX_FRONT_CONVERSION = 0.50


@dataclass(frozen=True)
class OxidationConfig:

    diameter_m: float = 0.012
    initial_temperature_K: float = 298.15
    gas_temperature_K: float = 1073.0
    pressure_Pa: float = PRESSURE_PA
    oxygen_mole_fraction: float = 0.21
    gas_velocity_m_s: float = 0.10
    emissivity: float = 0.80
    radiation_temperature_K: float | None = None
    porosity: float = 0.32
    pore_radius_m: float = 1.0e-6
    skeleton_density_kg_m3: float = 1.0 / BED_DRY_PELLET_SPECIFIC_VOLUME
    magnetite_mass_fraction: float = BED_PELLET_MASS_FRACTIONS_RAW[2] / BED_PELLET_MASS_FRACTIONS_RAW[1:].sum()
    radial_cells: int = 36
    angular_cells: int = 12
    transfer_asymmetry: float = 0.0
    duration_s: float = 1500.0
    output_step_s: float = 5.0
    max_step_s: float = 20.0
    radial_stretch: float = 0.0
    equal_polar_angle: bool = False

    @property
    def dry_density_kg_m3(self):
        return (1.0 - self.porosity) * self.skeleton_density_kg_m3

    @property
    def maximum_mass_gain_pct(self):
        return 100.0 * self.magnetite_mass_fraction * OX_OXYGEN_PER_KG_MAGNETITE

    def validate(self):
        for name, value in vars(self).items():
            if value is not None and not math.isfinite(value):
                raise ValueError(f"{name} must be finite.")
        if self.radial_cells < 4 or self.angular_cells < 1:
            raise ValueError("Use at least four radial cells and one angular cell.")
        if int(self.radial_cells) != self.radial_cells or int(self.angular_cells) != self.angular_cells:
            raise ValueError("The cell counts must be integers.")
        if min(self.diameter_m, self.pressure_Pa, self.initial_temperature_K, self.gas_temperature_K,
               self.pore_radius_m, self.skeleton_density_kg_m3, self.duration_s, self.output_step_s,
               self.max_step_s) <= 0.0:
            raise ValueError("Diameter, pressure, absolute temperatures, pore radius, density and times must be positive.")
        if self.radiation_temperature_K is not None and self.radiation_temperature_K <= 0.0:
            raise ValueError("Radiation temperature must be positive.")
        if not 0.0 < self.porosity < 1.0 or not 0.0 <= self.transfer_asymmetry < 1.0:
            raise ValueError("Use 0 < porosity < 1 and 0 <= transfer asymmetry < 1.")
        if not 0.0 <= self.magnetite_mass_fraction <= 1.0 or not 0.0 <= self.oxygen_mole_fraction <= 1.0:
            raise ValueError("The magnetite mass fraction and oxygen mole fraction must be in [0, 1].")
        if not 0.0 <= self.emissivity <= 1.0 or self.gas_velocity_m_s < 0.0:
            raise ValueError("Use emissivity in [0, 1] and a nonnegative gas velocity.")


@dataclass(frozen=True)
class OxidationKinetics:
    interface_factor: float = 1.0
    diffusivity_factor: float = 1.0

    def validate(self):
        if not all(math.isfinite(x) and x > 0.0 for x in vars(self).values()):
            raise ValueError("Both oxidation multipliers must be positive and finite.")


@dataclass(frozen=True)
class GrainOxidationKinetics:

    fast_fraction: float = 0.34
    fast_rate_s_inv: float = 0.028
    slow_rate_s_inv: float = 0.00055
    slow_activation_J_mol: float = 115000.0
    slow_remaining_order: float = 4.3
    oxygen_half_saturation_Pa: float = 16500.0
    diffusivity_factor: float = 1.0

    def validate(self):
        if not all(math.isfinite(value) for value in vars(self).values()):
            raise ValueError("Grain kinetics must be finite.")
        if not 0.0 < self.fast_fraction < 1.0 or self.slow_remaining_order <= 1.0:
            raise ValueError("Use a fast fraction in (0, 1) and slow remaining order > 1.")
        if self.slow_activation_J_mol < 0.0:
            raise ValueError("The slow activation energy must be nonnegative.")
        if min(self.fast_rate_s_inv, self.slow_rate_s_inv, self.oxygen_half_saturation_Pa,
               self.diffusivity_factor) <= 0.0:
            raise ValueError("Grain rate constants, oxygen half-saturation pressure and diffusivity must be positive.")


@dataclass(frozen=True)
class OxidationBenchmark:
    config: OxidationConfig
    source: str
    measurement_kind: str
    experiment: np.ndarray
    published_model: np.ndarray
    experiment_author: str
    published_model_author: str


@dataclass(frozen=True)
class OxidationHistory:
    config: OxidationConfig
    time_s: np.ndarray
    temperature_K: np.ndarray
    surface_temperature_K: np.ndarray
    oxygen_mole_fraction: np.ndarray
    surface_oxygen_mole_fraction: np.ndarray
    front_oxygen_mole_fraction: np.ndarray
    core_over_radius: np.ndarray
    oxygen_uptake_mol_s: np.ndarray
    reaction_heat_W: np.ndarray
    surface_heat_W: np.ndarray
    energy_residual_W: np.ndarray
    oxygen_balance_mol: np.ndarray
    instantaneous_oxygen_balance_mol_s: np.ndarray
    dry_mass_kg: float
    local_conversion: np.ndarray | None = None
    local_conversion_rate_s_inv: np.ndarray | None = None
    exterior: ExteriorGasDomain | None = None

    @property
    def angular_weights(self):
        return 0.5 * np.diff(pellet_mu_faces(self.core_over_radius.shape[1], self.config.equal_polar_angle))

    @property
    def conversion(self):
        return 1.0 - self.core_over_radius**3 @ self.angular_weights

    @property
    def mass_gain_pct(self):
        return self.config.maximum_mass_gain_pct * self.conversion

    @property
    def conversion_rate_s_inv(self):
        magnetite_moles = self.dry_mass_kg * self.config.magnetite_mass_fraction / OX_MW_MAGNETITE
        if magnetite_moles == 0.0:
            return np.zeros_like(self.time_s)
        return 4.0 * self.oxygen_uptake_mol_s / magnetite_moles

    @property
    def equivalent_core_radius_m(self):
        return 0.5 * self.config.diameter_m * np.cbrt(1.0 - self.conversion)

    @property
    def average_front_oxygen(self):
        values = self.front_oxygen_mole_fraction
        present = np.isfinite(values)
        weight = present @ self.angular_weights
        oxygen = np.where(present, values, 0.0) @ self.angular_weights
        return np.divide(oxygen, weight, out=np.full(len(values), np.nan), where=weight > 0.0)


def bed_oxygen_molecular_diffusivity(temperature_K, pressure_Pa):
    return 9.45e-5 * np.clip(temperature_K, 250.0, 2200.0)**1.75 / pressure_Pa


def bed_magnetite_interface_coefficient(temperature_K):
    temperature_K = np.clip(temperature_K, 250.0, 2200.0)
    low = 0.264e9 * temperature_K * np.exp(-19940.0 / temperature_K)
    high = 1.26e-4 * temperature_K * np.exp(-1200.0 / temperature_K)
    return np.where(temperature_K >= 513.15, np.where(temperature_K < 661.15, low, high), 0.0)


def oxidation_equilibrium_pressure_Pa(temperature_K):
    t = np.clip(temperature_K, 250.0, 2200.0)
    return PRESSURE_PA * np.exp(32.832 - 59998.0 / t)


class AxisymmetricOxidationTransport(AxisymmetricPelletGrid):

    def __init__(self, config: OxidationConfig, kinetics: OxidationKinetics | GrainOxidationKinetics):
        config.validate()
        kinetics.validate()
        super().__init__(config.diameter_m, config.radial_cells, config.angular_cells,
                         config.radial_stretch, config.equal_polar_angle)
        self.config = config
        self.kinetics = kinetics
        self.dry_mass_kg = self.volume_m3 * config.dry_density_kg_m3
        self.initial_magnetite_mol = self.dry_mass_kg * config.magnetite_mass_fraction / OX_MW_MAGNETITE
        self.magnetite_mol_per_ring = self.initial_magnetite_mol * self.angular_weights
        self.solid_angle = self.surface_area_m2 / self.radius_m**2

        gas_K = config.gas_temperature_K
        density, viscosity, reynolds, h_conv = pellet_gas_convection(
            gas_K, config.pressure_Pa, config.diameter_m, config.gas_velocity_m_s,
        )
        factor = 1.0 + (config.transfer_asymmetry if reynolds > 0.0 else 0.0) * self.mu_centers
        self.h_conv = factor * h_conv
        d_o2 = bed_oxygen_molecular_diffusivity(gas_K, config.pressure_Pa)
        sc = viscosity / (density * d_o2)
        sh = 2.0 + 0.39 * math.sqrt(reynolds) * sc**(1.0 / 3.0)
        self.bulk_molar_density = config.pressure_Pa / (R_GAS * gas_K)
        self.bulk_potential = config.oxygen_mole_fraction * self.bulk_molar_density
        self.film_resistance = 1.0 / (self.surface_area_m2 * factor * sh * d_o2 / config.diameter_m)
        self.radiation_K = config.radiation_temperature_K or gas_K

        inv_center = 1.0 / self.radial_centers_m
        inv_face = 1.0 / self.radial_faces_m[1:]
        self.radial_in_m_inv = (inv_center - inv_face)[:, None] / self.solid_angle
        self.radial_out_m_inv = (inv_face[:-1] - inv_center[1:])[:, None] / self.solid_angle
        self.rows = np.arange(self.cell_count)
        self.cells = self.rows.reshape(self.shape)
        self.sector = np.arange(self.shape[1])
        self.edge_left = np.r_[self.cells[:-1].ravel(), self.cells[:, :-1].ravel()]
        self.edge_right = np.r_[self.cells[1:].ravel(), self.cells[:, 1:].ravel()]
        self.matrix_rows = np.r_[self.rows, self.edge_left, self.edge_right]
        self.matrix_cols = np.r_[self.rows, self.edge_right, self.edge_left]

    def effective_diffusivity(self, temperature_K):
        cfg = self.config
        t = np.clip(temperature_K, 250.0, 2200.0)
        d_m = bed_oxygen_molecular_diffusivity(t, cfg.pressure_Pa)
        d_k = (np.sqrt(8.0 * R_GAS * t / (math.pi * MW_O2)) * math.pi * cfg.pore_radius_m
               / ((math.pi + 8.0) * (1.0 - cfg.porosity)))
        return self.kinetics.diffusivity_factor * cfg.porosity**2 / (1.0 / d_m + 1.0 / d_k)

    def _oxygen_conductances(self, temperature):
        diffusivity = self.effective_diffusivity(temperature) * self.config.gas_temperature_K / temperature
        radial = self.radial_in_m_inv / diffusivity
        radial[:-1] += self.radial_out_m_inv / diffusivity[1:]
        radial[-1] += self.film_resistance
        a, b = diffusivity[:, :-1], diffusivity[:, 1:]
        w = self.angular_inward_weight
        angular = self.angular_metric_m * (a * b / (w * b + (1.0 - w) * a))
        return radial, angular, diffusivity

    def _solve_oxygen_matrix(self, radial, angular, reaction_diag, rhs, boundary_matrix=None):
        diagonal = reaction_diag.copy()
        diagonal[:-1] += radial[:-1]
        diagonal[1:] += radial[:-1]
        diagonal[-1] += radial[-1]
        diagonal[:, :-1] += angular
        diagonal[:, 1:] += angular
        if self.shape[1] == 1 and boundary_matrix is None:
            matrix = np.zeros((3, self.shape[0]))
            matrix[0, 1:] = -radial[:-1, 0]
            matrix[1] = diagonal[:, 0]
            matrix[2, :-1] = -radial[:-1, 0]
            return solve_banded((1, 1), matrix, rhs[:, 0], check_finite=False)[:, None]

        edge_conductance = np.r_[radial[:-1].ravel(), angular.ravel()]
        matrix = csc_matrix((np.r_[diagonal.ravel(), -edge_conductance, -edge_conductance],
                             (self.matrix_rows, self.matrix_cols)), shape=(self.cell_count, self.cell_count))
        if boundary_matrix is not None:
            matrix += boundary_matrix
        return spsolve(matrix, rhs.ravel()).reshape(self.shape)


class AxisymmetricOxidationPellet(AxisymmetricOxidationTransport):

    def _front_stencil(self, radius):
        centers = self.radial_centers_m
        upper = np.clip(np.searchsorted(centers, radius), 1, len(centers) - 1)
        lower = upper - 1
        weight = np.clip((radius - centers[lower]) / (centers[upper] - centers[lower]), 0.0, 1.0)
        return lower, upper, weight

    def _oxygen_link_geometry(self, radius, diffusivity, radial):
        centers = self.radial_centers_m
        face = self.radial_faces_m[1:]
        ring = self.sector
        lower = np.searchsorted(centers, radius, side="right") - 1
        inside_first = lower < 0
        left = np.maximum(lower, 0)
        right = np.minimum(left + 1, len(centers) - 1)
        active_left = radius >= centers[0]
        clipped_radius = np.maximum(radius, 1e-15 * self.radius_m)
        inv_radius = 1.0 / clipped_radius
        inv_split = 1.0 / np.minimum(np.maximum(radius, centers[left]), face[left])
        inner_res = (1.0 / centers[left] - inv_split) / diffusivity[left, ring]
        next_res = np.maximum(1.0 / face[left] - inv_radius, 0.0) / diffusivity[right, ring]
        to_left = np.clip((inner_res + next_res) / self.solid_angle, 0.0, radial[left, ring])
        to_right = radial[left, ring] - to_left
        center_res = np.where(inside_first, (inv_radius - 1.0 / centers[0])
                              / (self.solid_angle * diffusivity[0]), 0.0)
        return left, right, active_left, to_left, to_right, center_res

    def _interface_transport(self, front_K):
        gas_K = self.config.gas_temperature_K
        k = self.kinetics.interface_factor * bed_magnetite_interface_coefficient(front_K)
        eq_O2_Pa = oxidation_equilibrium_pressure_Pa(front_K)
        return k * (gas_K / front_K), eq_O2_Pa / (R_GAS * gas_K)

    def oxygen_fields(self, temperature, radius, front_K):
        ring = self.sector
        if self.bulk_potential <= 0.0 or self.initial_magnetite_mol == 0.0 or not np.any(radius > 0.0):
            bulk_ring = np.full_like(radius, self.bulk_potential)
            zero_ring = np.zeros_like(radius)
            return np.full(self.shape, self.bulk_potential), bulk_ring, bulk_ring, zero_ring, zero_ring

        radial_res, angular, diffusivity = self._oxygen_conductances(temperature)
        left, right, edge_front, res_left, res_right, center_res = self._oxygen_link_geometry(
            radius, diffusivity, radial_res,
        )
        outside_front = edge_front & (left == self.shape[0] - 1)
        just_inside = edge_front & ~outside_front
        central_front = ~edge_front

        interface_k, eq_potential = self._interface_transport(front_K)
        interface_g = interface_k * (self.solid_angle * radius**2)
        interface_g = np.where(eq_potential < self.bulk_potential, interface_g, 0.0)

        for _ in range(self.shape[1] + 1):
            radial_g = 1.0 / radial_res
            denominator = res_left + res_right + interface_g * res_left * res_right
            radial_g[left[edge_front], ring[edge_front]] = 1.0 / denominator[edge_front]
            sink_left = interface_g * res_right / denominator
            sink_right = interface_g * res_left / denominator
            sink_center = interface_g / (1.0 + interface_g * center_res)

            row_diag = np.zeros(self.shape)
            row_rhs = np.zeros(self.shape)
            row_rhs[-1] = radial_g[-1] * self.bulk_potential
            row_diag[left[edge_front], ring[edge_front]] += sink_left[edge_front]
            row_rhs[left[edge_front], ring[edge_front]] += sink_left[edge_front] * eq_potential[edge_front]
            row_diag[right[just_inside], ring[just_inside]] += sink_right[just_inside]
            row_rhs[right[just_inside], ring[just_inside]] += sink_right[just_inside] * eq_potential[just_inside]
            row_diag[0, central_front] += sink_center[central_front]
            row_rhs[0, central_front] += sink_center[central_front] * eq_potential[central_front]
            oxygen = self._solve_oxygen_matrix(radial_g, angular, row_diag, row_rhs)

            c_left = oxygen[left, ring]
            c_right = np.where(outside_front, self.bulk_potential, oxygen[right, ring])
            c_front = (res_right * c_left + res_left * c_right
                       + interface_g * res_left * res_right * eq_potential) / denominator
            c_center = (oxygen[0] + interface_g * center_res * eq_potential) / (1.0 + interface_g * center_res)
            c_front = np.where(edge_front, c_front, c_center)
            reverse = (interface_g > 0.0) & (c_front < eq_potential)
            if not np.any(reverse):
                break
            interface_g[reverse] = 0.0
        else:
            raise RuntimeError("The oxygen-interface active set did not converge.")

        uptake = interface_g * np.maximum(c_front - eq_potential, 0.0)
        incoming = radial_g[-1] * (self.bulk_potential - oxygen[-1])
        incoming += np.where(outside_front, sink_right * (self.bulk_potential - eq_potential), 0.0)
        surface = self.bulk_potential - incoming * self.film_resistance
        return oxygen, surface, c_front, uptake, incoming

    def _evaluate(self, _, state, active_cores=None):
        cfg = self.config
        n = self.cell_count
        temperature = state[:n].reshape(self.shape)
        a = np.clip(state[n:-1], 0.0, 1.0)
        if active_cores is not None:
            a[~active_cores] = 0.0
        radius = self.radius_m * a
        capacity, conductivity = drying_solid_properties(temperature, 0.0, cfg.dry_density_kg_m3)
        surface_K, surface_heat = self._surface_energy_balance(
            temperature, conductivity, cfg.gas_temperature_K, self.h_conv, self.radiation_K, cfg.emissivity,
        )
        lo, hi, w_upper = self._front_stencil(radius)
        ring = self.sector
        front_K = temperature[lo, ring] * (1.0 - w_upper) + temperature[hi, ring] * w_upper
        edge_weight = np.clip((radius - self.radial_centers_m[-1]) / self.surface_distance_m, 0.0, 1.0)
        front_K = front_K * (1.0 - edge_weight) + surface_K * edge_weight

        oxygen, surface_oxygen, front_oxygen, uptake, incoming = self.oxygen_fields(temperature, radius, front_K)
        reaction_heat = OX_HEAT_J_MOL_O2 * uptake
        radial_heat, angular_heat = self._conductive_rates(temperature, conductivity)
        heat_net = self._net_flux(radial_heat, angular_heat, -surface_heat)
        heat_net[lo, ring] += reaction_heat * (1.0 - w_upper)
        heat_net[hi, ring] += reaction_heat * w_upper

        area_inventory = 3.0 * self.magnetite_mol_per_ring * a**2
        radius_rate = np.divide(-4.0 * uptake, area_inventory, out=np.zeros_like(a), where=area_inventory > 0.0)
        if active_cores is not None and self.initial_magnetite_mol > 0.0:
            at_center = active_cores & (a == 0.0)
            if np.any(at_center):
                k, eq = self._interface_transport(front_K[at_center])
                flux = k * np.maximum(front_oxygen[at_center] - eq, 0.0)
                radius_rate[at_center] = (
                    -4.0 * self.surface_area_m2[at_center] * flux / (3.0 * self.magnetite_mol_per_ring[at_center])
                )
        integral_rate = 4.0 * incoming.sum() / self.initial_magnetite_mol if self.initial_magnetite_mol else 0.0
        cp_volume = capacity * self.volumes_m3
        temperature_rate = heat_net / cp_volume
        rhs = np.r_[temperature_rate.ravel(), radius_rate, integral_rate]
        energy_error = np.sum(cp_volume * temperature_rate) - surface_heat.sum() - reaction_heat.sum()
        diagnostics = (uptake.sum(), reaction_heat.sum(), surface_heat.sum(), energy_error,
                       incoming.sum() - uptake.sum())
        return rhs, surface_K, oxygen, surface_oxygen, front_oxygen, diagnostics

    def integrate(self, time_s, fitting=False):
        cfg = self.config
        n, ntheta = self.cell_count, self.shape[1]
        state = np.r_[np.full(n, cfg.initial_temperature_K), np.ones(ntheta), 0.0]
        atol = np.r_[np.full(n, 1e-4), np.full(ntheta, 1e-8), 1e-9]
        rtol = 3e-6 if fitting else 1e-6
        active_cores = np.ones(ntheta, dtype=bool)

        def rhs(t, y):
            return self._evaluate(t, y, active_cores)[0]

        def core_exhaustion(t, y):
            return np.min(y[n:-1][active_cores])

        core_exhaustion.terminal = True
        core_exhaustion.direction = -1
        states = np.empty((len(time_s), state.size))
        start_s, end_s = 0.0, float(time_s[-1])
        cursor = 0
        while cursor < len(time_s):
            result = solve_ivp(
                rhs, (start_s, end_s), state, method="BDF", t_eval=time_s[cursor:],
                rtol=rtol, atol=atol, max_step=cfg.max_step_s,
                events=core_exhaustion if np.any(active_cores) else None,
            )
            if not result.success or not np.isfinite(result.y).all():
                raise RuntimeError(f"Oxidation time integration failed: {result.message}")
            count = len(result.t)
            if count:
                states[cursor:cursor + count] = result.y.T
                cursor += count
            if result.status != 1:
                break

            start_s = float(result.t_events[0][0])
            state = result.y_events[0][0].copy()
            radii = state[n:-1]
            threshold = max(0.0, float(np.min(radii[active_cores])))
            finished = active_cores & (radii <= threshold)
            radii[finished] = 0.0
            active_cores[finished] = False
            if count and time_s[cursor - 1] == start_s:
                states[cursor - 1] = state

        if cursor != len(time_s):
            raise RuntimeError("Oxidation time integration did not reach all requested output times.")
        raw_radius = states[:, n:-1]
        if np.min(raw_radius) < -2e-5 or np.max(raw_radius) > 1.0 + 2e-6:
            raise RuntimeError(
                f"Oxidation core radius out of bounds: r_c/R in "
                f"[{np.min(raw_radius):.6g}, {np.max(raw_radius):.6g}]."
            )
        a = np.clip(raw_radius, 0.0, 1.0)
        if np.any(np.diff(a, axis=0) > 5e-6):
            raise RuntimeError("Oxidation produced significant growth of the unreacted core.")
        a = np.minimum.accumulate(a, axis=0)
        conversion = 1.0 - a**3 @ self.angular_weights
        if fitting:
            return conversion

        states[:, n:-1] = a
        temperature = states[:, :n].reshape(len(time_s), *self.shape)
        surface_K = np.empty_like(a)
        oxygen = np.empty_like(temperature)
        surface_oxygen = np.empty_like(a)
        front_oxygen = np.empty_like(a)
        diagnostics = np.empty((len(time_s), 5))
        for i, (time, state) in enumerate(zip(time_s, states)):
            _, surface_K[i], oxygen[i], surface_oxygen[i], front_oxygen[i], diagnostics[i] = self._evaluate(time, state)
        uptake, heat, boundary_heat, energy_error, instantaneous_o2_error = diagnostics.T
        integrated_o2_error = (states[:, -1] - conversion) * self.initial_magnetite_mol / 4.0

        return OxidationHistory(
            cfg, time_s, temperature, surface_K, oxygen / self.bulk_molar_density,
            surface_oxygen / self.bulk_molar_density, front_oxygen / self.bulk_molar_density,
            a, uptake, heat, boundary_heat, energy_error, integrated_o2_error, instantaneous_o2_error, self.dry_mass_kg,
        )


def local_oxidation_front_radii(radial_centers_m, conversion):
    n_radial = len(radial_centers_m)
    below = conversion < OX_FRONT_CONVERSION
    inner = np.max(np.where(below, np.arange(n_radial)[None, :, None], -1), axis=1)
    index = np.clip(inner, 0, n_radial - 2)
    x_inside = np.take_along_axis(conversion, index[:, None, :], axis=1)[:, 0, :]
    x_outside = np.take_along_axis(conversion, (index + 1)[:, None, :], axis=1)[:, 0, :]
    inside_shell = (inner >= 0) & (inner < n_radial - 1)
    fraction = np.divide(OX_FRONT_CONVERSION - x_inside, x_outside - x_inside,
                         out=np.zeros_like(x_inside), where=inside_shell)
    radii = radial_centers_m[index] + fraction * (radial_centers_m[index + 1] - radial_centers_m[index])
    return np.where(inner < 0, 0.0, np.where(inside_shell, radii, np.nan))


class AxisymmetricGrainOxidationPellet(AxisymmetricOxidationTransport):

    def __init__(self, config, kinetics, exterior: ExteriorFlowOptions | RectangularGasOptions | None = None):
        super().__init__(config, kinetics)
        self.exterior = ExteriorGasDomain(config, self, exterior, drying=False) if exterior is not None else None
        if self.exterior is not None:
            self.film_resistance = np.zeros(self.shape[1])
        self.cell_magnetite_mol = self.volumes_m3 / self.volume_m3 * self.initial_magnetite_mol
        self.fast_fraction = kinetics.fast_fraction
        self.slow_order_increment = kinetics.slow_remaining_order - 1.0
        self.half_saturation = kinetics.oxygen_half_saturation_Pa / (R_GAS * config.gas_temperature_K)

    def _log_remaining(self, exposure):
        fast, slow = np.maximum(exposure, 0.0)
        return -fast, -np.log1p(self.slow_order_increment * slow) / self.slow_order_increment

    def _local_conversion(self, exposure):
        log_fast, log_slow = self._log_remaining(exposure)
        return (-self.fast_fraction * np.expm1(log_fast)
                - (1.0 - self.fast_fraction) * np.expm1(log_slow))

    def _oxygen_availability(self, oxygen, equilibrium):
        excess = np.maximum(oxygen - equilibrium, 0.0)
        return excess / (self.half_saturation + excess)

    def oxygen_fields(self, temperature, maximum_uptake):
        bulk = self.bulk_potential
        if bulk == 0.0 or not np.any(maximum_uptake > 0.0):
            return (np.full(self.shape, bulk), np.full(self.shape[1], bulk),
                    np.zeros(self.shape), np.zeros(self.shape[1]))

        radial_resistance, angular, _ = self._oxygen_conductances(temperature)
        radial = 1.0 / radial_resistance
        rhs = np.zeros(self.shape)
        boundary_matrix = None
        if self.exterior is None:
            rhs[-1] = radial[-1] * bulk

            def incoming_flux(concentration):
                return radial[-1] * (bulk - concentration[-1])
        else:
            inner = radial[-1].copy()
            external = self.exterior.species.pellet_conductance
            surface_mix = np.linalg.solve(external + np.diag(inner), np.diag(inner))
            exchange = inner[:, None] * (np.eye(inner.size) - surface_mix)
            rhs[-1] = exchange.sum(axis=1) * bulk
            edge = self.cells[-1]
            boundary_matrix = csc_matrix((exchange.ravel(), (np.repeat(edge, edge.size), np.tile(edge, edge.size))),
                                         shape=(self.cell_count, self.cell_count))
            radial[-1] = 0.0

            def incoming_flux(concentration):
                return exchange @ (bulk - concentration[-1])
        equilibrium = oxidation_equilibrium_pressure_Pa(temperature) / (R_GAS * self.config.gas_temperature_K)

        oxygen = self._solve_oxygen_matrix(radial, angular, maximum_uptake / self.half_saturation, rhs,
                                           boundary_matrix)
        tolerance = max(1e-22, 5e-11 * float(np.max(rhs[-1])))

        def flux_balance(concentration):
            incoming = incoming_flux(concentration)
            radial_flux = radial[:-1] * (concentration[:-1] - concentration[1:])
            angular_flux = angular * (concentration[:, :-1] - concentration[:, 1:])
            availability = self._oxygen_availability(concentration, equilibrium)
            uptake = maximum_uptake * availability
            residual = self._net_flux(radial_flux, angular_flux, -incoming) - uptake
            return float(np.max(np.abs(residual))), availability, uptake, incoming

        error, availability, uptake, incoming = flux_balance(oxygen)
        for _ in range(30):
            if error <= tolerance:
                surface = (bulk - incoming * self.film_resistance if self.exterior is None
                           else bulk + surface_mix @ (oxygen[-1] - bulk))
                return oxygen, surface, availability, incoming
            denominator = self.half_saturation + np.maximum(oxygen - equilibrium, 0.0)
            derivative = np.where(oxygen >= equilibrium,
                                  maximum_uptake * self.half_saturation / denominator**2, 0.0)
            target = self._solve_oxygen_matrix(radial, angular, derivative, rhs + derivative * oxygen - uptake,
                                               boundary_matrix)
            displacement = target - oxygen
            for backtrack in range(18):
                trial = np.clip(oxygen + 2.0**(-backtrack) * displacement, 0.0, bulk)
                trial_error, trial_availability, trial_uptake, trial_incoming = flux_balance(trial)
                if trial_error < error:
                    oxygen, error, availability, uptake, incoming = (
                        trial, trial_error, trial_availability, trial_uptake, trial_incoming,
                    )
                    break
            else:
                break
        raise RuntimeError(f"Distributed oxygen balance did not converge (residual {error:.3e} mol/s per cell).")

    def _evaluate(self, _, state, diagnostics=False):
        cfg = self.config
        n = self.cell_count
        temperature = state[:n].reshape(self.shape)
        exposure = state[n:-1].reshape(2, *self.shape)
        log_fast, log_slow = self._log_remaining(exposure)
        inverse_temperature_change = 1.0 / OX_KINETIC_REFERENCE_K - 1.0 / np.clip(temperature, 250.0, 2200.0)
        onset = np.clip((temperature - 513.15) / (661.15 - 513.15), 0.0, 1.0)
        onset = onset**2 * (3.0 - 2.0 * onset)
        fast_rate = self.kinetics.fast_rate_s_inv * onset
        slow_rate = self.kinetics.slow_rate_s_inv * onset * np.exp(
            (self.kinetics.slow_activation_J_mol / R_GAS) * inverse_temperature_change,
        )
        maximum_conversion_rate = (self.fast_fraction * fast_rate * np.exp(log_fast)
                                   + (1.0 - self.fast_fraction) * slow_rate
                                   * np.exp((1.0 + self.slow_order_increment) * log_slow))
        oxygen, surface_oxygen, availability, incoming = self.oxygen_fields(
            temperature, 0.25 * self.cell_magnetite_mol * maximum_conversion_rate,
        )
        local_rate = maximum_conversion_rate * availability
        uptake = 0.25 * self.cell_magnetite_mol * local_rate
        reaction_heat = OX_HEAT_J_MOL_O2 * uptake

        capacity, conductivity = drying_solid_properties(temperature, 0.0, cfg.dry_density_kg_m3)
        surface_K, surface_heat = self._gas_surface_energy(temperature, conductivity)
        radial_heat, angular_heat = self._conductive_rates(temperature, conductivity)
        cp_volume = capacity * self.volumes_m3
        temperature_rate = (self._net_flux(radial_heat, angular_heat, -surface_heat) + reaction_heat) / cp_volume
        integral_rate = 4.0 * incoming.sum() / self.initial_magnetite_mol if self.initial_magnetite_mol else 0.0
        rhs = np.r_[temperature_rate.ravel(), (fast_rate * availability).ravel(),
                    (slow_rate * availability).ravel(), integral_rate]
        if not diagnostics:
            return rhs
        heat_balance = float(np.sum(cp_volume * temperature_rate) - surface_heat.sum() - reaction_heat.sum())
        totals = (uptake.sum(), reaction_heat.sum(), surface_heat.sum(), heat_balance,
                  incoming.sum() - uptake.sum())
        return surface_K, oxygen, surface_oxygen, local_rate, totals

    def _gas_surface_energy(self, temperature, conductivity):
        cfg = self.config
        if self.exterior is not None:
            return self.exterior.surface_energy(temperature[-1], conductivity[-1], cfg.gas_temperature_K,
                                                self.radiation_K, cfg.emissivity)
        return self._surface_energy_balance(
            temperature, conductivity, cfg.gas_temperature_K, self.h_conv, self.radiation_K, cfg.emissivity,
        )

    def _thermal_jacobian(self, _, state):
        cfg = self.config
        temperature = state[:self.cell_count].reshape(self.shape)
        capacity, conductivity = drying_solid_properties(temperature, 0.0, cfg.dry_density_kg_m3)
        surface_K, _ = self._gas_surface_energy(temperature, conductivity)
        k_in = conductivity[-1] / self.surface_distance_m
        h_radiation = 4.0 * cfg.emissivity * SIGMA_SB * surface_K**3
        radial, angular = self._face_conductances(conductivity)
        diagonal = np.zeros(self.shape)
        diagonal[:-1] -= radial
        diagonal[1:] -= radial
        diagonal[:, :-1] -= angular
        diagonal[:, 1:] -= angular
        if self.exterior is None:
            h_out = self.h_conv + h_radiation
            diagonal[-1] -= self.surface_area_m2 * k_in * h_out / (k_in + h_out)
        conductance = np.r_[radial.ravel(), angular.ravel()]
        values = np.r_[diagonal.ravel(), conductance, conductance]
        cp_volume = (capacity * self.volumes_m3).ravel()
        jacobian = csc_matrix((values / cp_volume[self.matrix_rows], (self.matrix_rows, self.matrix_cols)),
                              shape=(state.size, state.size))
        if self.exterior is not None:
            solid = np.diag(self.surface_area_m2 * k_in)
            outside = self.exterior.heat.pellet_conductance + np.diag(self.surface_area_m2 * h_radiation)
            boundary = solid - solid @ np.linalg.solve(solid + outside, solid)
            edge = self.cells[-1]
            jacobian += csc_matrix(((-boundary / cp_volume[edge, None]).ravel(),
                                    (np.repeat(edge, edge.size), np.tile(edge, edge.size))), shape=jacobian.shape)
        return jacobian

    def integrate(self, time_s, fitting=False):
        n = self.cell_count
        cfg = self.config
        state = np.r_[np.full(n, cfg.initial_temperature_K), np.zeros(2 * n + 1)]
        result = solve_ivp(
            self._evaluate, (0.0, float(time_s[-1])), state, method=CaseBDF, t_eval=time_s,
            rtol=1e-5 if fitting else 2e-6,
            atol=np.r_[np.full(n, 1e-4), np.full(2 * n, 1e-8), 1e-9], max_step=cfg.max_step_s,
            jac=self._thermal_jacobian if self.shape[1] > 1 or self.exterior is not None else None,
        )
        if not result.success or not np.isfinite(result.y).all() or result.t.size != len(time_s):
            raise RuntimeError(f"Grain oxidation time integration failed: {result.message}")
        exposure = result.y[n:-1].reshape(2, *self.shape, len(time_s))
        cell_conversion = np.moveaxis(self._local_conversion(exposure), -1, 0)
        if np.any(np.diff(cell_conversion, axis=0) < -2e-6):
            raise RuntimeError("Grain oxidation produced a significant decrease in local conversion.")
        cell_conversion = np.maximum.accumulate(cell_conversion, axis=0)
        ring_volume = self.volumes_m3.sum(axis=0)
        ring_conversion = np.clip(np.sum(cell_conversion * self.volumes_m3, axis=1) / ring_volume, 0.0, 1.0)
        conversion = ring_conversion @ self.angular_weights
        if fitting:
            return conversion

        equivalent_core = np.cbrt(1.0 - ring_conversion)
        temperature = result.y[:n].T.reshape(len(time_s), *self.shape)
        surface_K = np.empty_like(equivalent_core)
        oxygen = np.empty_like(temperature)
        surface_oxygen = np.empty_like(equivalent_core)
        local_rate = np.empty_like(temperature)
        totals = np.empty((len(time_s), 5))
        for i, (time, state) in enumerate(zip(time_s, result.y.T)):
            surface_K[i], oxygen[i], surface_oxygen[i], local_rate[i], totals[i] = self._evaluate(
                time, state, diagnostics=True,
            )
        front = local_oxidation_front_radii(self.radial_centers_m, cell_conversion)
        front_oxygen = np.full_like(front, np.nan)
        for i, j in zip(*np.nonzero(front > 0.0)):
            front_oxygen[i, j] = np.interp(front[i, j], self.radial_centers_m, oxygen[i, :, j])
        uptake, heat, boundary_heat, energy_error, instantaneous_o2_error = totals.T
        integrated_o2_error = (result.y[-1] - conversion) * self.initial_magnetite_mol / 4.0
        return OxidationHistory(
            cfg, time_s, temperature, surface_K, oxygen / self.bulk_molar_density,
            surface_oxygen / self.bulk_molar_density, front_oxygen / self.bulk_molar_density,
            equivalent_core, uptake, heat, boundary_heat, energy_error, integrated_o2_error,
            instantaneous_o2_error, self.dry_mass_kg, cell_conversion, local_rate, self.exterior,
        )


def simulate_oxidation(config, kinetics, time_s=None, fitting=False, exterior=None):
    config.validate()
    if time_s is None:
        time_s = np.r_[np.arange(0.0, config.duration_s, config.output_step_s), config.duration_s]
    time_s = np.asarray(time_s, dtype=float)
    if (time_s.ndim != 1 or time_s.size < 2 or time_s[0] < 0.0 or not np.isfinite(time_s).all()
            or np.any(np.diff(time_s) <= 0.0)):
        raise ValueError("Specify at least two distinct, increasing nonnegative times.")
    if exterior is not None:
        if not isinstance(kinetics, GrainOxidationKinetics):
            raise ValueError("The exterior gas domain uses the V6.9 grain oxidation model.")
        if isinstance(exterior, RectangularGasOptions):
            config = replace(config, radial_stretch=RECTANGULAR_PELLET_RADIAL_STRETCH, equal_polar_angle=True)
        return AxisymmetricGrainOxidationPellet(config, kinetics, exterior).integrate(time_s, fitting)
    spherical = config.transfer_asymmetry == 0.0 or config.gas_velocity_m_s == 0.0
    solve_config = replace(config, angular_cells=1) if spherical else config
    model = AxisymmetricGrainOxidationPellet if isinstance(kinetics, GrainOxidationKinetics) else AxisymmetricOxidationPellet
    result = model(solve_config, kinetics).integrate(time_s, fitting)
    if spherical and not fitting and config.angular_cells > 1:
        def repeat(value):
            return None if value is None else np.repeat(value, config.angular_cells, axis=-1)

        return replace(result, config=config, temperature_K=repeat(result.temperature_K),
                       surface_temperature_K=repeat(result.surface_temperature_K),
                       oxygen_mole_fraction=repeat(result.oxygen_mole_fraction),
                       surface_oxygen_mole_fraction=repeat(result.surface_oxygen_mole_fraction),
                       front_oxygen_mole_fraction=repeat(result.front_oxygen_mole_fraction),
                       core_over_radius=repeat(result.core_over_radius),
                       local_conversion=repeat(result.local_conversion),
                       local_conversion_rate_s_inv=repeat(result.local_conversion_rate_s_inv))
    return result


def oxidation_benchmarks():
    tests = {}
    for name, series in OX_DIGITIZED_DATA.items():
        experimental, published = [np.loadtxt(s.split(), delimiter=",") for s in series]
        if name.startswith("kumar"):
            temperatures = {"kumar-873": 873.0, "kumar-973": 973.0, "kumar-1073": 1073.0}
            gas_K = temperatures.get(name, 873.0)
            oxygen = {"kumar-015": 0.15, "kumar-030": 0.30, "kumar-100": 1.0}.get(name, 0.21)
            velocity = (300.0e-6 / 60.0) / (math.pi * 0.015**2 / 4.0) * gas_K / 298.15
            config = OxidationConfig(
                diameter_m=0.0095, gas_temperature_K=gas_K, gas_velocity_m_s=velocity,
                oxygen_mole_fraction=oxygen, porosity=0.32, skeleton_density_kg_m3=5170.0,
                magnetite_mass_fraction=0.0324 / OX_OXYGEN_PER_KG_MAGNETITE, duration_s=3600.0,
            )
            experiment_author = published_model_author = "Sandeep Kumar et al. (2019)"
            origin = (
                f"Experimental data and published prediction digitized from {published_model_author}, "
                "Fig. 2(a), DOI 10.1007/s11663-018-1423-4."
            )
            if name in ("kumar-015", "kumar-030", "kumar-100"):
                origin += " The figure legend hides the experimental trace after about 1920 s."
            variable = "conversion"
        else:
            gas_K = float(name.rsplit("-", 1)[1])
            config = OxidationConfig(
                diameter_m=0.010, gas_temperature_K=gas_K, gas_velocity_m_s=0.10,
                oxygen_mole_fraction=0.16, porosity=0.32, skeleton_density_kg_m3=5170.0,
                magnetite_mass_fraction=0.97, duration_s=1500.0,
            )
            experiment_author = "Forsmo et al. (2008)"
            published_model_author = "Amani et al. (2022)"
            origin = (
                f"Experimental data from {experiment_author}, DOI 10.1016/j.powtec.2007.07.032. "
                f"The data and the model prediction were digitized from {published_model_author}, "
                "Fig. 3, DOI 10.1007/s10973-020-10532-1."
            )
            variable = "mass_gain_pct"
        tests[name] = OxidationBenchmark(config, origin, variable, experimental, published,
                                        experiment_author, published_model_author)

    for name, (gas_K, oxygen, figure, panel, experiment_text, prediction_text) in PU_DIGITIZED_DATA.items():
        experiment, published = [np.loadtxt(x.split(), delimiter=",") for x in (experiment_text, prediction_text)]
        dry_density = 4000.0
        porosity = 0.30
        config = OxidationConfig(
            diameter_m=0.012, initial_temperature_K=gas_K, gas_temperature_K=gas_K,
            oxygen_mole_fraction=oxygen, gas_velocity_m_s=1.83e-7, porosity=porosity,
            skeleton_density_kg_m3=dry_density / (1.0 - porosity),
            magnetite_mass_fraction=13360.0 * OX_MW_MAGNETITE / dry_density,
            duration_s=840.0 if figure == 6 else 600.0,
        )
        experiment_author = "Liang et al. (2013)"
        published_model_author = "Pu et al. (2021)"
        origin = (
            f"Experimental data from {experiment_author}, DOI 10.1016/S1006-706X(13)60150-8. "
            f"The data and the model prediction were digitized from {published_model_author}, "
            f"Fig. {figure}({panel}), DOI 10.1007/s42243-020-00485-y."
        )
        tests[name] = OxidationBenchmark(config, origin, "conversion", experiment, published,
                                        experiment_author, published_model_author)
    return tests


def oxidation_fit_records(tests, selected, fit_end_s, grain=False):
    if not math.isfinite(fit_end_s) or fit_end_s <= 0.0:
        raise ValueError("The calibration end time must be positive and finite.")
    records = []
    windows = {}
    for name in dict.fromkeys(selected):
        test = tests[name]
        duration = min(fit_end_s, test.config.duration_s, float(test.experiment[-1, 0]))
        if duration < 100.0:
            raise ValueError("Use at least 100 s of experiments for calibration.")
        config = replace(test.config, transfer_asymmetry=0.0)
        sample_times = np.linspace(0.0, duration, 41)
        if grain:
            split = min(400.0, 0.6 * duration)
            sample_times = np.r_[np.linspace(0.0, split, 17), np.linspace(split, duration, 25)[1:]]
            config = replace(config, radial_cells=min(24, config.radial_cells), max_step_s=75.0)
        observed = np.interp(sample_times, *test.experiment.T)
        if test.measurement_kind == "mass_gain_pct":
            observed /= test.config.maximum_mass_gain_pct
        records.append((config, sample_times, observed))
        windows[name] = [0.0, duration]
    if not records:
        raise ValueError("Select at least one experimental case to calibrate.")

    return records, windows


def oxidation_calibration_summary(result, method, windows, factors):
    singular = np.linalg.svd(result.jac, compute_uv=False)
    condition = float(singular[0] / singular[-1]) if singular[-1] > 1e-15 else None
    return {
        "method": method,
        "fit_windows_s": windows,
        "sample_count": int(result.fun.size),
        "factors": asdict(factors),
        "calibration_conversion_rmse": float(np.sqrt(np.mean(result.fun**2))),
        "parameter_jacobian_condition_number": condition,
        "active_bounds": result.active_mask.tolist(),
        "optimizer_evaluations": int(result.nfev),
        "optimizer_status": result.message,
    }


def calibrate_oxidation(tests, selected, fit_end_s):
    records, windows = oxidation_fit_records(tests, selected, fit_end_s)

    def residual(log_multipliers):
        kinetics = OxidationKinetics(*np.exp(log_multipliers))
        return np.concatenate([
            simulate_oxidation(config, kinetics, time_s, fitting=True) - observed
            for config, time_s, observed in records
        ])

    x = least_squares(
        residual, np.log([0.60, 0.40]), bounds=(np.log([0.025, 0.025]), np.log([20.0, 5.0])),
        diff_step=0.012, ftol=1e-5, xtol=1e-4, gtol=1e-4, max_nfev=36,
    )
    if not x.success:
        raise RuntimeError(f"Oxidation calibration failed: {x.message}")
    factors = OxidationKinetics(*map(float, np.exp(x.x)))
    info = oxidation_calibration_summary(x, "least squares on equally spaced conversion samples per case",
                                         windows, factors)
    info["log_parameter_jacobian_condition_number"] = info.pop("parameter_jacobian_condition_number")
    return factors, info


def calibrate_grain_oxidation(tests, selected, fit_end_s, reference=GrainOxidationKinetics()):
    reference.validate()
    records, windows = oxidation_fit_records(tests, selected, fit_end_s, grain=True)
    temperature = {config.gas_temperature_K for config, _, _ in records}
    oxygen_conditions = {(config.gas_temperature_K, config.pressure_Pa * config.oxygen_mole_fraction)
                         for config, _, _ in records}
    fit_temperature = len(temperature) > 1
    fit_oxygen = len(oxygen_conditions) > len(temperature)
    fit_shape = len(records) > 1
    active = np.array([fit_shape, True, True, fit_temperature, fit_shape, fit_oxygen])
    names = tuple(asdict(reference))
    initial = np.array([
        reference.fast_fraction, np.log(reference.fast_rate_s_inv), np.log(reference.slow_rate_s_inv),
        reference.slow_activation_J_mol / 1000.0,
        reference.slow_remaining_order, np.log(reference.oxygen_half_saturation_Pa),
    ])
    lower = np.array([0.03, np.log(5e-4), np.log(1e-5), 20.0, 1.02, np.log(50.0)])
    upper = np.array([0.90, np.log(0.20), np.log(0.10), 230.0, 10.0, np.log(8e4)])

    def unpack(values):
        parameters = initial.copy()
        parameters[active] = values
        f, log_fast, log_slow, e_slow, order, log_oxygen = parameters
        return GrainOxidationKinetics(
            fast_fraction=float(f), fast_rate_s_inv=math.exp(log_fast), slow_rate_s_inv=math.exp(log_slow),
            slow_activation_J_mol=float(1000.0 * e_slow),
            slow_remaining_order=float(order), oxygen_half_saturation_Pa=math.exp(log_oxygen),
            diffusivity_factor=reference.diffusivity_factor,
        )

    def residual(values):
        kinetics = unpack(values)
        return np.concatenate([
            simulate_oxidation(config, kinetics, time, fitting=True) - observed
            for config, time, observed in records
        ])

    x = least_squares(
        residual, initial[active], bounds=(lower[active], upper[active]), x_scale="jac",
        diff_step=0.012, ftol=2e-4, xtol=3e-4, gtol=5e-5, max_nfev=32,
    )
    if not x.success:
        raise RuntimeError(f"Grain oxidation calibration failed: {x.message}")
    factors = unpack(x.x)
    info = oxidation_calibration_summary(
        x, "full-window least squares on early and later conversion samples, fixed pore diffusivity", windows, factors,
    )
    info.update({
        "kinetic_reference_temperature_K": OX_KINETIC_REFERENCE_K,
        "fit_parameters": list(np.asarray(names[:-1])[active]),
        "fit_radial_cells": [config.radial_cells for config, _, _ in records],
        "fit_max_step_s": records[0][0].max_step_s,
    })
    return factors, info


def oxidation_time_grid(config, snapshots=()):
    time = np.r_[np.arange(0.0, config.duration_s, config.output_step_s), config.duration_s]
    snapshots = np.asarray(snapshots, dtype=float)
    return np.unique(np.r_[time, snapshots[(snapshots >= 0.0) & (snapshots <= config.duration_s)]])


def oxidation_probes(history: OxidationHistory, field, surface):
    cfg = history.config
    grid = AxisymmetricPelletGrid(cfg.diameter_m, cfg.radial_cells, cfg.angular_cells,
                                cfg.radial_stretch, cfg.equal_polar_angle)
    radial = grid.radial_centers_m
    average = np.average(field, axis=2, weights=grid.angular_weights)
    core = (radial[1]**2 * average[:, 0] - radial[0]**2 * average[:, 1]) / (radial[1]**2 - radial[0]**2)
    middle = np.array([np.interp(0.5 * grid.radius_m, radial, row) for row in average])
    return core, middle, np.average(surface, axis=1, weights=grid.angular_weights)


def save_oxidation_history(history: OxidationHistory, output: Path):
    cfg = history.config
    grid = AxisymmetricPelletGrid(cfg.diameter_m, cfg.radial_cells, cfg.angular_cells,
                                    cfg.radial_stretch, cfg.equal_polar_angle)
    t_core, t_middle, t_surface = oxidation_probes(history, history.temperature_K, history.surface_temperature_K)
    y_core, _, y_surface = oxidation_probes(history, history.oxygen_mole_fraction,
                                           history.surface_oxygen_mole_fraction)
    conversion = history.conversion
    o2_consumed_kg = history.dry_mass_kg * history.mass_gain_pct / 100.0
    x_times = history.time_s
    np.savetxt(
        output / "history.csv",
        np.column_stack((x_times, conversion, history.conversion_rate_s_inv, history.mass_gain_pct,
                         1e3 * o2_consumed_kg, 1e3 * (history.dry_mass_kg + o2_consumed_kg),
                         1e3 * history.equivalent_core_radius_m, t_core, t_middle, t_surface,
                         y_core, y_surface, history.average_front_oxygen,
                         history.oxygen_uptake_mol_s, history.reaction_heat_W, history.surface_heat_W,
                         history.oxygen_balance_mol, history.instantaneous_oxygen_balance_mol_s,
                         history.energy_residual_W)),
        delimiter=",", fmt="%.10g", comments="",
        header=("time_s,magnetite_conversion,oxidation_rate_s_inv,mass_gain_pct,mass_gain_g,pellet_mass_g,"
                "equivalent_core_radius_mm,core_temperature_K,middle_temperature_K,surface_temperature_K,"
                "core_oxygen_mole_fraction,surface_oxygen_mole_fraction,front_oxygen_mole_fraction,"
                "inward_oxygen_uptake_mol_s,reaction_heat_W,surface_heat_in_W,cumulative_oxygen_balance_mol,"
                "instantaneous_oxygen_balance_mol_s,energy_residual_W"),
    )
    local_conversion = history.local_conversion
    source_fields = {}
    if local_conversion is None:
        inner_faces = grid.radial_faces_m[:-1]**3
        outer_faces = grid.radial_faces_m[1:]**3
        front_vol = (grid.radius_m * history.core_over_radius[:, None, :])**3
        local_conversion = 1.0 - np.clip((front_vol - inner_faces[None, :, None])
                                        / (outer_faces - inner_faces)[None, :, None], 0.0, 1.0)
    mag0_kg_m3 = cfg.magnetite_mass_fraction * cfg.dry_density_kg_m3
    if history.local_conversion_rate_s_inv is not None:
        local_rate = history.local_conversion_rate_s_inv
        local_uptake = (0.25 * mag0_kg_m3 / OX_MW_MAGNETITE) * local_rate
        source_fields = {
            "magnetite_conversion_rate_s_inv": local_rate,
            "oxygen_sink_mol_m3_pellet_s": local_uptake,
            "reaction_heat_W_m3_pellet": OX_HEAT_J_MOL_O2 * local_uptake,
            "equivalent_core_radius_m_by_sector": grid.radius_m * history.core_over_radius,
            "x50_front_radius_m_by_sector": local_oxidation_front_radii(grid.radial_centers_m, local_conversion),
        }
    else:
        source_fields["core_radius_m"] = grid.radius_m * history.core_over_radius
    oxygen_concentration = cfg.pressure_Pa * history.oxygen_mole_fraction / (R_GAS * history.temperature_K)
    hematite_produced_kg_m3 = mag0_kg_m3 * local_conversion * 6.0 * OX_MW_HEMATITE / (4.0 * OX_MW_MAGNETITE)
    np.savez_compressed(
        output / "fields.npz", time_s=x_times, radial_faces_m=grid.radial_faces_m,
        radial_centers_m=grid.radial_centers_m, mu_faces=grid.mu_faces, mu_centers=grid.mu_centers,
        cell_volume_m3=grid.volumes_m3, temperature_K=history.temperature_K,
        oxygen_mole_fraction=history.oxygen_mole_fraction, oxygen_mol_m3_pore=oxygen_concentration,
        magnetite_conversion=local_conversion, magnetite_kg_m3_pellet=mag0_kg_m3 * (1.0 - local_conversion),
        hematite_produced_kg_m3_pellet=hematite_produced_kg_m3,
        **source_fields,
    )
    mass_closure = np.sum(
        (mag0_kg_m3 * (1.0 - local_conversion) + hematite_produced_kg_m3) * grid.volumes_m3,
        axis=(1, 2),
    ) - cfg.magnetite_mass_fraction * history.dry_mass_kg - o2_consumed_kg
    balance = {
        "stoichiometric_solid_mass_residual_kg": float(np.max(np.abs(mass_closure))),
        "cumulative_oxygen_residual_mol": float(np.max(np.abs(history.oxygen_balance_mol))),
        "instantaneous_oxygen_residual_mol_s": float(np.max(np.abs(history.instantaneous_oxygen_balance_mol_s))),
        "energy_residual_W": float(np.max(np.abs(history.energy_residual_W))),
    }
    metadata = {"conditions_SI": asdict(cfg), "balances": balance,
                "oxidation_model": "grain" if history.local_conversion is not None else "scm"}
    if history.local_conversion is not None:
        metadata["front_definition"] = (
            "Local X=0.50. The per-sector radius bounds the converted region connected to the surface. "
            "NaN means the surface has not reached X=0.50; zero means the sector has passed it throughout."
        )
    (output / "conditions.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def comparison_prediction(history, test, times):
    values = history.conversion if test.measurement_kind == "conversion" else history.mass_gain_pct
    return np.interp(times, history.time_s, values)


def compare_oxidation(test, name, base, fitted, fit_windows, output):
    values = test.experiment[test.experiment[:, 0] <= fitted.time_s[-1]]
    time, measured = values.T
    published = np.interp(time, *test.published_model.T, left=np.nan, right=np.nan)
    base_values = comparison_prediction(base, test, time)
    fitted_values = comparison_prediction(fitted, test, time)
    np.savetxt(output / "comparison.csv", np.column_stack((time, measured, published, base_values, fitted_values)),
               fmt="%.8g", delimiter=",", comments="",
               header=f"time_s,experiment_{test.measurement_kind},published_model,bed_parameters,selected_parameters")
    np.savetxt(output / "published_model.csv", test.published_model, fmt="%.8g", delimiter=",", comments="",
               header=f"time_s,{test.measurement_kind}")
    windows = [("all_observed", np.ones(time.size, dtype=bool))]
    if name in fit_windows:
        end = fit_windows[name][1]
        labels = ("calibration", "held_out_tail") if fitted.exterior is None else ("kinetics_fit_window", "after_kinetics_fit")
        windows.extend([(labels[0], time <= end), (labels[1], time > end)])
    else:
        windows.append(("held_out_first_1000s", time <= 1000.0))

    rows = []
    for title, use in windows:
        if not np.any(use):
            continue
        for model, prediction in (("bed", base_values), ("selected", fitted_values), ("published", published)):
            overlap = use & np.isfinite(prediction)
            if not np.any(overlap):
                continue
            difference = prediction[overlap] - measured[overlap]
            rows.append({
                "case": name, "quantity": test.measurement_kind,
                "role": (("calibration_case" if fitted.exterior is None else "kinetics_source_case")
                         if name in fit_windows else "held_out_case"),
                "window": title, "model": model, "n": int(difference.size),
                "first_time_s": float(time[overlap][0]), "last_time_s": float(time[overlap][-1]),
                "rmse": float(np.sqrt(np.mean(difference**2))),
                "mae": float(np.mean(np.abs(difference))), "bias": float(np.mean(difference)),
                "last_error": float(difference[-1]),
            })
    (output / "data_source.txt").write_text(
        test.source + "\n"
        "RMSE on conversion is in fraction units. RMSE on mass gain is in percentage points of pellet mass.\n",
        encoding="utf-8",
    )
    return rows


OX_VALIDATION_PANELS = (
    "pu-873", "pu-1073", "pu-1273",
    "pu-1273-o2-05", "pu-1273-o2-10", "pu-1273-o2-15",
    "kumar-873", "kumar-1073", "kumar-100",
    "kumar-973", "forsmo-1073", "forsmo-1473",
)


def plot_oxidation_comparisons(results, tests, fit_windows, output, selected_label):
    groups = [
        ("Fig_01_temperature_sweep.png", ("kumar-873", "kumar-973", "kumar-1073")),
        ("Fig_02_oxygen_sweep.png", ("kumar-015", "kumar-030", "kumar-100")),
        ("Fig_03_mass_gain_comparison.png", ("forsmo-1073", "forsmo-1473")),
        ("Fig_04_pu_temperature_sweep.png", ("pu-873", "pu-973", "pu-1073", "pu-1173", "pu-1273")),
        ("Fig_05_pu_oxygen_sweep.png", ("pu-1273-o2-05", "pu-1273-o2-10", "pu-1273-o2-15", "pu-1273-o2-20")),
    ]
    overview_filename = "Fig_00_oxidation_validation.png"
    if all(name in results for name in OX_VALIDATION_PANELS):
        groups.insert(0, (overview_filename, OX_VALIDATION_PANELS))
    with plt.rc_context(PAPER_FONT_STYLE):
        for filename, names in groups:
            names = [name for name in names if name in results]
            if not names:
                continue
            overview = filename == overview_filename
            ncols = min(3, len(names))
            nrows = math.ceil(len(names) / ncols)
            fig, axes = plt.subplots(nrows, ncols, figsize=(4.16 * ncols, (2.71 if overview else 3.40) * nrows),
                                     layout="constrained", squeeze=False)
            for i, (ax, name) in enumerate(zip(axes.flat, names)):
                test = tests[name]
                history = results[name]
                in_minutes = name.startswith("pu-")
                time_unit = 60.0 if in_minutes else 1.0
                mass_gain = test.measurement_kind == "mass_gain_pct"
                scale = 1.0 if mass_gain else 100.0
                t_exp, y_exp = test.experiment.T
                t_pub, y_pub = test.published_model.T
                end = t_exp[-1] if overview else max(t_exp[-1], t_pub[-1])
                end = min(end, history.time_s[-1])
                use_exp, use_pub, use_model = t_exp <= end, t_pub <= end, history.time_s <= end
                family = name.split("-")[0].capitalize()
                reference_tag = " [Fig. 7]" if name == "pu-1273-o2-20" else ""
                ax.set(xlim=(0.0, 1.022 * end / time_unit), ylim=(0.0, 3.55 if mass_gain else 103.0),
                       xlabel="Time (min)" if in_minutes else "Time (s)",
                       title=f"({chr(97+i)})  {family}  {test.config.gas_temperature_K:.0f} K, "
                             f"{test.config.oxygen_mole_fraction * 100:g}% O₂{reference_tag}")
                if not overview or i % ncols == 0 or mass_gain:
                    ax.set_ylabel("Pellet mass gain (%)" if mass_gain else "Magnetite conversion (%)")
                if not overview and name in fit_windows:
                    ax.axvspan(0.0, min(end, fit_windows[name][1]) / time_unit, color="#e7eef3",
                               alpha=0.60, linewidth=0)
                ax.plot(t_exp[use_exp] / time_unit, scale * y_exp[use_exp], "o", color="#1748be",
                        mfc="white", ms=3.5, mew=0.9, markevery=max(1, int(use_exp.sum()) // 30),
                        label=f"{test.experiment_author} experiment", zorder=4)
                ax.plot(t_pub[use_pub] / time_unit, scale * y_pub[use_pub], "--",
                        color="#52555c", lw=1.35, label=f"{test.published_model_author} model prediction")
                t_model = history.time_s[use_model]
                ax.plot(t_model / time_unit, scale * comparison_prediction(history, test, t_model), "-.",
                        color="#087b54", lw=1.65, label=selected_label)
                ax.grid(axis="y", color="#d8dde0", lw=0.6)
                legend_location = "upper left" if name == "pu-1273-o2-05" else "lower right"
                ax.legend(loc=legend_location, frameon=True, framealpha=0.93, fontsize=8.15)
            for ax in tuple(axes.flat)[len(names):]:
                ax.set_visible(False)
            fig.savefig(output / filename, dpi=300, facecolor="white")
            plt.close(fig)


def draw_oxidation_section(ax, history, grid, index, plot_radius):
    unit = np.linspace(-1.0, 1.0, 361)
    xx, zz = np.meshgrid(unit, unit)
    radial = np.hypot(xx, zz)
    mu = np.divide(zz, radial, out=np.zeros_like(radial), where=radial > 0.0)
    if history.local_conversion is None:
        radius_ratio = history.core_over_radius[index]
        x_field = (radial > np.interp(mu, grid.mu_centers, radius_ratio)).astype(float)
    else:
        interpolate = RegularGridInterpolator((grid.radial_centers_m, grid.mu_centers),
                                              history.local_conversion[index])
        coordinates = np.stack((np.clip(radial * grid.radius_m, *grid.radial_centers_m[[0, -1]]),
                                np.clip(mu, *grid.mu_centers[[0, -1]])), axis=-1)
        x_field = interpolate(coordinates)
    x_field = np.where(radial <= 1.0, x_field, np.nan)
    x, z = xx * plot_radius, zz * plot_radius
    color = ax.pcolormesh(x, z, x_field, cmap="jet", vmin=0.0, vmax=1.0, shading="auto")
    if history.local_conversion is None:
        theta = np.linspace(0.0, 2.0 * math.pi, 501)
        radius = plot_radius * np.interp(np.cos(theta), grid.mu_centers, radius_ratio)
        if 0.0001 < np.max(radius_ratio) < 0.99999:
            ax.plot(radius * np.sin(theta), radius * np.cos(theta), color="white", lw=1.1)
    elif np.nanmin(x_field) < OX_FRONT_CONVERSION < np.nanmax(x_field):
        ax.contour(x, z, x_field, levels=[OX_FRONT_CONVERSION], colors="white", linewidths=1.1)
    ax.add_patch(Circle((0.0, 0.0), plot_radius, fill=False, lw=0.9, edgecolor="#151515"))
    limit = 1.04 * plot_radius
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal")
    ax.axis("off")
    return color


def save_oxidation_fronts(history, snapshots, output, make_plots):
    cfg = history.config
    grid = AxisymmetricPelletGrid(cfg.diameter_m, cfg.radial_cells, cfg.angular_cells,
                                    cfg.radial_stretch, cfg.equal_polar_angle)
    times = np.asarray(snapshots)
    indexed = np.searchsorted(history.time_s, times)
    radius_by_ring = grid.radius_m * history.core_over_radius[indexed]
    if history.local_conversion is None:
        depth_columns = "positive_z_shell_thickness_mm,negative_z_shell_thickness_mm"
    else:
        radius_by_ring = local_oxidation_front_radii(grid.radial_centers_m, history.local_conversion[indexed])
        depth_columns = "positive_z_x50_front_depth_mm,negative_z_x50_front_depth_mm"
    equivalent_core = history.equivalent_core_radius_m[indexed]
    summary = np.column_stack((times, history.conversion[indexed], 1e3 * equivalent_core,
                              1e3 * (grid.radius_m - equivalent_core),
                              1e3 * (grid.radius_m - radius_by_ring[:, -1]),
                              1e3 * (grid.radius_m - radius_by_ring[:, 0])))
    np.savetxt(output / "front_snapshots.csv", summary, delimiter=",", fmt="%.8g", comments="",
               header="time_s,conversion,equivalent_core_radius_mm,equivalent_shell_thickness_mm," + depth_columns)
    if not make_plots:
        return

    ncols = min(3, len(times))
    nrows = math.ceil(len(times) / ncols)
    with plt.rc_context(PAPER_FONT_STYLE):
        fig, axes = plt.subplots(nrows, ncols, figsize=(2.95*ncols, 2.68*nrows),
                                 squeeze=False, layout="constrained")
        used = []
        for i, (ax, time, index, x) in enumerate(zip(axes.flat, times, indexed, summary[:, 1])):
            color = draw_oxidation_section(ax, history, grid, index, plot_radius=1.0)
            ax.set_title(f"({chr(97+i)})  {time:g} s  |  $X$ = {x:.1%}")
            used.append(ax)
        for ax in list(axes.flat)[len(used):]:
            ax.set_visible(False)
        bar = fig.colorbar(color, ax=used, fraction=0.033, pad=0.017, shrink=0.86)
        bar.set_label("Local magnetite conversion")
        fig.savefig(output / "oxidation_fronts.png", dpi=300, facecolor="white")
        plt.close(fig)


def plot_kumar_front_reference(history, photo_path, output):
    photo = plt.imread(photo_path)
    height, width = photo.shape[:2]
    if abs(height / width - 2658 / 1160) > 0.02:
        raise ValueError("Use the uncropped publisher PNG of Kumar et al. (2019), Fig. 4.")
    t_samples = (120.0, 480.0)
    cfg = history.config
    grid = AxisymmetricPelletGrid(cfg.diameter_m, cfg.radial_cells, cfg.angular_cells,
                                    cfg.radial_stretch, cfg.equal_polar_angle)
    radius_mm = grid.radius_m * 1000.0
    i = np.searchsorted(history.time_s, t_samples)
    with plt.rc_context(PAPER_FONT_STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(7.4, 7.6), layout="constrained")
        for j, (time, section_rows) in enumerate(zip(t_samples, [(325, 950), (1697, 2322)])):
            top, bottom = (round(y * height / 2658.0) for y in section_rows)
            ax = axes[0, j]
            ax.imshow(photo[top:bottom, :round(752 * width / 1160.0)], cmap="gray")
            ax.set_title(f"Sandeep Kumar et al. (2019), {time:g} s")
            ax.set_axis_off()

            ax = axes[1, j]
            color = draw_oxidation_section(ax, history, grid, i[j], plot_radius=radius_mm)
            bar_start = radius_mm - 2.33
            ax.plot([bar_start, bar_start+2.0], [-radius_mm+0.13]*2, color="#252525", lw=1.6)
            ax.text(bar_start+1.0, -radius_mm+0.25, "2 mm", fontsize=8, ha="center", va="bottom")
            model = "SCM" if history.local_conversion is None else "Grain model"
            ax.set_title(f"{model}, $X$ = {history.conversion[i[j]]:.1%}")
            ax.set(xlim=(-1.07*radius_mm, 1.07*radius_mm), ylim=(-1.07*radius_mm, 1.07*radius_mm), aspect="equal")
            ax.set_axis_off()
        fig.colorbar(color, ax=list(axes[1]), label="Local magnetite conversion", shrink=0.78)
        fig.supxlabel("Photographs cropped from Sandeep Kumar et al. (2019), Fig. 4, CC BY 4.0.\n"
                      "https://doi.org/10.1007/s11663-018-1423-4  |  https://creativecommons.org/licenses/by/4.0/",
                      fontsize=8.5)
        fig.savefig(output, dpi=300, facecolor="white")
        plt.close(fig)


def plot_oxidation_thermal_history(history, path):
    core_K, middle_K, surface_K = oxidation_probes(
        history, history.temperature_K, history.surface_temperature_K,
    )
    core_O2, _, surface_O2 = oxidation_probes(
        history, history.oxygen_mole_fraction, history.surface_oxygen_mole_fraction,
    )
    t = history.time_s
    with plt.rc_context(PAPER_FONT_STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(8.8, 6.4), layout="constrained")
        ax = axes[0, 0]
        for line, name in [(core_K,"Center"), (middle_K,"Half radius"), (surface_K,"Surface")]:
            ax.plot(t, line - 273.15, lw=1.65, label=name)
        ax.axhline(history.config.gas_temperature_K - 273.15, color="black", ls="--", lw=1, label="Gas")
        ax.set_ylabel("Temperature (°C)")
        ax.legend(fontsize=8)
        ax = axes[0, 1]
        ax.plot(t, 100.0*surface_O2, lw=1.65, label="Surface")
        ax.plot(t, 100.0*core_O2, lw=1.65, label="Center")
        active = np.where(history.conversion < 0.999999, history.average_front_oxygen, np.nan)
        front_label = "SCM interface" if history.local_conversion is None else "$X_{local}=0.50$ contour"
        ax.plot(t, 100.0*active, lw=1.65, label=front_label)
        ax.set_ylabel("Oxygen (mol%)")
        ax.legend(fontsize=8)
        ax = axes[1, 0]
        ax.plot(t, history.conversion, lw=1.65, label="Magnetite conversion")
        ax.plot(t, 2.0*history.equivalent_core_radius_m/history.config.diameter_m, lw=1.65,
                label="Equivalent core radius / pellet radius")
        ax.legend(fontsize=8)
        ax.set_ylabel("Fraction")
        ax = axes[1, 1]
        ax.plot(t, history.conversion_rate_s_inv, lw=1.65)
        ax.set_ylabel(r"Oxidation rate (s$^{-1}$)")
        for i, ax in enumerate(axes.flat):
            ax.set(xlim=(0.0,t[-1]), xlabel="Time (s)", title=f"({chr(97+i)})")
            ax.grid(axis="y", color="#dde1e4", lw=0.6)
        fig.savefig(path, dpi=300, facecolor="white")
        plt.close(fig)


def coupled_field_indices(time_s, progress, requested):
    if requested is None:
        progress = np.maximum.accumulate(progress)
        if progress[-1] > 1e-12:
            return np.unique([np.argmin(np.abs(progress - f * progress[-1])) for f in (0.2, 0.55, 0.9)])
        requested = np.linspace(time_s[0], time_s[-1], 3)
    return np.unique([np.argmin(np.abs(time_s - time)) for time in requested])


def meridional_field(radius_centers, mu_centers, values, x, z, inner, outer):
    xx, zz = np.meshgrid(x, z)
    radius = np.hypot(xx, zz)
    mu = np.divide(zz, radius, out=np.zeros_like(radius), where=radius > 0.0)
    location = np.stack((np.clip(radius, *radius_centers[[0, -1]]), np.clip(mu, *mu_centers[[0, -1]])), axis=-1)
    values = RegularGridInterpolator((radius_centers, mu_centers), values)(location)
    return np.ma.masked_where((radius < inner) | (radius > outer), values)


def plot_coupled_species(domain, solid_radius, solid_mu, time_s, gas, pore, material, labels, output):
    grid = domain.grid
    rectangular = isinstance(grid, RectangularGasMesh)
    pellet_axis = np.linspace(-1.045, 1.045, 168)
    if rectangular:
        gas_polygons = 1e3 * grid.cell_vertices_m
        gas_limits = rectangular_plot_limits(grid, near=True)
        stream = rectangular_streamlines(domain, gas_limits)
    else:
        gas_x = np.linspace(-2.3, 2.3, 222)
        gas_z = np.linspace(-3.5, 2.4, 272)
        gas_u = meridional_field(grid.centers, grid.mu, domain.velocity_radial_m_s,
                                 gas_x, gas_z, 1.0, grid.faces[-1]) * np.sign(gas_x)
        gas_w = meridional_field(grid.centers, grid.mu, domain.velocity_axial_m_s,
                                 gas_x, gas_z, 1.0, grid.faces[-1])
    limits = [(float(q.min()), float(q.max())) for q in (gas, pore)] + [(0.0, 1.0)]
    limits = [(lo, max(lo + max(1e-6, abs(lo) * 1e-6), hi)) for lo, hi in limits]
    cmaps = (("jet", "jet", "jet") if rectangular else
             ("viridis", "cividis", "cividis" if labels[2].startswith("Liquid") else "magma"))
    fields = (gas, pore, material)
    pages = math.ceil(len(time_s) / 3)
    with plt.rc_context(PAPER_FONT_STYLE):
        for page in range(pages):
            indices = range(3 * page, min(3 * (page + 1), len(time_s)))
            fig, axes = plt.subplots(3, len(indices), figsize=(3.35 * len(indices) + 1.2, 8.8),
                                     constrained_layout=True, squeeze=False, height_ratios=[1.48, 1.0, 1.0])
            for j, index in enumerate(indices):
                axes[0, j].set_title(f"$t$ = {time_s[index]:g} s", fontsize=14, fontweight="bold")
                for row, (q, cmap, lim) in enumerate(zip(fields, cmaps, limits)):
                    ax = axes[row, j]
                    if row == 0 and rectangular:
                        panel = plot_gas_cells(ax, gas_polygons, q[index], lim, cmap)
                        if stream is not None:
                            ax.streamplot(*stream, color=(0.08, 0.13, 0.18, 0.52), density=0.66,
                                          linewidth=0.5, arrowsize=0.55)
                        radius_mm = domain.radius_m * 1e3
                        ax.add_patch(Circle((0, 0), radius_mm, fc="white", ec="#293947", lw=0.9, zorder=4))
                        ax.set(xlim=gas_limits[0], ylim=gas_limits[1], aspect="equal", xlabel="r (mm)")
                        if j == 0:
                            ax.set_ylabel("z (mm)")
                        else:
                            ax.tick_params(labelleft=False)
                        if j == len(indices) - 1:
                            fig.colorbar(panel, ax=axes[row].tolist(), shrink=0.78, pad=0.025).set_label(labels[row], size=11)
                        continue
                    if row == 0:
                        x, z = gas_x, gas_z
                        raster = meridional_field(grid.centers, grid.mu, q[index], x, z, 1.0, grid.faces[-1])
                    else:
                        x = z = pellet_axis
                        raster = meridional_field(solid_radius, solid_mu, q[index], x, z, 0.0, 1.0)
                    panel = ax.pcolormesh(x, z, raster, shading="auto", cmap=cmap, vmin=lim[0], vmax=lim[1], rasterized=True)
                    if row == 0 and domain.inlet_velocity_m_s > 0.0:
                        ax.streamplot(x, z, gas_u, gas_w, color=(0.08, 0.13, 0.18, 0.47), density=0.63,
                                      linewidth=0.5, arrowsize=0.52, minlength=0.12)
                    ax.add_patch(Circle((0.0, 0.0), 1.0, fc="white" if row == 0 else "none",
                                        ec="#293947", lw=1.0 if row else 1.25, zorder=4))
                    ax.set(xlim=(x[0], x[-1]), ylim=(z[0], z[-1]), aspect="equal")
                    if row:
                        ax.axis("off")
                    else:
                        ax.set_xlabel("$x/R$")
                        if j == 0:
                            ax.set_ylabel("$z/R$")
                        else:
                            ax.tick_params(labelleft=False)
                    if j == len(indices) - 1:
                        bar = fig.colorbar(panel, ax=axes[row].tolist(), shrink=0.78, pad=0.025)
                        bar.set_label(labels[row], size=11)
            filename = "coupled_species_fields.png" if pages == 1 else f"coupled_species_fields_{page+1:02d}.png"
            fig.savefig(output / filename, dpi=300, facecolor="white")
            plt.close(fig)


def plot_exterior_velocity(domain, output):
    grid = domain.grid
    with plt.rc_context(PAPER_FONT_STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.12), constrained_layout=True)
        for ax, limit, title in zip(axes, (grid.faces[-1], min(2.7, grid.faces[-1])), ("Outer domain", "Near the pellet")):
            x = z = np.linspace(-limit, limit, 220)
            u = meridional_field(grid.centers, grid.mu, domain.velocity_radial_m_s, x, z, 1.0, grid.faces[-1]) * np.sign(x)
            w = meridional_field(grid.centers, grid.mu, domain.velocity_axial_m_s, x, z, 1.0, grid.faces[-1])
            contour = ax.pcolormesh(x, z, np.hypot(u, w), shading="auto", cmap="plasma", vmin=0,
                                    vmax=max(1e-12, float(np.max(np.hypot(domain.velocity_radial_m_s,
                                                                         domain.velocity_axial_m_s)))))
            if domain.inlet_velocity_m_s > 0:
                ax.streamplot(x, z, u, w, color="#364655", density=0.83, linewidth=0.55, arrowsize=0.65)
            ax.add_patch(Circle((0.0, 0.0), 1.0, fc="white", ec="#212A33", lw=1.15, zorder=4))
            ax.set(xlabel="$x/R$", ylabel="$z/R$", title=title, aspect="equal")
        fig.colorbar(contour, ax=axes.tolist(), pad=0.02, shrink=0.81, label=r"Gas speed (m s$^{-1}$)")
        fig.savefig(output / "external_velocity_field.png", dpi=300, facecolor="white")
        plt.close(fig)


def rectangular_plot_limits(mesh, near):
    geometry = mesh.geometry
    radial = geometry.tube_radius_m
    bottom, top = geometry.height_below_m, geometry.height_above_m
    if near:
        radius = mesh.pellet_radius_m
        radial = min(radial, 2.5 * radius)
        bottom, top = min(bottom, 3.2 * radius), min(top, 3.2 * radius)
    return (0.0, 1e3 * radial), (-1e3 * bottom, 1e3 * top)


def plot_gas_cells(ax, polygons_mm, field, limits, cmap="jet"):
    panel = PolyCollection(polygons_mm, array=field, cmap=cmap, edgecolors="face", linewidths=0,
                           antialiaseds=False, rasterized=True)
    panel.set_clim(*limits)
    ax.add_collection(panel)
    return panel


def rectangular_streamlines(domain, limits):
    grid = domain.grid
    if domain.inlet_velocity_m_s == 0.0:
        return None
    r = np.linspace(*limits[0], 85)
    z = np.linspace(*limits[1], 150)
    rr, zz = np.meshgrid(r, z)
    samples = np.concatenate((grid.quads[:, [0, 1, 2]], grid.quads[:, [0, 2, 3]]))
    tri = Triangulation(*(1e3 * grid.nodes_m).T, samples)
    vertices = grid.quads.ravel()
    n_vertices = len(grid.nodes_m)
    weights = np.repeat(grid.volumes_m3, 4)
    total = np.bincount(vertices, weights=weights, minlength=n_vertices)
    components = []
    for field in (domain.velocity_radial_m_s, domain.velocity_axial_m_s):
        sums = np.bincount(vertices, weights=weights * np.repeat(field, 4), minlength=n_vertices)
        components.append(LinearTriInterpolator(tri, sums / total)(rr, zz))
    return r, z, *components


def plot_rectangular_mesh(mesh, pellet_faces, pellet_mu_faces, output):
    xy = mesh.nodes_m * 1e3
    near, full = rectangular_plot_limits(mesh, near=True), rectangular_plot_limits(mesh, near=False)
    radius_mm = mesh.pellet_radius_m * 1e3
    theta = np.linspace(0.0, math.pi, 361)
    mu = pellet_mu_faces
    with plt.rc_context(PAPER_FONT_STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(8.6, 6.2), constrained_layout=True,
                                 gridspec_kw={"width_ratios": [1, 1.28]})
        for ax, limits, title in zip(axes, (full, near), ("(a) Gas domain", "(b) Pellet and near-wall mesh")):
            ax.add_collection(LineCollection(xy[mesh.faces], linewidths=0.29, color="#495364"))
            for s in 1e3 * pellet_faces[1:]:
                ax.plot(s * np.sin(theta), s * np.cos(theta), color="#2462a8", lw=0.25)
            for direction in np.column_stack((np.sqrt(1.0 - mu**2), mu)):
                ax.plot([0.0, radius_mm * direction[0]], [0.0, radius_mm * direction[1]], color="#2462a8", lw=0.25)
            for mask, label, color in ((mesh.inlet, "Inlet", "#1466ac"), (mesh.outlet, "Outlet", "#a52b31")):
                ax.add_collection(LineCollection(xy[mesh.faces[mask]], color=color, linewidths=2.0, label=label))
            ax.set(xlim=limits[0], ylim=limits[1], aspect="equal", xlabel="r (mm)", ylabel="z (mm)", title=title)
        axes[0].legend(loc="upper left", frameon=False)
        fig.savefig(output / "external_mesh.png", dpi=300, facecolor="white")
        plt.close(fig)


def save_rectangular_mesh_only(diameter_m, radial_cells, angular_cells, exterior, output, make_plot):
    pellet = AxisymmetricPelletGrid(diameter_m, radial_cells, angular_cells,
                                  RECTANGULAR_PELLET_RADIAL_STRETCH, equal_polar_angle=True)
    mesh = RectangularGasMesh(pellet, exterior)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / "mesh.npz",
        gas_nodes_rz_m=mesh.nodes_m, gas_quads=mesh.quads, gas_cell_region=mesh.cell_region,
        gas_face_nodes=mesh.faces, gas_face_boundary=mesh.boundary_labels, gas_cell_volume_m3=mesh.volumes_m3,
        gas_shell_boundary_nodes=mesh.shell_boundary_nodes, gas_h_seam_nodes=mesh.h_seam_nodes,
        gas_pellet_faces=np.flatnonzero(mesh.pellet_surface), gas_pellet_patch_area_m2=mesh.surface_patch_area_m2,
        pellet_s_faces_m=pellet.radial_faces_m, pellet_mu_faces=pellet.mu_faces, pellet_cell_volume_m3=pellet.volumes_m3,
    )
    report = {**asdict(mesh.geometry), **mesh.mesh_metadata(pellet.radial_faces_m, pellet.mu_faces),
              "pellet_radius_m": pellet.radius_m}
    (output / "mesh.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if make_plot:
        plot_rectangular_mesh(mesh, pellet.radial_faces_m, pellet.mu_faces, output)
    print(f"Mesh ready: {mesh.shape[0]} gas cells, {pellet.shape[0]} × {pellet.shape[1]} pellet cells, "
          f"minimum gas cell corner angle {mesh.minimum_corner_angle_deg:.1f}°. {output.resolve()}")


def plot_rectangular_velocity(domain, output):
    mesh = domain.grid
    polygons = 1e3 * mesh.cell_vertices_m
    near, full = rectangular_plot_limits(mesh, near=True), rectangular_plot_limits(mesh, near=False)
    radius_mm = domain.radius_m * 1e3
    speed = np.hypot(domain.velocity_radial_m_s, domain.velocity_axial_m_s)
    with plt.rc_context(PAPER_FONT_STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(10.4, 5.9), constrained_layout=True)
        names = ("(a) Gas speed", "(b) Near-pellet flow", "(c) Gauge pressure")
        for i, (ax, limits, title) in enumerate(zip(axes, (full, near, full), names)):
            velocity_panel = i < 2
            field = speed if velocity_panel else domain.pressure_gauge_Pa
            low = 0.0 if velocity_panel else float(field.min())
            high = max(float(field.max()), low + max(1e-15, 1e-10 * abs(low)))
            contour = plot_gas_cells(ax, polygons, field, (low, high))
            stream = rectangular_streamlines(domain, limits) if velocity_panel else None
            if stream is not None:
                ax.streamplot(*stream, density=0.75, color="#303c4d", linewidth=0.45, arrowsize=0.55)
            ax.add_patch(Circle((0, 0), radius_mm, fc="white", ec="#263645", lw=0.9, zorder=4))
            ax.set(xlim=limits[0], ylim=limits[1], aspect="equal", xlabel="r (mm)", ylabel="z (mm)", title=title)
            unit = r"Speed (m s$^{-1}$)" if velocity_panel else "Gauge pressure (Pa)"
            fig.colorbar(contour, ax=ax, orientation="horizontal", shrink=0.9, pad=0.08).set_label(unit)
        fig.savefig(output / "external_velocity_field.png", dpi=300, facecolor="white")
        plt.close(fig)


def save_coupled_results(history, domain, output, make_plots, requested=None, drying_model=None):
    drying = drying_model is not None
    one_way_drying = drying and not drying_model.use_resolved_exterior
    cfg = history.config
    grid = domain.grid
    radius_m = domain.radius_m
    if drying:
        progress = history.water_mass_kg[0] - history.water_mass_kg
        solid_faces, solid_centers, solid_mu_faces, solid_mu = (history.radial_faces_m, history.radial_centers_m,
                                                                history.mu_faces, history.mu_centers)
        scalar_to_mole_fraction = R_GAS * domain.reference_K / (MW_WATER * cfg.pressure_Pa)
        flux_unit = "kg_s"
    else:
        progress = history.conversion
        pellet = AxisymmetricPelletGrid(cfg.diameter_m, cfg.radial_cells, cfg.angular_cells,
                                    cfg.radial_stretch, cfg.equal_polar_angle)
        solid_faces, solid_centers, solid_mu_faces, solid_mu = (pellet.radial_faces_m, pellet.radial_centers_m,
                                                                pellet.mu_faces, pellet.mu_centers)
        scalar_to_mole_fraction = R_GAS * domain.reference_K / cfg.pressure_Pa
        flux_unit = "mol_s"
    indices = coupled_field_indices(history.time_s, progress, requested)
    times = history.time_s[indices]
    external_t, external_y, heat_fluxes, species_fluxes, residuals = [], [], [], [], []
    for i in indices:
        if drying:
            vector = np.r_[history.temperature_K[i].ravel(), history.water_kg_m3[i].ravel(),
                           history.vapour_density_kg_m3[i].ravel(), np.zeros(len(solid_mu))]
            far_K, heat_flux, species_flux, far_value = drying_model._evaluate(
                history.time_s[i], vector, export_boundary=True,
            )
            pellet_outflow = history.outlet_vapour_rate_kg_s[i]
        else:
            surface_K, far_K = history.surface_temperature_K[i], cfg.gas_temperature_K
            far_value = cfg.oxygen_mole_fraction / scalar_to_mole_fraction
            species_flux = domain.species.surface_flux(history.surface_oxygen_mole_fraction[i] /
                                                        scalar_to_mole_fraction, far_value)
            pellet_outflow = -history.oxygen_uptake_mol_s[i]
            heat_flux = domain.heat.surface_flux(surface_K, far_K)
        t_field, heat_error = domain.heat.field(heat_flux, far_K)
        scalar_field, species_error = domain.species.field(species_flux, far_value)
        external_t.append(t_field)
        y_gas = scalar_field * scalar_to_mole_fraction
        if not np.isfinite(y_gas).all() or not np.isfinite(t_field).all():
            raise RuntimeError(f"Non-finite exterior scalar fields at {history.time_s[i]:g} s.")
        if y_gas.min() < -1e-8 or y_gas.max() > 1.0 + 1e-8 or t_field.min() <= 0.0:
            message = (f"Exterior temperature or mole fraction outside its physical range at {history.time_s[i]:g} s. "
                       "Check the prescribed surface fluxes, inlet flow and gas boundaries.")
            if not one_way_drying:
                raise RuntimeError(message)
            print(f"Gas field diagnostic: {message}", flush=True)
        external_y.append(y_gas if one_way_drying else np.clip(y_gas, 0.0, 1.0))
        heat_fluxes.append(heat_flux)
        species_fluxes.append(species_flux)
        residuals.append((history.time_s[i], species_flux.sum(), species_error, species_flux.sum() - pellet_outflow,
                          heat_flux.sum(), heat_error))
    external_t, external_y = np.asarray(external_t), np.asarray(external_y)
    scalar = "H2O" if drying else "O2"
    if drying:
        material_data = history.water_kg_m3[indices]
        pore_data = history.vapour_density_kg_m3[indices]
        material_plot = material_data / max(history.initial_water_kg_m3, 1e-30)
        pore_plot = pore_data
        fields = {"pellet_liquid_water_kg_m3": material_data, "pellet_pore_H2O_density_kg_m3": pore_data}
        labels = ("External H$_2$O (mol %)", r"Pore H$_2$O (kg m$^{-3}$)", "Liquid water $W/W_0$")
    else:
        material_plot = history.local_conversion[indices]
        pore_data = history.oxygen_mole_fraction[indices]
        pore_plot = 100.0 * pore_data
        initial_magnetite = cfg.dry_density_kg_m3 * cfg.magnetite_mass_fraction
        fields = {"pellet_pore_O2_mole_fraction": pore_data, "pellet_Fe3O4_conversion": material_plot,
                  "pellet_Fe3O4_kg_m3": initial_magnetite * (1.0 - material_plot),
                  "pellet_formed_Fe2O3_kg_m3": initial_magnetite * material_plot * 1.5 * OX_MW_HEMATITE / OX_MW_MAGNETITE}
        labels = ("External O$_2$ (mol %)", "Pore O$_2$ (mol %)", "Fe$_3$O$_4$ conversion $X$")
    rectangular = isinstance(grid, RectangularGasMesh)
    if rectangular:
        gas_grid = {
            "gas_grid_kind": "axisymmetric_rz_quadrilaterals", "gas_nodes_rz_m": grid.nodes_m,
            "gas_quads": grid.quads, "gas_cell_centres_rz_m": grid.cell_centres_m,
            "gas_cell_region": grid.cell_region, "gas_shell_radius_m": grid.shell_radius_m,
            "gas_shell_boundary_nodes": grid.shell_boundary_nodes,
            "gas_h_seam_nodes": grid.h_seam_nodes,
            "gas_cell_volume_m3": grid.volumes_m3, "gas_face_nodes": grid.faces,
            "gas_face_boundary": grid.boundary_labels, "gas_face_owner": grid.owner,
            "gas_face_neighbour": grid.neighbour, "gas_face_volume_flow_m3_s": domain.face_flow_m3_s,
            "gas_pressure_gauge_Pa": domain.pressure_gauge_Pa,
            "gas_pellet_faces": np.flatnonzero(grid.pellet_surface),
            "gas_pellet_patch_area_m2": grid.surface_patch_area_m2,
        }
        geometry = {"geometry": "axisymmetric rectangle representing a cylindrical chamber",
                    **asdict(grid.geometry), **grid.mesh_metadata(solid_faces, solid_mu_faces),
                    "inlet_flow_m3_s": domain.inlet_flow_m3_s, "outlet_flow_m3_s": domain.outlet_flow_m3_s,
                    "raw_max_cell_flow_residual_m3_s": domain.raw_cell_flow_residual_m3_s,
                    "outlet_gauge_traction_Pa": 0.0,
                    "momentum": "steady axisymmetric Navier–Stokes, Q2/Q1, no swirl"}
    else:
        gas_grid = {
            "gas_s_faces_m": radius_m * grid.faces, "gas_s_centers_m": radius_m * grid.centers,
            "gas_mu_faces": grid.mu_faces, "gas_mu_centers": grid.mu,
            "gas_radial_face_flow_m3_s": domain.radial_flux_m3_s, "gas_angular_face_flow_m3_s": domain.angular_flux_m3_s,
        }
        geometry = {"geometry": "axisymmetric spherical gas shell", "gas_radial_cells": grid.shape[0],
                    "gas_angular_cells": grid.shape[1], "outer_radius_m": float(grid.faces[-1] * radius_m),
                    "momentum": "steady incompressible viscous flow, no swirl, constant inlet properties"}
    np.savez_compressed(
        output / "coupled_fields.npz", time_s=times,
        gas_velocity_r_m_s=domain.velocity_radial_m_s, gas_velocity_z_m_s=domain.velocity_axial_m_s,
        pellet_s_faces_m=solid_faces, pellet_s_centers_m=solid_centers, pellet_mu_faces=solid_mu_faces,
        pellet_mu_centers=solid_mu, pellet_temperature_K=history.temperature_K[indices],
        gas_temperature_K=external_t, surface_heat_outward_W=np.asarray(heat_fluxes),
        **{f"gas_{scalar}_mole_fraction": external_y, f"surface_{scalar}_outward_{flux_unit}": np.asarray(species_fluxes)},
        **gas_grid, **fields,
    )
    np.savetxt(output / "coupled_balances.csv", residuals, delimiter=",", comments="",
               header=f"time_s,species_surface_outward_{flux_unit},gas_species_balance_{flux_unit},"
                      f"gas_minus_pellet_species_flux_{flux_unit},gas_surface_heat_outward_W,gas_heat_balance_W")
    transfer = {}
    if drying:
        gas = drying_model.constant_gas
        area = drying_model.total_area_m2
        density, viscosity, _, _ = bed_gas_thermal_properties(domain.reference_K, cfg.pressure_Pa)
        transfer = {
            "drying_surface_transfer": "reference-film" if one_way_drying else "resolved",
            "exterior_scalar_feedback_to_drying": not one_way_drying,
            "reference_film_reynolds": gas.reynolds,
            "reference_film_alpha": cfg.mass_transfer_alpha,
            "reference_film_heat_coefficient_W_m2_K": gas.h_area_W_K / area,
            "reference_film_mass_coefficient_m_s": gas.k_mass_m_s,
            "resolved_uniform_surface_heat_coefficient_W_m2_K": float(domain.heat.pellet_conductance.sum() / area),
            "resolved_uniform_surface_mass_coefficient_m_s": float(domain.species.pellet_conductance.sum() / area),
            "reference_film_equivalent_velocity_m_s": gas.reynolds * viscosity / (density * cfg.diameter_m),
        }
    (output / "exterior_domain.json").write_text(json.dumps({
        **geometry,
        **transfer,
        "scalar_transport": ("quasi-steady advection and diffusion with prescribed pellet surface fluxes"
                             if one_way_drying else "quasi-steady advection and diffusion coupled to the pellet"),
        "pellet_radius_m": radius_m,
        "inlet_velocity_m_s": domain.inlet_velocity_m_s, "inlet_reynolds": domain.reynolds,
        "reference_temperature_K": domain.reference_K, "absolute_pressure_Pa": cfg.pressure_Pa,
        "max_cell_flow_residual_m3_s": domain.max_cell_flow_residual_m3_s,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    if make_plots:
        plot_coupled_species(domain, solid_centers / radius_m, solid_mu, times, 100.0 * external_y,
                             pore_plot, material_plot, labels, output)
        if rectangular:
            plot_rectangular_mesh(grid, solid_faces, solid_mu_faces, output)
            plot_rectangular_velocity(domain, output)
        else:
            plot_exterior_velocity(domain, output)


def add_oxidation_arguments(parser):
    ox = parser.add_argument_group("magnetite oxidation")
    benchmarks = (*OX_DIGITIZED_DATA, *PU_DIGITIZED_DATA)
    ox.add_argument("--oxidation-case", default="all",
                    choices=("all", "kumar", "forsmo", "pu", "custom", *benchmarks),
                    help="run all, a literature series, or one test")
    ox.add_argument("--oxidation-model", choices=("grain", "scm"),
                    help="distributed grain kinetics (default) or the V6.8 sharp-interface model")
    ox.add_argument("--no-calibration", action="store_true", help="run with the specified or built-in parameters")
    ox.add_argument("--fit-cases", nargs="+", choices=benchmarks)
    ox.add_argument("--fit-end-s", type=float, help="maximum calibration time, clipped to each measured record")
    ox.add_argument("--interface-factor", type=float, help="SCM only: fixed multiplier for the Thurlby coefficient")
    ox.add_argument("--diffusivity-factor", type=float, help="fixed multiplier for effective O2 diffusivity")
    ox.add_argument("--oxygen-mole-fraction", type=float)
    ox.add_argument("--magnetite-mass-fraction", type=float, help="initial dry-basis Fe3O4 mass fraction")
    ox.add_argument("--oxidation-porosity", type=float)
    ox.add_argument("--pore-radius-um", type=float)
    ox.add_argument("--skeleton-density", type=float, help="pellet skeletal density in kg/m³")
    ox.add_argument("--oxidation-asymmetry", type=float, default=0.0,
                    help="angular amplitude of h and k_g, 0 for uniform furnace boundary")
    ox.add_argument("--oxidation-output-step-s", type=float, default=5.0)
    ox.add_argument("--kumar-front-image", type=Path,
                    help="optional publisher PNG of Kumar Fig. 4 for the 120 and 480 s front comparison")


def oxidation_case_options(config, args):
    common = {
        "radial_cells": args.radial_cells, "angular_cells": args.angular_cells,
        "duration_s": args.end_s, "max_step_s": args.max_step_s,
        "output_step_s": args.output_step_s if args.output_step_s is not None else args.oxidation_output_step_s,
        "transfer_asymmetry": args.oxidation_asymmetry,
    }
    if args.oxidation_case == "custom":
        common.update({
            "diameter_m": None if args.diameter_mm is None else args.diameter_mm*1e-3,
            "gas_temperature_K": None if args.gas_temp_c is None else args.gas_temp_c+273.15,
            "initial_temperature_K": None if args.initial_temp_c is None else args.initial_temp_c+273.15,
            "radiation_temperature_K": None if args.radiation_temp_c is None else args.radiation_temp_c+273.15,
            "pressure_Pa": args.pressure_pa, "gas_velocity_m_s": args.gas_velocity,
            "emissivity": args.emissivity, "porosity": args.oxidation_porosity,
            "pore_radius_m": None if args.pore_radius_um is None else args.pore_radius_um*1e-6,
            "skeleton_density_kg_m3": args.skeleton_density, "magnetite_mass_fraction": args.magnetite_mass_fraction,
            "oxygen_mole_fraction": args.oxygen_mole_fraction,
        })
    return replace(config, **{k:v for k,v in common.items() if v is not None})


def oxidation_cli(args):
    tests = oxidation_benchmarks()
    exterior = getattr(args, "exterior", None)
    model = args.oxidation_model or ("scm" if args.interface_factor is not None else "grain")
    if model == "grain" and args.interface_factor is not None:
        raise ValueError("--interface-factor applies to --oxidation-model scm.")
    grain = model == "grain"
    if exterior is not None and not grain:
        raise ValueError("--external-domain requires the V6.9 grain oxidation model.")
    fit_cases = args.fit_cases or (OX_GRAIN_FIT_CASES if grain else OX_SCM_FIT_CASES)
    fit_end = args.fit_end_s
    if fit_end is None:
        fit_end = OX_GRAIN_FIT_END_S if grain else OX_SCM_FIT_END_S
    suffix = "" if args.oxidation_case == "all" else "_" + args.oxidation_case
    output_prefix = "single_pellet_oxidation_v6_9" if grain else "single_pellet_oxidation_v6_8"
    if isinstance(exterior, RectangularGasOptions):
        output_prefix += "_rectangular_ns_centered"
    elif exterior is not None:
        output_prefix += "_external"
    output = args.output or (Path.cwd() / (output_prefix + suffix))
    if args.front_times_s is not None and not all(math.isfinite(t) and t >= 0.0 for t in args.front_times_s):
        raise ValueError("Front times must be finite and nonnegative.")
    custom_args = [args.diameter_mm, args.gas_temp_c, args.initial_temp_c, args.radiation_temp_c,
                   args.pressure_pa, args.gas_velocity, args.emissivity, args.oxidation_porosity,
                   args.pore_radius_um, args.skeleton_density, args.magnetite_mass_fraction, args.oxygen_mole_fraction]
    if args.oxidation_case != "custom" and any(v is not None for v in custom_args):
        raise ValueError("Changes to specimen or furnace conditions require --oxidation-case custom.")
    output.mkdir(parents=True, exist_ok=True)
    if args.oxidation_case == "all":
        cases = list(tests)
    elif args.oxidation_case in {"kumar", "forsmo", "pu"}:
        cases = [name for name in tests if name.startswith(args.oxidation_case + "-")]
    else:
        cases = [args.oxidation_case]
    if args.mesh_only:
        for name in cases:
            test = tests.get(name)
            config = oxidation_case_options(test.config if test is not None else OxidationConfig(), args)
            config.validate()
            save_rectangular_mesh_only(config.diameter_m, config.radial_cells, config.angular_cells,
                                       replace(exterior, case=name), output / name, not args.no_plots)
        return

    reference = OxidationKinetics()
    manual_scm = not grain and (args.interface_factor is not None or args.diffusivity_factor is not None)
    selected_label = "V6.9 model prediction" if grain else "V6.8 SCM prediction"
    if exterior is not None:
        selected_label = "Coupled gas–pellet prediction"
    if grain:
        initial = GrainOxidationKinetics(diffusivity_factor=(
            1.0 if args.diffusivity_factor is None else args.diffusivity_factor
        ))
        if args.no_calibration:
            selected = initial
            info = {"method": "built-in grain kinetics", "factors": asdict(selected), "fit_windows_s": {},
                    "kinetic_reference_temperature_K": OX_KINETIC_REFERENCE_K}
        else:
            print(f"Calibrating grain kinetics on {', '.join(fit_cases)}, "
                  f"with measured data through at most {fit_end:g} s.", flush=True)
            selected, info = calibrate_grain_oxidation(tests, fit_cases, fit_end, initial)
        print(f"Fast fraction {selected.fast_fraction:.4f}    "
              f"Slow activation energy {selected.slow_activation_J_mol / 1000.0:.3f} kJ/mol    "
              f"D_eff factor {selected.diffusivity_factor:.6g}", flush=True)
    elif manual_scm:
        selected = OxidationKinetics(
            1.0 if args.interface_factor is None else args.interface_factor,
            1.0 if args.diffusivity_factor is None else args.diffusivity_factor,
        )
        info = {"method": "specified multipliers", "factors": asdict(selected), "fit_windows_s": {}}
    elif args.no_calibration:
        selected = reference
        info = {"method": "bed parameters", "factors": asdict(selected), "fit_windows_s": {}}
    else:
        print(f"Calibrating interface and diffusivity factors using {', '.join(fit_cases)} "
              f"through {fit_end:g} s.", flush=True)
        selected, info = calibrate_oxidation(tests, fit_cases, fit_end)
    selected.validate()
    info["oxidation_model"] = model
    if exterior is not None:
        info["external_domain"] = asdict(exterior)
        info["kinetics_source"] = "V6.9 pellet-only calibration or built-in parameters"
    windows = info["fit_windows_s"]
    (output / "calibration.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    if not grain:
        print(f"k_mag factor {selected.interface_factor:.6g}    D_eff factor {selected.diffusivity_factor:.6g}", flush=True)

    results = {}
    rows = []
    for name in cases:
        test = tests.get(name)
        config = oxidation_case_options(test.config if test is not None else OxidationConfig(), args)
        config.validate()
        folder = output / name
        folder.mkdir(exist_ok=True)
        proposed = args.front_times_s if args.front_times_s is not None else [0, 120, 240, 480, 750, 1000]
        snapshots = sorted({float(t) for t in proposed if 0.0 <= t <= config.duration_s})
        if not snapshots:
            snapshots = [0.0, config.duration_s]
        photo_comparison = (name == "kumar-973" and args.kumar_front_image is not None
                            and config.duration_s >= 480.0 and not args.no_plots)
        times = oxidation_time_grid(config, [*snapshots, 120.0, 480.0] if photo_comparison else snapshots)
        base = simulate_oxidation(config, reference, times) if test is not None or reference == selected else None
        case_exterior = replace(exterior, case=name) if isinstance(exterior, RectangularGasOptions) else exterior
        fitted = base if selected == reference else simulate_oxidation(config, selected, times, exterior=case_exterior)
        save_oxidation_history(fitted, folder)
        make_fields = args.oxidation_case != "all" or name in {"kumar-973", "forsmo-1073"}
        save_oxidation_fronts(fitted, snapshots, folder, not args.no_plots and make_fields)
        if exterior is not None:
            save_coupled_results(fitted, fitted.exterior, folder, not args.no_plots,
                                 snapshots if args.front_times_s is not None else None)
        if not args.no_plots and make_fields:
            plot_oxidation_thermal_history(fitted, folder / "oxidation_thermal_history.png")
        if photo_comparison:
            plot_kumar_front_reference(fitted, args.kumar_front_image, folder / "oxidation_front_micrographs.png")
        if test is not None:
            rows.extend(compare_oxidation(test, name, base, fitted, windows, folder))
            results[name] = fitted
        print(f"{name:12s} X(end)={fitted.conversion[-1]:.4f} "
              f"gain(end)={fitted.mass_gain_pct[-1]:.4f}% "
              f"O2 closure={np.max(np.abs(fitted.oxygen_balance_mol)):.2e} mol", flush=True)
    if rows:
        with (output / "experimental_error_summary.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=tuple(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if results and not args.no_plots:
        plot_oxidation_comparisons(results, tests, windows, output, selected_label)
    print(f"Oxidation results written to {output.resolve()}")


OX_DIGITIZED_DATA = {
    "kumar-873": (
        """
        0.00,0.00000 25.00,0.01964 50.00,0.06631 75.00,0.12138 100.00,0.16292 125.00,0.19679 150.00,0.22397 175.00,0.25853 200.00,0.28638
        225.00,0.30951 250.00,0.32869 275.00,0.34494 300.00,0.35837 325.00,0.36920 350.00,0.37648 375.00,0.38338 400.00,0.38910 425.00,0.39460
        450.00,0.39526 475.00,0.40105 500.00,0.40511 525.00,0.41012 550.00,0.41563 575.00,0.41925 600.00,0.42313 625.00,0.42719 650.00,0.43073
        675.00,0.43359 700.00,0.43689 725.00,0.44094 750.00,0.44094 775.00,0.44694 800.00,0.44992 825.00,0.45237 850.00,0.45237 875.00,0.45780
        900.00,0.45780 925.00,0.45780 950.00,0.45964 975.00,0.46156 1000.00,0.46378 1025.00,0.46587 1050.00,0.46795 1075.00,0.46967 1100.00,0.47142
        1125.00,0.47356 1150.00,0.47502 1175.00,0.47705 1200.00,0.47883 1225.00,0.48012 1250.00,0.48230 1275.00,0.48359 1300.00,0.48514 1325.00,0.48699
        1350.00,0.48832 1375.00,0.49032 1400.00,0.49155 1425.00,0.49292 1450.00,0.49438 1475.00,0.49596 1500.00,0.49732 1525.00,0.49882 1550.00,0.50010
        1575.00,0.50160 1600.00,0.50281 1625.00,0.50412 1650.00,0.50532 1675.00,0.50671 1700.00,0.50794 1725.00,0.50894 1750.00,0.51027 1775.00,0.51156
        1800.00,0.51270 1825.00,0.51371 1850.00,0.51482 1875.00,0.51614 1900.00,0.51704 1925.00,0.51815 1950.00,0.51941 1975.00,0.52034 2000.00,0.52139
        2025.00,0.52248 2050.00,0.52340 2075.00,0.52462 2100.00,0.52541 2125.00,0.52642 2150.00,0.52771 2175.00,0.52822 2200.00,0.52957 2225.00,0.53051
        2250.00,0.53127 2275.00,0.53217 2300.00,0.53325 2325.00,0.53389 2350.00,0.53495 2375.00,0.53628 2400.00,0.53700 2425.00,0.53783 2450.00,0.53892
        2475.00,0.53950 2500.00,0.54016 2525.00,0.54139 2550.00,0.54232 2575.00,0.54292 2600.00,0.54378 2625.00,0.54476 2650.00,0.54557 2675.00,0.54610
        2700.00,0.54691 2725.00,0.54809 2750.00,0.54854 2775.00,0.54909 2800.00,0.55012 2825.00,0.55088 2850.00,0.55148 2875.00,0.55238 2900.00,0.55327
        2925.00,0.55408 2950.00,0.55440 2975.00,0.55516 3000.00,0.55600 3025.00,0.55671 3050.00,0.55740 3075.00,0.55814 3100.00,0.55865 3125.00,0.55937
        3150.00,0.56003 3175.00,0.56075 3200.00,0.56152 3225.00,0.56226 3250.00,0.56259 3275.00,0.56330 3300.00,0.56376 3325.00,0.56484 3350.00,0.56516
        3375.00,0.56590 3400.00,0.56660 3425.00,0.56706 3450.00,0.56767 3475.00,0.56831 3500.00,0.56870 3525.00,0.56941 3550.00,0.57013 3575.00,0.57055
        3600.00,0.57186
        """,
        """
        0.00,0.00000 25.00,0.00069 50.00,0.00968 75.00,0.04745 100.00,0.07396 125.00,0.11993 150.00,0.14901 175.00,0.18812 200.00,0.21711
        225.00,0.23944 250.00,0.27560 275.00,0.28950 300.00,0.31698 325.00,0.33026 350.00,0.34716 375.00,0.36156 400.00,0.37081 425.00,0.38366
        450.00,0.38812 475.00,0.39862 500.00,0.40514 525.00,0.41012 550.00,0.41563 575.00,0.41925 600.00,0.42313 625.00,0.42719 650.00,0.43073
        675.00,0.43359 700.00,0.43689 725.00,0.44094 750.00,0.44842 775.00,0.44842 800.00,0.44992 825.00,0.45237 850.00,0.46046 875.00,0.46046
        900.00,0.46046 925.00,0.46747 950.00,0.46993 975.00,0.47260 1000.00,0.47260 1025.00,0.47680 1050.00,0.47897 1075.00,0.48234 1100.00,0.48327
        1125.00,0.48513 1150.00,0.48745 1175.00,0.49009 1200.00,0.49150 1225.00,0.49150 1250.00,0.49508 1275.00,0.49683 1300.00,0.49872 1325.00,0.49872
        1350.00,0.50217 1375.00,0.50360 1400.00,0.50360 1425.00,0.50688 1450.00,0.50860 1475.00,0.51005 1500.00,0.51005 1525.00,0.51294 1550.00,0.51346
        1575.00,0.51629 1600.00,0.51706 1625.00,0.51870 1650.00,0.51942 1675.00,0.52211 1700.00,0.52271 1725.00,0.52271 1750.00,0.52518 1775.00,0.52633
        1800.00,0.52749 1825.00,0.52749 1850.00,0.53045 1875.00,0.53119 1900.00,0.53119 1925.00,0.53374 1950.00,0.53465 1975.00,0.53603 2000.00,0.53603
        2025.00,0.53818 2050.00,0.53922 2075.00,0.54057 2100.00,0.54120 2125.00,0.54234 2150.00,0.54327 2175.00,0.54327 2200.00,0.54566 2225.00,0.54649
        2250.00,0.54760 2275.00,0.54799 2300.00,0.54937 2325.00,0.55057 2350.00,0.55148 2375.00,0.55210 2400.00,0.55283 2425.00,0.55411 2450.00,0.55494
        2475.00,0.55588 2500.00,0.55654 2525.00,0.55751 2550.00,0.55851 2575.00,0.55995 2600.00,0.55995 2625.00,0.56094 2650.00,0.56185 2675.00,0.56241
        2700.00,0.56345 2725.00,0.56427 2750.00,0.56516 2775.00,0.56590 2800.00,0.56647 2825.00,0.56725 2850.00,0.56817 2875.00,0.56873 2900.00,0.56933
        2925.00,0.57070 2950.00,0.57100 2975.00,0.57146 3000.00,0.57266 3025.00,0.57287 3050.00,0.57373 3075.00,0.57404 3100.00,0.57546 3125.00,0.57611
        3150.00,0.57636 3175.00,0.57750 3200.00,0.57816 3225.00,0.57896 3250.00,0.57982 3275.00,0.58025 3300.00,0.58114 3325.00,0.58162 3350.00,0.58201
        3375.00,0.58285 3400.00,0.58365 3425.00,0.58450 3450.00,0.58476 3475.00,0.58537 3500.00,0.58620 3525.00,0.58668 3550.00,0.58774 3575.00,0.58784
        3578.30,0.58784
        """,
    ),
    "kumar-973": (
        """
        0.00,0.00000 25.00,0.03541 50.00,0.08607 75.00,0.14065 100.00,0.19481 125.00,0.24482 150.00,0.29193 175.00,0.33472 200.00,0.36778
        225.00,0.40119 250.00,0.42748 275.00,0.44743 300.00,0.46608 325.00,0.48292 350.00,0.49776 375.00,0.51087 400.00,0.52197 425.00,0.53123
        450.00,0.53827 475.00,0.54415 500.00,0.54927 525.00,0.55384 550.00,0.55822 575.00,0.56240 600.00,0.56641 625.00,0.56979 650.00,0.57310
        675.00,0.57658 700.00,0.57980 725.00,0.58292 750.00,0.58561 775.00,0.58870 800.00,0.59136 825.00,0.59415 850.00,0.59662 875.00,0.59933
        900.00,0.60170 925.00,0.60384 950.00,0.60589 975.00,0.60816 1000.00,0.61009 1025.00,0.61231 1050.00,0.61423 1075.00,0.61613 1100.00,0.61814
        1125.00,0.61989 1150.00,0.62169 1175.00,0.62352 1200.00,0.62505 1225.00,0.62704 1250.00,0.62845 1275.00,0.63020 1300.00,0.63181 1325.00,0.63342
        1350.00,0.63471 1375.00,0.63653 1400.00,0.63786 1425.00,0.63934 1450.00,0.64078 1475.00,0.64207 1500.00,0.64317 1525.00,0.64490 1550.00,0.64600
        1575.00,0.64718 1600.00,0.64832 1625.00,0.64968 1650.00,0.65086 1675.00,0.65208 1700.00,0.65308 1725.00,0.65440 1750.00,0.65552 1775.00,0.65640
        1800.00,0.65785 1825.00,0.65870 1850.00,0.65968 1875.00,0.66068 1900.00,0.66151 1925.00,0.66291 1950.00,0.66390 1975.00,0.66464 2000.00,0.66556
        2025.00,0.66656 2050.00,0.66734 2075.00,0.66828 2100.00,0.66932 2125.00,0.67033 2150.00,0.67111 2175.00,0.67228 2200.00,0.67268 2225.00,0.67371
        2250.00,0.67486 2275.00,0.67571 2300.00,0.67613 2325.00,0.67717 2350.00,0.67820 2375.00,0.67888 2400.00,0.67956 2425.00,0.68046 2450.00,0.68116
        2475.00,0.68173 2500.00,0.68256 2525.00,0.68342 2550.00,0.68433 2575.00,0.68484 2600.00,0.68556 2625.00,0.68655 2650.00,0.68729 2675.00,0.68757
        2700.00,0.68838 2725.00,0.68905 2750.00,0.68994 2775.00,0.69065 2800.00,0.69091 2825.00,0.69171 2850.00,0.69256 2875.00,0.69296 2900.00,0.69346
        2925.00,0.69416 2950.00,0.69496 2975.00,0.69561 3000.00,0.69599 3025.00,0.69662 3050.00,0.69703 3075.00,0.69782 3100.00,0.69852 3125.00,0.69913
        3150.00,0.69938 3175.00,0.70019 3200.00,0.70058 3225.00,0.70109 3250.00,0.70154 3275.00,0.70202 3300.00,0.70284 3325.00,0.70347 3350.00,0.70410
        3375.00,0.70441 3400.00,0.70475 3425.00,0.70538 3450.00,0.70607 3475.00,0.70641 3500.00,0.70689 3525.00,0.70708 3550.00,0.70781 3575.00,0.70863
        3600.00,0.70951
        """,
        """
        0.00,0.00000 25.00,0.00370 50.00,0.03192 75.00,0.07831 100.00,0.12615 125.00,0.18379 150.00,0.24489 175.00,0.29468 200.00,0.34777
        225.00,0.39837 250.00,0.43016 275.00,0.48144 300.00,0.51827 325.00,0.56419 350.00,0.58974 375.00,0.60882 400.00,0.63478 425.00,0.65060
        450.00,0.66248 475.00,0.67994 500.00,0.69144 525.00,0.70329 550.00,0.70867 575.00,0.72050 600.00,0.72989 625.00,0.73264 650.00,0.73784
        675.00,0.74070 700.00,0.74691 725.00,0.74982 750.00,0.75521 775.00,0.75781 800.00,0.76107 825.00,0.76301 850.00,0.76763 875.00,0.77016
        900.00,0.77431 925.00,0.77594 950.00,0.77859 975.00,0.78109 1000.00,0.78462 1025.00,0.78618 1050.00,0.78727 1075.00,0.78998 1100.00,0.79231
        1125.00,0.79456 1150.00,0.79576 1175.00,0.79825 1200.00,0.80035 1225.00,0.80317 1250.00,0.80378 1275.00,0.80574 1300.00,0.80703 1325.00,0.80932
        1350.00,0.81056 1375.00,0.81169 1400.00,0.81414 1425.00,0.81518 1450.00,0.81696 1475.00,0.81774 1500.00,0.82075 1525.00,0.82132 1550.00,0.82257
        1575.00,0.82404 1600.00,0.82535 1625.00,0.82679 1650.00,0.82738 1675.00,0.82941 1700.00,0.83022 1725.00,0.83197 1750.00,0.83270 1775.00,0.83378
        1800.00,0.83517 1825.00,0.83668 1850.00,0.83729 1875.00,0.83793 1900.00,0.83965 1925.00,0.84047 1950.00,0.84135 1975.00,0.84252 2000.00,0.84382
        2025.00,0.84447 2050.00,0.84509 2075.00,0.84625 2100.00,0.84712 2125.00,0.84821 2150.00,0.84884 2175.00,0.85007 2200.00,0.85092 2225.00,0.85202
        2250.00,0.85234 2275.00,0.85364 2300.00,0.85459 2325.00,0.85492 2350.00,0.85588 2375.00,0.85674 2400.00,0.85820 2425.00,0.85820 2450.00,0.85908
        2475.00,0.86000 2500.00,0.86112 2525.00,0.86142 2550.00,0.86192 2575.00,0.86334 2600.00,0.86346 2625.00,0.86425 2650.00,0.86503 2675.00,0.86585
        2700.00,0.86649 2725.00,0.86680 2750.00,0.86807 2775.00,0.86859 2800.00,0.86918 2825.00,0.86973 2850.00,0.87080 2875.00,0.87113 2900.00,0.87199
        2925.00,0.87237 2950.00,0.87271 2975.00,0.87379 3000.00,0.87419 3025.00,0.87499 3050.00,0.87541 3075.00,0.87664 3100.00,0.87664 3125.00,0.87713
        3150.00,0.87778 3175.00,0.87795 3200.00,0.87887 3225.00,0.87917 3250.00,0.88007 3275.00,0.88043 3300.00,0.88093 3325.00,0.88129 3350.00,0.88140
        3375.00,0.88255 3400.00,0.88270 3425.00,0.88355 3450.00,0.88390 3475.00,0.88444 3500.00,0.88500 3525.00,0.88576 3550.00,0.88598 3575.00,0.88607
        3600.00,0.88607
        """,
    ),
    "kumar-1073": (
        """
        0.00,0.00000 25.00,0.04917 50.00,0.10415 75.00,0.15793 100.00,0.22040 125.00,0.29636 150.00,0.36954 175.00,0.42868 200.00,0.45918
        225.00,0.46574 250.00,0.48929 275.00,0.51277 300.00,0.53495 325.00,0.55437 350.00,0.57294 375.00,0.59065 400.00,0.60688 425.00,0.62140
        450.00,0.63430 475.00,0.64641 500.00,0.65723 525.00,0.66682 550.00,0.67543 575.00,0.68274 600.00,0.68832 625.00,0.69273 650.00,0.69660
        675.00,0.70014 700.00,0.70350 725.00,0.70669 750.00,0.70947 775.00,0.71248 800.00,0.71521 825.00,0.71772 850.00,0.72048 875.00,0.72290
        900.00,0.72505 925.00,0.72731 950.00,0.72962 975.00,0.73166 1000.00,0.73363 1025.00,0.73569 1050.00,0.73750 1075.00,0.73915 1100.00,0.74115
        1125.00,0.74266 1150.00,0.74441 1175.00,0.74598 1200.00,0.74750 1225.00,0.74906 1250.00,0.75056 1275.00,0.75185 1300.00,0.75343 1325.00,0.75495
        1350.00,0.75596 1375.00,0.75745 1400.00,0.75874 1425.00,0.76019 1450.00,0.76111 1475.00,0.76259 1500.00,0.76359 1525.00,0.76475 1550.00,0.76611
        1575.00,0.76699 1600.00,0.76833 1625.00,0.76937 1650.00,0.77033 1675.00,0.77184 1700.00,0.77226 1725.00,0.77364 1750.00,0.77469 1775.00,0.77543
        1800.00,0.77644 1825.00,0.77770 1850.00,0.77857 1875.00,0.77938 1900.00,0.78046 1925.00,0.78116 1950.00,0.78202 1975.00,0.78293 2000.00,0.78383
        2025.00,0.78448 2050.00,0.78546 2075.00,0.78619 2100.00,0.78706 2125.00,0.78778 2150.00,0.78844 2175.00,0.78927 2200.00,0.78991 2225.00,0.79063
        2250.00,0.79137 2275.00,0.79215 2300.00,0.79265 2325.00,0.79338 2350.00,0.79408 2375.00,0.79494 2400.00,0.79568 2425.00,0.79631 2450.00,0.79721
        2475.00,0.79745 2500.00,0.79806 2525.00,0.79890 2550.00,0.79948 2575.00,0.80005 2600.00,0.80074 2625.00,0.80135 2650.00,0.80182 2675.00,0.80255
        2700.00,0.80317 2725.00,0.80373 2750.00,0.80414 2775.00,0.80484 2800.00,0.80561 2825.00,0.80585 2850.00,0.80632 2875.00,0.80686 2900.00,0.80755
        2925.00,0.80822 2950.00,0.80899 2975.00,0.80919 3000.00,0.80934 3025.00,0.81008 3050.00,0.81085 3075.00,0.81153 3100.00,0.81184 3125.00,0.81232
        3150.00,0.81259 3175.00,0.81333 3200.00,0.81373 3225.00,0.81430 3250.00,0.81456 3275.00,0.81509 3300.00,0.81574 3325.00,0.81599 3350.00,0.81665
        3375.00,0.81729 3400.00,0.81765 3425.00,0.81781 3450.00,0.81823 3475.00,0.81872 3500.00,0.81934 3525.00,0.81968 3550.00,0.82029 3575.00,0.82084
        3600.00,0.82084
        """,
        """
        0.00,0.00000 25.00,0.04745 50.00,0.11547 75.00,0.19291 100.00,0.26452 125.00,0.32574 150.00,0.38978 175.00,0.45242 200.00,0.50234
        225.00,0.54720 250.00,0.57311 275.00,0.61683 300.00,0.64445 325.00,0.67126 350.00,0.71108 375.00,0.73654 400.00,0.76205 425.00,0.79651
        450.00,0.80943 475.00,0.82858 500.00,0.85207 525.00,0.87224 550.00,0.88849 575.00,0.90075 600.00,0.91599 625.00,0.93074 650.00,0.94124
        675.00,0.95347 700.00,0.95856 725.00,0.96841 750.00,0.97485 775.00,0.97894 800.00,0.98153 825.00,0.98234 850.00,0.98289 875.00,0.98402
        900.00,0.98485 925.00,0.98542 950.00,0.98630 975.00,0.98662 1000.00,0.98728 1025.00,0.98787 1050.00,0.98787 1075.00,0.98821 1100.00,0.98875
        1125.00,0.98910 1150.00,0.98941 1175.00,0.98991 1200.00,0.99065 1225.00,0.99065 1250.00,0.99089 1275.00,0.99101 1300.00,0.99149 1325.00,0.99149
        1350.00,0.99152 1375.00,0.99175 1400.00,0.99216 1425.00,0.99235 1450.00,0.99250 1475.00,0.99319 1500.00,0.99319 1525.00,0.99319 1550.00,0.99343
        1575.00,0.99366 1600.00,0.99366 1625.00,0.99366 1650.00,0.99406 1675.00,0.99406 1700.00,0.99406 1725.00,0.99423 1750.00,0.99435 1775.00,0.99447
        1800.00,0.99476 1825.00,0.99486 1850.00,0.99514 1875.00,0.99531 1900.00,0.99549 1925.00,0.99557 1950.00,0.99564 1975.00,0.99627 2000.00,0.99627
        2025.00,0.99627 2050.00,0.99667 2075.00,0.99667 2100.00,0.99667 2125.00,0.99667 2150.00,0.99667 2175.00,0.99667 2200.00,0.99676 2225.00,0.99702
        2250.00,0.99702 2275.00,0.99702 2300.00,0.99702 2325.00,0.99749 2350.00,0.99749 2375.00,0.99749 2400.00,0.99749 2425.00,0.99749 2450.00,0.99749
        2475.00,0.99749 2500.00,0.99777 2525.00,0.99777 2550.00,0.99780 2575.00,0.99780 2600.00,0.99780 2625.00,0.99780 2650.00,0.99780 2675.00,0.99780
        2700.00,0.99780 2725.00,0.99826 2750.00,0.99826 2775.00,0.99826 2800.00,0.99826 2825.00,0.99826 2850.00,0.99826 2875.00,0.99826 2900.00,0.99902
        2925.00,0.99902 2950.00,0.99902 2975.00,0.99902 3000.00,0.99902 3025.00,0.99902 3050.00,0.99902 3075.00,0.99902 3100.00,0.99902 3125.00,0.99902
        3150.00,0.99902 3175.00,0.99902 3200.00,0.99902 3225.00,0.99902 3250.00,0.99902 3275.00,0.99911 3300.00,0.99912 3325.00,0.99912 3350.00,0.99912
        3375.00,0.99920 3400.00,0.99920 3425.00,0.99928 3450.00,0.99928 3475.00,0.99934 3500.00,0.99959 3525.00,0.99959 3550.00,0.99959 3575.00,0.99959
        3600.00,1.00000
        """,
    ),
    "kumar-015": (
        """
        0.00,0.00000 25.00,0.02396 50.00,0.05093 75.00,0.08659 100.00,0.13138 125.00,0.15925 150.00,0.17659 175.00,0.20560 200.00,0.22521
        225.00,0.26362 250.00,0.28522 275.00,0.29596 300.00,0.31222 325.00,0.32361 350.00,0.33722 375.00,0.35085 400.00,0.36062 425.00,0.37092
        450.00,0.37942 475.00,0.38810 500.00,0.39400 525.00,0.39933 550.00,0.40413 575.00,0.40792 600.00,0.41187 625.00,0.41570 650.00,0.41918
        675.00,0.42235 700.00,0.42551 725.00,0.42842 750.00,0.43119 775.00,0.43419 800.00,0.43665 825.00,0.43952 850.00,0.44148 875.00,0.44374
        900.00,0.44374 925.00,0.44454 950.00,0.45107 975.00,0.45107 1000.00,0.45229 1025.00,0.45498 1050.00,0.45675 1075.00,0.45872 1100.00,0.46147
        1125.00,0.46367 1150.00,0.46476 1175.00,0.46866 1200.00,0.46885 1225.00,0.47078 1250.00,0.47256 1275.00,0.47580 1300.00,0.47627 1325.00,0.47850
        1350.00,0.48037 1375.00,0.48151 1400.00,0.48324 1425.00,0.48497 1450.00,0.48641 1475.00,0.48806 1500.00,0.48966 1525.00,0.49115 1550.00,0.49263
        1575.00,0.49389 1600.00,0.49502 1625.00,0.49661 1650.00,0.49798 1675.00,0.49893 1700.00,0.50031 1725.00,0.50162 1750.00,0.50294 1775.00,0.50390
        1800.00,0.50547 1825.00,0.50620 1850.00,0.50741 1875.00,0.50856 1900.00,0.50980 1918.89,0.51071
        """,
        """
        0.00,0.00000 25.00,0.00430 50.00,0.01691 75.00,0.03738 100.00,0.06530 125.00,0.09687 150.00,0.12041 175.00,0.14733 200.00,0.16805
        225.00,0.19478 250.00,0.22896 275.00,0.25134 300.00,0.27097 325.00,0.28261 350.00,0.29975 375.00,0.31514 400.00,0.32681 425.00,0.33984
        450.00,0.35260 475.00,0.35717 500.00,0.36521 525.00,0.37477 550.00,0.37860 575.00,0.38660 600.00,0.39053 625.00,0.39592 650.00,0.40329
        675.00,0.40527 700.00,0.41727 725.00,0.41727 750.00,0.41757 775.00,0.42125 800.00,0.42924 825.00,0.42924 850.00,0.43880 875.00,0.43880
        900.00,0.44199 925.00,0.44454 950.00,0.45003 975.00,0.45003 1000.00,0.45229 1025.00,0.45498 1050.00,0.45675 1075.00,0.45872 1100.00,0.46147
        1125.00,0.46367 1150.00,0.46476 1175.00,0.46866 1200.00,0.46885 1225.00,0.47078 1250.00,0.47256 1275.00,0.47580 1300.00,0.47627 1325.00,0.47850
        1350.00,0.48037 1375.00,0.48151 1400.00,0.48324 1425.00,0.48497 1450.00,0.48641 1475.00,0.48806 1500.00,0.48966 1525.00,0.49115 1550.00,0.49263
        1575.00,0.49389 1600.00,0.49502 1625.00,0.49661 1650.00,0.49798 1675.00,0.49893 1700.00,0.50031 1725.00,0.50162 1750.00,0.50294 1775.00,0.50390
        1800.00,0.50547 1825.00,0.50620 1850.00,0.50741 1875.00,0.50856 1900.00,0.50980 1918.89,0.51071
        """,
    ),
    "kumar-030": (
        """
        0.00,0.00000 25.00,0.03957 50.00,0.07990 75.00,0.12084 100.00,0.16227 125.00,0.20376 150.00,0.25049 175.00,0.28858 200.00,0.31864
        225.00,0.34380 250.00,0.35869 275.00,0.36956 300.00,0.37420 325.00,0.38324 350.00,0.39444 375.00,0.40232 400.00,0.40773 425.00,0.40812
        450.00,0.41271 475.00,0.41703 500.00,0.42087 525.00,0.42436 550.00,0.42808 575.00,0.43163 600.00,0.43502 625.00,0.43818 650.00,0.44084
        675.00,0.44347 700.00,0.44661 725.00,0.44960 750.00,0.45153 775.00,0.45436 800.00,0.45680 825.00,0.45888 850.00,0.46127 875.00,0.46347
        900.00,0.46553 925.00,0.46784 950.00,0.47022 975.00,0.47213 1000.00,0.47401 1025.00,0.47631 1050.00,0.47792 1075.00,0.48020 1100.00,0.48208
        1125.00,0.48311 1150.00,0.48548 1175.00,0.48713 1200.00,0.48891 1225.00,0.49064 1250.00,0.49211 1275.00,0.49322 1300.00,0.49489 1325.00,0.49698
        1350.00,0.49736 1375.00,0.49934 1400.00,0.50123 1425.00,0.50199 1450.00,0.50339 1475.00,0.50526 1500.00,0.50633 1525.00,0.50736 1550.00,0.50897
        1575.00,0.51002 1600.00,0.51147 1625.00,0.51189 1650.00,0.51401 1675.00,0.51569 1700.00,0.51659 1725.00,0.51798 1750.00,0.51903 1775.00,0.51950
        1800.00,0.52108 1825.00,0.52284 1850.00,0.52309 1875.00,0.52425 1900.00,0.52551 1918.89,0.52651
        """,
        """
        0.00,0.00000 25.00,0.00072 50.00,0.00519 75.00,0.03645 100.00,0.09368 125.00,0.14226 150.00,0.18841 175.00,0.22758 200.00,0.26225
        225.00,0.28771 250.00,0.32381 275.00,0.33701 300.00,0.36791 325.00,0.38203 350.00,0.39445 375.00,0.40232 400.00,0.41158 425.00,0.42177
        450.00,0.43041 475.00,0.43435 500.00,0.44152 525.00,0.44632 550.00,0.45111 575.00,0.45774 600.00,0.45922 625.00,0.46250 650.00,0.46622
        675.00,0.46978 700.00,0.47369 725.00,0.47695 750.00,0.47946 775.00,0.48036 800.00,0.48488 825.00,0.48732 850.00,0.48975 875.00,0.49138
        900.00,0.49464 925.00,0.49663 950.00,0.50040 975.00,0.50119 1000.00,0.50303 1025.00,0.50514 1050.00,0.50764 1075.00,0.50910 1100.00,0.51067
        1125.00,0.51305 1150.00,0.51453 1175.00,0.51641 1200.00,0.51726 1225.00,0.51982 1250.00,0.52167 1275.00,0.52352 1300.00,0.52480 1325.00,0.52606
        1350.00,0.52804 1375.00,0.52954 1400.00,0.53077 1425.00,0.53158 1450.00,0.53412 1475.00,0.53468 1500.00,0.53617 1525.00,0.53738 1550.00,0.53957
        1575.00,0.54010 1600.00,0.54067 1625.00,0.54254 1650.00,0.54394 1675.00,0.54532 1700.00,0.54576 1725.00,0.54752 1750.00,0.54845 1775.00,0.55028
        1800.00,0.55069 1825.00,0.55163 1850.00,0.55313 1875.00,0.55349 1900.00,0.55501 1918.89,0.55584
        """,
    ),
    "kumar-100": (
        """
        0.00,0.00000 25.00,0.04035 50.00,0.08883 75.00,0.14016 100.00,0.19235 125.00,0.24679 150.00,0.30217 175.00,0.34445 200.00,0.37397
        225.00,0.39506 250.00,0.41031 275.00,0.42210 300.00,0.43186 325.00,0.43984 350.00,0.44665 375.00,0.45257 400.00,0.45824 425.00,0.46299
        450.00,0.46779 475.00,0.47231 500.00,0.47628 525.00,0.48021 550.00,0.48382 575.00,0.48753 600.00,0.49070 625.00,0.49390 650.00,0.49686
        675.00,0.49980 700.00,0.50266 725.00,0.50550 750.00,0.50796 775.00,0.51065 800.00,0.51344 825.00,0.51577 850.00,0.51810 875.00,0.52045
        900.00,0.52269 925.00,0.52502 950.00,0.52723 975.00,0.52921 1000.00,0.53130 1025.00,0.53343 1050.00,0.53505 1075.00,0.53717 1100.00,0.53909
        1125.00,0.54083 1150.00,0.54250 1175.00,0.54452 1200.00,0.54610 1225.00,0.54791 1250.00,0.54951 1275.00,0.55097 1300.00,0.55250 1325.00,0.55404
        1350.00,0.55575 1375.00,0.55706 1400.00,0.55853 1425.00,0.55996 1450.00,0.56155 1475.00,0.56285 1500.00,0.56421 1525.00,0.56564 1550.00,0.56726
        1575.00,0.56815 1600.00,0.56975 1625.00,0.57082 1650.00,0.57217 1675.00,0.57376 1700.00,0.57468 1725.00,0.57597 1750.00,0.57702 1775.00,0.57844
        1800.00,0.57927 1825.00,0.58062 1850.00,0.58203 1875.00,0.58258 1900.00,0.58419 1918.89,0.58500
        """,
        """
        0.00,0.00000 25.00,0.00601 50.00,0.01045 75.00,0.04484 100.00,0.12249 125.00,0.20886 150.00,0.31755 175.00,0.42221 200.00,0.48216
        225.00,0.52523 250.00,0.54625 275.00,0.55932 300.00,0.56646 325.00,0.57022 350.00,0.57689 375.00,0.57989 400.00,0.58492 425.00,0.58665
        450.00,0.58930 475.00,0.59104 500.00,0.59494 525.00,0.59662 550.00,0.59820 575.00,0.60025 600.00,0.60246 625.00,0.60440 650.00,0.60677
        675.00,0.60806 700.00,0.60955 725.00,0.61244 750.00,0.61295 775.00,0.61482 800.00,0.61597 825.00,0.61815 850.00,0.61913 875.00,0.61939
        900.00,0.62202 925.00,0.62377 950.00,0.62482 975.00,0.62598 1000.00,0.62770 1025.00,0.62913 1050.00,0.63055 1075.00,0.63157 1100.00,0.63281
        1125.00,0.63395 1150.00,0.63469 1175.00,0.63616 1200.00,0.63711 1225.00,0.63910 1250.00,0.63946 1275.00,0.64064 1300.00,0.64175 1325.00,0.64304
        1350.00,0.64379 1375.00,0.64441 1400.00,0.64595 1425.00,0.64674 1450.00,0.64755 1475.00,0.64804 1500.00,0.65012 1525.00,0.65039 1550.00,0.65083
        1575.00,0.65210 1600.00,0.65284 1625.00,0.65378 1650.00,0.65442 1675.00,0.65556 1700.00,0.65653 1725.00,0.65755 1750.00,0.65790 1775.00,0.65856
        1800.00,0.65964 1825.00,0.65989 1850.00,0.66110 1875.00,0.66168 1900.00,0.66343 1918.89,0.66343
        """,
    ),
    "forsmo-1073": (
        """
        0.00,0.00000 21.76,0.15248 37.22,0.27723 52.68,0.39505 68.14,0.51287 83.60,0.63069 99.06,0.74851 114.53,0.85941 132.20,0.98416
        152.08,1.10198 171.96,1.21287 198.46,1.33069 224.97,1.47624 253.68,1.58020 282.40,1.70495 315.53,1.81584 350.87,1.93366 386.21,2.03069
        421.55,2.12079 456.89,2.20396 492.23,2.27327 529.78,2.33564 565.12,2.39109 600.46,2.44653 635.80,2.48119 671.15,2.51584 706.49,2.53663
        741.83,2.55050 779.38,2.56436 812.51,2.57129 850.06,2.58515 885.40,2.60594 920.74,2.61287 956.08,2.61980 991.42,2.63366 1026.76,2.63366
        1064.31,2.64059 1099.65,2.65446 1132.79,2.66139
        """,
        """
        0.00,0.00000 15.00,0.05104 30.00,0.16634 45.00,0.26555 60.00,0.36216 75.00,0.45050 90.00,0.54582 105.00,0.60878 120.00,0.71459
        135.00,0.81018 150.00,0.90890 165.00,1.00936 180.00,1.09101 195.00,1.16525 210.00,1.25540 225.00,1.34810 240.00,1.41657 255.00,1.49300
        270.00,1.57727 285.00,1.63494 300.00,1.70627 315.00,1.76226 330.00,1.82893 345.00,1.88836 360.00,1.93939 375.00,1.99842 390.00,2.02810
        405.00,2.07734 420.00,2.11837 435.00,2.15982 450.00,2.20611 465.00,2.22928 480.00,2.26962 495.00,2.29208 510.00,2.31983 525.00,2.34621
        540.00,2.36650 555.00,2.39355 570.00,2.41478 585.00,2.46089 600.00,2.48119 615.00,2.48204 630.00,2.48925 645.00,2.50301 660.00,2.51920
        675.00,2.53297 690.00,2.54774 705.00,2.56002 720.00,2.57059 735.00,2.58157 750.00,2.58855 765.00,2.59711 780.00,2.62673 795.00,2.62673
        810.00,2.63706 825.00,2.64181 840.00,2.65228 855.00,2.66083 870.00,2.66462 885.00,2.67580 900.00,2.68218 915.00,2.68888 930.00,2.69426
        945.00,2.70384 960.00,2.70774 975.00,2.71520 990.00,2.72137 1005.00,2.72522 1020.00,2.73262 1035.00,2.73761 1050.00,2.74202 1065.00,2.74775
        1080.00,2.75404 1095.00,2.75927 1110.00,2.76481 1125.00,2.76782 1140.00,2.77190 1155.00,2.77869 1170.00,2.78170 1185.00,2.78586 1200.00,2.79157
        1215.00,2.79376 1230.00,2.79887 1245.00,2.80322 1260.00,2.80625 1275.00,2.81049 1290.00,2.81453 1305.00,2.81829 1320.00,2.82142 1335.00,2.82592
        1350.00,2.83090 1365.00,2.83218 1380.00,2.83474 1395.00,2.83917 1410.00,2.84125 1425.00,2.84463 1440.00,2.84920 1455.00,2.85188 1470.00,2.85429
        1485.00,2.85695
        """,
    ),
    "forsmo-1473": (
        """
        0.00,0.00000 15.13,0.12475 26.17,0.22871 39.43,0.35347 48.26,0.47129 61.52,0.58911 76.98,0.70000 92.44,0.83168 107.90,0.96337
        129.99,1.10198 149.87,1.25446 174.16,1.40000 200.67,1.55248 227.18,1.68416 253.68,1.82277 284.60,1.95446 315.53,2.07228 348.66,2.20396
        386.21,2.33564 425.97,2.46040 465.73,2.57129 505.49,2.68218 545.24,2.78614 585.00,2.87624 624.76,2.95248 664.52,3.01485 704.28,3.07030
        744.04,3.12574 783.79,3.17426 823.55,3.20198 863.31,3.23663 903.07,3.26436 942.83,3.28515 982.59,3.29208 1024.55,3.29208 1062.10,3.29208
        1104.07,3.29208 1143.83,3.29208 1183.59,3.29208 1223.35,3.29208 1263.11,3.29208 1302.86,3.29208 1342.62,3.29208 1382.38,3.29208 1422.14,3.29208
        1457.48,3.29208
        """,
        """
        0.00,0.00000 15.00,0.16750 30.00,0.33675 45.00,0.46955 60.00,0.65149 75.00,0.80396 90.00,0.92928 105.00,1.08723 120.00,1.21971
        135.00,1.32631 150.00,1.43239 165.00,1.53847 180.00,1.64455 195.00,1.75063 210.00,1.85671 225.00,1.96279 240.00,2.05840 255.00,2.13829
        270.00,2.21710 285.00,2.28124 300.00,2.35232 315.00,2.41908 330.00,2.47034 345.00,2.51799 360.00,2.57019 375.00,2.61859 390.00,2.66143
        405.00,2.71114 420.00,2.74385 435.00,2.78200 450.00,2.82128 465.00,2.84874 480.00,2.87860 495.00,2.90562 510.00,2.93598 525.00,2.95994
        540.00,2.98519 555.00,3.00864 570.00,3.02922 585.00,3.04885 600.00,3.06704 615.00,3.08414 630.00,3.10007 645.00,3.11361 660.00,3.12895
        675.00,3.13872 690.00,3.14781 705.00,3.15839 720.00,3.16975 735.00,3.18354 750.00,3.18812 765.00,3.18812 780.00,3.19611 795.00,3.20099
        810.00,3.20841 825.00,3.21416 840.00,3.21626 855.00,3.22518 870.00,3.22518 885.00,3.22715 900.00,3.23663 915.00,3.24599 930.00,3.26537
        945.00,3.26851 960.00,3.27142 975.00,3.27260 990.00,3.27377 1005.00,3.27495 1020.00,3.27613 1035.00,3.27730 1050.00,3.27848 1065.00,3.27966
        1080.00,3.28083 1095.00,3.28178 1110.00,3.28211 1125.00,3.28245 1140.00,3.28279 1155.00,3.28312 1170.00,3.28346 1185.00,3.28379 1200.00,3.28413
        1215.00,3.28447 1230.00,3.28480 1245.00,3.28514 1260.00,3.28515 1275.00,3.28515 1290.00,3.28515 1305.00,3.28515 1320.00,3.28515 1335.00,3.28515
        1350.00,3.28515 1365.00,3.28515 1380.00,3.28515 1395.00,3.28515 1410.00,3.28515 1425.00,3.28515 1440.00,3.28515 1455.00,3.28515 1470.00,3.28515
        1485.00,3.28515
        """,
    ),
}


PU_DIGITIZED_DATA = {
    "pu-873": (
        873.0, 0.20, 6, "a",
        """
        60.0000,0.159689922 120.0000,0.229457364 180.0000,0.281395349 240.0000,0.318604651 300.0000,0.349612403 360.0000,0.389922481 420.0000,0.416279070
        480.0000,0.429457364 540.0000,0.459689922 600.0000,0.479844961 660.0000,0.489922481 720.0000,0.500000000 780.0000,0.517054264 840.0000,0.518604651
        """,
        """
        0.0000,0.000000000 32.4000,0.068217054 34.5000,0.071317829 36.6000,0.072868217 42.9000,0.081395349 45.0000,0.082945736 72.3000,0.113953488
        74.4000,0.114728682 76.5000,0.116279070 78.6000,0.119379845 80.7000,0.120930233 82.8000,0.122480620 89.1000,0.129457364 95.4000,0.136434109
        97.5000,0.136434109 99.6000,0.137984496 101.7000,0.139534884 103.8000,0.141860465 105.9000,0.143410853 129.0000,0.162015504 135.3000,0.168217054
        137.4000,0.168217054 145.8000,0.175193798 147.9000,0.176744186 150.0000,0.178294574 152.1000,0.179844961 154.2000,0.180620155 162.6000,0.186821705
        168.9000,0.192248062 194.1000,0.209302326 196.2000,0.210852713 198.3000,0.211627907 200.4000,0.213178295 202.5000,0.213953488 204.6000,0.215503876
        210.9000,0.219379845 219.3000,0.224806202 221.4000,0.226356589 223.5000,0.227131783 225.6000,0.227906977 227.7000,0.230232558 250.8000,0.243410853
        252.9000,0.244961240 261.3000,0.250387597 269.7000,0.255038760 271.8000,0.255813953 273.9000,0.257364341 276.0000,0.258139535 278.1000,0.258914729
        280.2000,0.259689922 286.5000,0.263565891 311.7000,0.277519380 320.1000,0.281395349 322.2000,0.282170543 324.3000,0.283720930 326.4000,0.284496124
        328.5000,0.285271318 336.9000,0.290697674 345.3000,0.294573643 347.4000,0.295348837 349.5000,0.296124031 370.5000,0.306976744 372.6000,0.306976744
        374.7000,0.308527132 376.8000,0.309302326 378.9000,0.310077519 381.0000,0.310852713 389.4000,0.315503876 397.8000,0.319379845 399.9000,0.320155039
        402.0000,0.320930233 404.1000,0.321705426 406.2000,0.322480620 429.3000,0.333333333 431.4000,0.334108527 439.8000,0.337984496 441.9000,0.337984496
        448.2000,0.341860465 450.3000,0.342635659 452.4000,0.343410853 454.5000,0.344186047 456.6000,0.344961240 458.7000,0.345736434 465.0000,0.348837209
        467.1000,0.348837209 492.3000,0.359689922 494.4000,0.360465116 502.8000,0.364341085 504.9000,0.365116279 507.0000,0.365891473 509.1000,0.366666667
        511.2000,0.367441860 519.6000,0.371317829 528.0000,0.374418605 530.1000,0.375193798 553.2000,0.384496124 555.3000,0.384496124 557.4000,0.385271318
        559.5000,0.386046512 561.6000,0.386821705 570.0000,0.389922481 572.1000,0.390697674 578.4000,0.393023256 580.5000,0.393798450 582.6000,0.395348837
        584.7000,0.395348837 586.8000,0.396899225 588.9000,0.396899225 609.9000,0.404651163 612.0000,0.405426357 614.1000,0.406201550 622.5000,0.409302326
        630.9000,0.413178295 633.0000,0.413178295 635.1000,0.413953488 637.2000,0.413953488 639.3000,0.415503876 641.4000,0.414728682 649.8000,0.418604651
        675.0000,0.427906977 683.4000,0.431007752 685.5000,0.431007752 687.6000,0.432558140 689.7000,0.433333333 691.8000,0.434108527 693.9000,0.434883721
        702.3000,0.437984496 710.7000,0.440310078 735.9000,0.448837209 738.0000,0.448837209 740.1000,0.449612403 742.2000,0.450387597 744.3000,0.451162791
        746.4000,0.451937984 754.8000,0.455038760 763.2000,0.457364341 765.3000,0.457364341 767.4000,0.458139535 769.5000,0.458914729 790.5000,0.465891473
        792.6000,0.466666667 794.7000,0.467441860 796.8000,0.468217054 798.9000,0.468217054 807.3000,0.472093023 815.7000,0.473643411 817.8000,0.474418605
        819.9000,0.474418605 822.0000,0.475193798 824.1000,0.475968992 826.2000,0.476744186 840.0000,0.480757694
        """,
    ),
    "pu-973": (
        973.0, 0.20, 6, "a",
        """
        60.0000,0.205426357 120.0000,0.274418605 180.0000,0.340310078 240.0000,0.400000000 300.0000,0.451162791 360.0000,0.490697674 420.0000,0.524031008
        480.0000,0.550387597 540.0000,0.579844961 600.0000,0.610852713 660.0000,0.631007752 720.0000,0.651162791 780.0000,0.660465116 840.0000,0.670542636
        """,
        """
        0.0000,0.000000000 7.2000,0.038759690 9.3000,0.044961240 11.4000,0.052713178 13.5000,0.062015504 15.6000,0.067441860 17.7000,0.072868217
        19.8000,0.078294574 21.9000,0.082945736 24.0000,0.087596899 26.1000,0.092248062 28.2000,0.096899225 30.3000,0.101550388 32.4000,0.107751938
        34.5000,0.112403101 36.6000,0.116279070 38.7000,0.119379845 40.8000,0.123255814 42.9000,0.127131783 45.0000,0.131007752 47.1000,0.134883721
        49.2000,0.137984496 70.2000,0.172093023 72.3000,0.176744186 74.4000,0.179844961 76.5000,0.182945736 78.6000,0.184496124 80.7000,0.187596899
        82.8000,0.190697674 84.9000,0.193798450 87.0000,0.196899225 89.1000,0.199224806 91.2000,0.203100775 93.3000,0.206201550 95.4000,0.209302326
        97.5000,0.211627907 99.6000,0.213953488 101.7000,0.217054264 103.8000,0.218604651 105.9000,0.221705426 108.0000,0.224806202 110.1000,0.227131783
        129.0000,0.248062016 131.1000,0.251162791 133.2000,0.253488372 135.3000,0.255813953 137.4000,0.258139535 139.5000,0.260465116 141.6000,0.262015504
        143.7000,0.264341085 145.8000,0.266666667 147.9000,0.268217054 150.0000,0.271317829 152.1000,0.273643411 154.2000,0.275968992 156.3000,0.278294574
        158.4000,0.280620155 160.5000,0.282170543 162.6000,0.284496124 164.7000,0.286821705 166.8000,0.288372093 168.9000,0.291472868 189.9000,0.312403101
        192.0000,0.313953488 194.1000,0.316279070 196.2000,0.317829457 198.3000,0.320155039 200.4000,0.320930233 202.5000,0.323255814 204.6000,0.324806202
        206.7000,0.326356589 208.8000,0.329457364 210.9000,0.331007752 213.0000,0.332558140 215.1000,0.334108527 217.2000,0.335658915 219.3000,0.337984496
        221.4000,0.339534884 223.5000,0.341085271 225.6000,0.342635659 227.7000,0.344961240 229.8000,0.347286822 250.8000,0.364341085 252.9000,0.365891473
        255.0000,0.367441860 257.1000,0.369767442 259.2000,0.370542636 261.3000,0.372868217 263.4000,0.374418605 265.5000,0.375968992 267.6000,0.378294574
        269.7000,0.379844961 271.8000,0.381395349 273.9000,0.382945736 276.0000,0.384496124 278.1000,0.386046512 280.2000,0.387596899 282.3000,0.388372093
        284.4000,0.389922481 286.5000,0.392248062 288.6000,0.394573643 290.7000,0.395348837 309.6000,0.409302326 311.7000,0.410077519 313.8000,0.411627907
        315.9000,0.413178295 318.0000,0.414728682 320.1000,0.416279070 322.2000,0.417829457 324.3000,0.419379845 326.4000,0.420930233 328.5000,0.422480620
        330.6000,0.424031008 332.7000,0.424806202 334.8000,0.426356589 336.9000,0.427906977 339.0000,0.429457364 341.1000,0.431007752 343.2000,0.433333333
        345.3000,0.434883721 347.4000,0.435658915 349.5000,0.437209302 370.5000,0.451162791 372.6000,0.451937984 374.7000,0.453488372 376.8000,0.455038760
        378.9000,0.455813953 381.0000,0.456589147 383.1000,0.458139535 385.2000,0.461240310 387.3000,0.462015504 389.4000,0.462790698 391.5000,0.464341085
        393.6000,0.465891473 395.7000,0.466666667 397.8000,0.467441860 399.9000,0.468992248 402.0000,0.470542636 404.1000,0.472093023 406.2000,0.473643411
        408.3000,0.474418605 410.4000,0.475193798 429.3000,0.487596899 431.4000,0.488372093 433.5000,0.489147287 435.6000,0.490697674 437.7000,0.492248062
        439.8000,0.493023256 441.9000,0.494573643 444.0000,0.495348837 446.1000,0.496899225 448.2000,0.498449612 450.3000,0.499224806 452.4000,0.500000000
        454.5000,0.501550388 456.6000,0.502325581 458.7000,0.503100775 460.8000,0.504651163 462.9000,0.506201550 465.0000,0.507751938 467.1000,0.507751938
        469.2000,0.509302326 490.2000,0.520930233 492.3000,0.521705426 494.4000,0.523255814 496.5000,0.524031008 498.6000,0.524806202 500.7000,0.526356589
        502.8000,0.527906977 504.9000,0.528682171 507.0000,0.530232558 509.1000,0.531007752 511.2000,0.532558140 513.3000,0.532558140 515.4000,0.534108527
        517.5000,0.535658915 519.6000,0.536434109 521.7000,0.537984496 523.8000,0.538759690 525.9000,0.540310078 528.0000,0.540310078 530.1000,0.541860465
        549.0000,0.551162791 551.1000,0.552713178 553.2000,0.552713178 555.3000,0.554263566 557.4000,0.555813953 559.5000,0.555813953 561.6000,0.557364341
        563.7000,0.558914729 565.8000,0.559689922 567.9000,0.560465116 570.0000,0.562015504 572.1000,0.562790698 574.2000,0.563565891 576.3000,0.564341085
        578.4000,0.565116279 580.5000,0.566666667 582.6000,0.568217054 584.7000,0.568217054 586.8000,0.569767442 588.9000,0.571317829 591.0000,0.571317829
        609.9000,0.580620155 612.0000,0.582170543 614.1000,0.582170543 616.2000,0.583720930 618.3000,0.585271318 620.4000,0.585271318 622.5000,0.586821705
        624.6000,0.586821705 626.7000,0.588372093 628.8000,0.589147287 630.9000,0.589922481 633.0000,0.591472868 635.1000,0.591472868 637.2000,0.593023256
        639.3000,0.594573643 641.4000,0.594573643 643.5000,0.596124031 645.6000,0.596124031 647.7000,0.597674419 649.8000,0.597674419 670.8000,0.607751938
        672.9000,0.608527132 675.0000,0.610077519 677.1000,0.610852713 679.2000,0.611627907 681.3000,0.612403101 683.4000,0.613178295 685.5000,0.613953488
        687.6000,0.614728682 689.7000,0.616279070 691.8000,0.617054264 693.9000,0.617829457 696.0000,0.618604651 698.1000,0.619379845 700.2000,0.620930233
        702.3000,0.620930233 704.4000,0.622480620 706.5000,0.622480620 708.6000,0.624031008 710.7000,0.624031008 729.6000,0.632558140 731.7000,0.633333333
        733.8000,0.633333333 735.9000,0.634883721 738.0000,0.636434109 740.1000,0.636434109 742.2000,0.637984496 744.3000,0.637984496 746.4000,0.639534884
        748.5000,0.640310078 750.6000,0.641085271 752.7000,0.641085271 754.8000,0.642635659 756.9000,0.643410853 759.0000,0.644186047 761.1000,0.645736434
        763.2000,0.645736434 765.3000,0.647286822 767.4000,0.647286822 769.5000,0.648837209 790.5000,0.656589147 792.6000,0.656589147 794.7000,0.658139535
        796.8000,0.659689922 798.9000,0.659689922 801.0000,0.661240310 803.1000,0.661240310 805.2000,0.662790698 807.3000,0.662790698 809.4000,0.663565891
        811.5000,0.664341085 813.6000,0.665891473 815.7000,0.665891473 817.8000,0.667441860 819.9000,0.667441860 822.0000,0.668992248 824.1000,0.668992248
        826.2000,0.669767442 828.3000,0.670542636 830.4000,0.672093023 840.0000,0.675340178
        """,
    ),
    "pu-1073": (
        1073.0, 0.20, 6, "b",
        """
        60.0000,0.230232558 120.0000,0.310077519 180.0000,0.379844961 240.0000,0.461240310 300.0000,0.510852713 360.0000,0.560465116 420.0000,0.606201550
        480.0000,0.631007752 540.0000,0.660465116 600.0000,0.689147287 660.0000,0.718604651 720.0000,0.740310078 780.0000,0.760465116 840.0000,0.779844961
        """,
        """
        0.0000,0.000000000 7.2000,0.049612403 9.3000,0.058139535 11.4000,0.066666667 13.5000,0.079069767 15.6000,0.086046512 17.7000,0.093798450
        19.8000,0.100000000 21.9000,0.106201550 24.0000,0.111627907 26.1000,0.117829457 28.2000,0.124031008 30.3000,0.129457364 32.4000,0.137984496
        34.5000,0.142635659 36.6000,0.147286822 38.7000,0.151937984 40.8000,0.156589147 42.9000,0.161240310 45.0000,0.165891473 47.1000,0.171317829
        49.2000,0.175968992 70.2000,0.218604651 72.3000,0.222480620 74.4000,0.225581395 76.5000,0.228682171 78.6000,0.232558140 80.7000,0.236434109
        82.8000,0.239534884 84.9000,0.242635659 87.0000,0.245736434 89.1000,0.251162791 91.2000,0.255038760 93.3000,0.258139535 95.4000,0.261240310
        97.5000,0.264341085 99.6000,0.268217054 101.7000,0.270542636 103.8000,0.273643411 105.9000,0.277519380 108.0000,0.282170543 110.1000,0.285271318
        129.0000,0.310077519 131.1000,0.313178295 133.2000,0.316279070 135.3000,0.318604651 137.4000,0.321705426 139.5000,0.324031008 141.6000,0.327131783
        143.7000,0.330232558 145.8000,0.331782946 147.9000,0.335658915 150.0000,0.337984496 152.1000,0.341085271 154.2000,0.343410853 156.3000,0.346511628
        158.4000,0.348837209 160.5000,0.351937984 162.6000,0.353488372 164.7000,0.355813953 166.8000,0.359689922 168.9000,0.361240310 189.9000,0.384496124
        192.0000,0.386046512 194.1000,0.387596899 196.2000,0.389147287 198.3000,0.392248062 200.4000,0.393798450 202.5000,0.396899225 204.6000,0.400000000
        206.7000,0.401550388 208.8000,0.403100775 210.9000,0.405426357 213.0000,0.407751938 215.1000,0.409302326 217.2000,0.412403101 219.3000,0.413953488
        221.4000,0.415503876 223.5000,0.418604651 225.6000,0.420155039 227.7000,0.423255814 229.8000,0.424806202 250.8000,0.445736434 252.9000,0.448062016
        255.0000,0.449612403 257.1000,0.451162791 259.2000,0.452713178 261.3000,0.455813953 263.4000,0.457364341 265.5000,0.458914729 267.6000,0.460465116
        269.7000,0.462015504 271.8000,0.463565891 273.9000,0.465116279 276.0000,0.466666667 278.1000,0.469767442 280.2000,0.471317829 282.3000,0.472868217
        284.4000,0.474418605 286.5000,0.475968992 288.6000,0.479069767 290.7000,0.480620155 309.6000,0.496124031 311.7000,0.497674419 313.8000,0.499224806
        315.9000,0.500775194 318.0000,0.503100775 320.1000,0.504651163 322.2000,0.506201550 324.3000,0.508527132 326.4000,0.510077519 328.5000,0.511627907
        330.6000,0.513178295 332.7000,0.514728682 334.8000,0.515503876 336.9000,0.517829457 339.0000,0.519379845 341.1000,0.520930233 343.2000,0.522480620
        345.3000,0.524031008 347.4000,0.525581395 349.5000,0.526356589 370.5000,0.541860465 372.6000,0.542635659 374.7000,0.544186047 376.8000,0.546511628
        378.9000,0.547286822 381.0000,0.549612403 383.1000,0.550387597 385.2000,0.551937984 387.3000,0.553488372 389.4000,0.555038760 391.5000,0.556589147
        393.6000,0.558139535 395.7000,0.559689922 397.8000,0.561240310 399.9000,0.562790698 402.0000,0.564341085 404.1000,0.565891473 406.2000,0.567441860
        408.3000,0.568217054 410.4000,0.568992248 429.3000,0.582170543 431.4000,0.582945736 433.5000,0.585271318 435.6000,0.586046512 437.7000,0.587596899
        439.8000,0.589147287 441.9000,0.589922481 444.0000,0.590697674 446.1000,0.592248062 448.2000,0.593798450 450.3000,0.595348837 452.4000,0.596899225
        454.5000,0.597674419 456.6000,0.599224806 458.7000,0.600775194 460.8000,0.601550388 462.9000,0.603100775 465.0000,0.604651163 467.1000,0.605426357
        469.2000,0.606201550 490.2000,0.620155039 492.3000,0.621705426 494.4000,0.622480620 496.5000,0.623255814 498.6000,0.624806202 500.7000,0.626356589
        502.8000,0.627131783 504.9000,0.627906977 507.0000,0.629457364 509.1000,0.631007752 511.2000,0.632558140 513.3000,0.633333333 515.4000,0.634108527
        517.5000,0.635658915 519.6000,0.636434109 521.7000,0.637209302 523.8000,0.638759690 525.9000,0.640310078 528.0000,0.641085271 530.1000,0.641860465
        549.0000,0.652713178 551.1000,0.654263566 553.2000,0.655038760 555.3000,0.656589147 557.4000,0.657364341 559.5000,0.658139535 561.6000,0.658914729
        563.7000,0.660465116 565.8000,0.662015504 567.9000,0.663565891 570.0000,0.664341085 572.1000,0.665116279 574.2000,0.666666667 576.3000,0.667441860
        578.4000,0.668217054 580.5000,0.669767442 582.6000,0.671317829 584.7000,0.672093023 586.8000,0.672868217 588.9000,0.674418605 591.0000,0.675193798
        609.9000,0.684496124 612.0000,0.685271318 614.1000,0.686821705 616.2000,0.687596899 618.3000,0.688372093 620.4000,0.689922481 622.5000,0.690697674
        624.6000,0.691472868 626.7000,0.693023256 628.8000,0.693798450 630.9000,0.694573643 633.0000,0.696124031 635.1000,0.696899225 637.2000,0.697674419
        639.3000,0.698449612 641.4000,0.699224806 643.5000,0.701550388 645.6000,0.702325581 647.7000,0.703100775 649.8000,0.703875969 670.8000,0.713953488
        672.9000,0.714728682 675.0000,0.716279070 677.1000,0.717054264 679.2000,0.717829457 681.3000,0.719379845 683.4000,0.720155039 685.5000,0.720930233
        687.6000,0.721705426 689.7000,0.722480620 691.8000,0.724031008 693.9000,0.724031008 696.0000,0.725581395 698.1000,0.726356589 700.2000,0.727131783
        702.3000,0.728682171 704.4000,0.729457364 706.5000,0.730232558 708.6000,0.731007752 710.7000,0.731782946 729.6000,0.741085271 731.7000,0.741085271
        733.8000,0.741860465 735.9000,0.742635659 738.0000,0.744186047 740.1000,0.744961240 742.2000,0.745736434 744.3000,0.747286822 746.4000,0.748062016
        748.5000,0.748837209 750.6000,0.749612403 752.7000,0.750387597 754.8000,0.751162791 756.9000,0.752713178 759.0000,0.753488372 761.1000,0.754263566
        763.2000,0.755038760 765.3000,0.755813953 767.4000,0.756589147 769.5000,0.757364341 790.5000,0.765891473 792.6000,0.767441860 794.7000,0.767441860
        796.8000,0.768992248 798.9000,0.769767442 801.0000,0.770542636 803.1000,0.771317829 805.2000,0.772093023 807.3000,0.773643411 809.4000,0.773643411
        811.5000,0.774418605 813.6000,0.775193798 815.7000,0.776744186 817.8000,0.777519380 819.9000,0.778294574 822.0000,0.779069767 824.1000,0.779844961
        826.2000,0.780620155 828.3000,0.781395349 830.4000,0.782170543 840.0000,0.786252009
        """,
    ),
    "pu-1173": (
        1173.0, 0.20, 6, "c",
        """
        60.0000,0.250773994 120.0000,0.369969040 180.0000,0.459752322 240.0000,0.526315789 300.0000,0.590557276 360.0000,0.640092879 420.0000,0.679566563
        480.0000,0.726006192 540.0000,0.770123839 600.0000,0.794891641 660.0000,0.829721362 720.0000,0.849845201 780.0000,0.880804954 840.0000,0.900928793
        """,
        """
        0.0000,0.000000000 7.2000,0.063467492 9.3000,0.074303406 11.4000,0.085139319 13.5000,0.099845201 15.6000,0.109133127 17.7000,0.117647059
        19.8000,0.125386997 21.9000,0.133126935 24.0000,0.140092879 26.1000,0.147058824 28.2000,0.154024768 30.3000,0.160216718 32.4000,0.170278638
        34.5000,0.176470588 36.6000,0.182662539 38.7000,0.188080495 40.8000,0.193498452 42.9000,0.199690402 45.0000,0.204334365 47.1000,0.210526316
        49.2000,0.215170279 70.2000,0.262383901 72.3000,0.268575851 74.4000,0.273219814 76.5000,0.277089783 78.6000,0.280959752 80.7000,0.285603715
        82.8000,0.288699690 84.9000,0.293343653 87.0000,0.296439628 89.1000,0.301083591 91.2000,0.307275542 93.3000,0.310371517 95.4000,0.315015480
        97.5000,0.318111455 99.6000,0.321207430 101.7000,0.325077399 103.8000,0.328947368 105.9000,0.333591331 108.0000,0.336687307 110.1000,0.339783282
        129.0000,0.369195046 131.1000,0.373065015 133.2000,0.376160991 135.3000,0.379256966 137.4000,0.382352941 139.5000,0.385448916 141.6000,0.388544892
        143.7000,0.391640867 145.8000,0.394736842 147.9000,0.397832817 150.0000,0.402476780 152.1000,0.405572755 154.2000,0.407894737 156.3000,0.410990712
        158.4000,0.414086687 160.5000,0.416408669 162.6000,0.419504644 164.7000,0.421052632 166.8000,0.424148607 168.9000,0.427244582 189.9000,0.452012384
        192.0000,0.454334365 194.1000,0.456656347 196.2000,0.459752322 198.3000,0.461300310 200.4000,0.464396285 202.5000,0.465944272 204.6000,0.469040248
        206.7000,0.471362229 208.8000,0.475232198 210.9000,0.476780186 213.0000,0.479876161 215.1000,0.481424149 217.2000,0.484520124 219.3000,0.486068111
        221.4000,0.487616099 223.5000,0.490712074 225.6000,0.492260062 227.7000,0.496130031 229.8000,0.498452012 250.8000,0.520123839 252.9000,0.521671827
        255.0000,0.524767802 257.1000,0.526315789 259.2000,0.527863777 261.3000,0.530959752 263.4000,0.532507740 265.5000,0.534055728 267.6000,0.536377709
        269.7000,0.538699690 271.8000,0.540247678 273.9000,0.541795666 276.0000,0.543343653 278.1000,0.546439628 280.2000,0.547987616 282.3000,0.549535604
        284.4000,0.551083591 286.5000,0.554179567 288.6000,0.555727554 290.7000,0.557275542 309.6000,0.575851393 311.7000,0.577399381 313.8000,0.578947368
        315.9000,0.580495356 318.0000,0.582043344 320.1000,0.583591331 322.2000,0.586687307 324.3000,0.588235294 326.4000,0.591331269 328.5000,0.592105263
        330.6000,0.592879257 332.7000,0.595201238 334.8000,0.596749226 336.9000,0.598297214 339.0000,0.599845201 341.1000,0.601393189 343.2000,0.603715170
        345.3000,0.605263158 347.4000,0.606811146 349.5000,0.608359133 370.5000,0.624613003 372.6000,0.626160991 374.7000,0.628482972 376.8000,0.629256966
        378.9000,0.630804954 381.0000,0.632352941 383.1000,0.633900929 385.2000,0.636222910 387.3000,0.637770898 389.4000,0.639318885 391.5000,0.640866873
        393.6000,0.642414861 395.7000,0.643962848 397.8000,0.645510836 399.9000,0.647058824 402.0000,0.648606811 404.1000,0.650154799 406.2000,0.651702786
        408.3000,0.653250774 410.4000,0.654798762 429.3000,0.667956656 431.4000,0.668730650 433.5000,0.670278638 435.6000,0.671826625 437.7000,0.673374613
        439.8000,0.674922601 441.9000,0.675696594 444.0000,0.678018576 446.1000,0.679566563 448.2000,0.681114551 450.3000,0.681888545 452.4000,0.682662539
        454.5000,0.684210526 456.6000,0.685758514 458.7000,0.687306502 460.8000,0.688854489 462.9000,0.690402477 465.0000,0.691950464 467.1000,0.693498452
        469.2000,0.694272446 490.2000,0.707430341 492.3000,0.708978328 494.4000,0.710526316 496.5000,0.712074303 498.6000,0.713622291 500.7000,0.714396285
        502.8000,0.716718266 504.9000,0.717492260 507.0000,0.718266254 509.1000,0.719814241 511.2000,0.721362229 513.3000,0.722136223 515.4000,0.722910217
        517.5000,0.724458204 519.6000,0.725232198 521.7000,0.727554180 523.8000,0.728328173 525.9000,0.729102167 528.0000,0.730650155 530.1000,0.732198142
        549.0000,0.743034056 551.1000,0.743808050 553.2000,0.745356037 555.3000,0.746130031 557.4000,0.747678019 559.5000,0.748452012 561.6000,0.750773994
        563.7000,0.751547988 565.8000,0.752321981 567.9000,0.753869969 570.0000,0.754643963 572.1000,0.756191950 574.2000,0.756965944 576.3000,0.758513932
        578.4000,0.760061920 580.5000,0.761609907 582.6000,0.762383901 584.7000,0.763157895 586.8000,0.764705882 588.9000,0.765479876 591.0000,0.766253870
        609.9000,0.776315789 612.0000,0.777089783 614.1000,0.778637771 616.2000,0.779411765 618.3000,0.780959752 620.4000,0.781733746 622.5000,0.783281734
        624.6000,0.784055728 626.7000,0.784829721 628.8000,0.786377709 630.9000,0.787151703 633.0000,0.787925697 635.1000,0.789473684 637.2000,0.790247678
        639.3000,0.791795666 641.4000,0.792569659 643.5000,0.794117647 645.6000,0.795665635 647.7000,0.795665635 649.8000,0.797213622 670.8000,0.808049536
        672.9000,0.808049536 675.0000,0.809597523 677.1000,0.811145511 679.2000,0.811145511 681.3000,0.812693498 683.4000,0.813467492 685.5000,0.814241486
        687.6000,0.815789474 689.7000,0.816563467 691.8000,0.817337461 693.9000,0.818111455 696.0000,0.818885449 698.1000,0.820433437 700.2000,0.821981424
        702.3000,0.822755418 704.4000,0.823529412 706.5000,0.824303406 708.6000,0.825077399 710.7000,0.826625387 729.6000,0.835139319 731.7000,0.835913313
        733.8000,0.836687307 735.9000,0.838235294 738.0000,0.839009288 740.1000,0.840557276 742.2000,0.840557276 744.3000,0.842105263 746.4000,0.843653251
        748.5000,0.843653251 750.6000,0.845201238 752.7000,0.845201238 754.8000,0.846749226 756.9000,0.847523220 759.0000,0.848297214 761.1000,0.849845201
        763.2000,0.849845201 765.3000,0.851393189 767.4000,0.852167183 769.5000,0.852941176 790.5000,0.862229102 792.6000,0.862229102 794.7000,0.863777090
        796.8000,0.864551084 798.9000,0.865325077 801.0000,0.866873065 803.1000,0.866873065 805.2000,0.867647059 807.3000,0.869195046 809.4000,0.869969040
        811.5000,0.871517028 813.6000,0.871517028 815.7000,0.873065015 817.8000,0.873839009 819.9000,0.875386997 822.0000,0.876160991 824.1000,0.876160991
        826.2000,0.877708978 828.3000,0.878482972 830.4000,0.879256966 840.0000,0.883706807
        """,
    ),
    "pu-1273": (
        1273.0, 0.20, 6, "d",
        """
        60.0000,0.300309598 120.0000,0.410216718 180.0000,0.526315789 240.0000,0.600619195 300.0000,0.650154799 360.0000,0.710526316 420.0000,0.750000000
        480.0000,0.799535604 540.0000,0.839783282 600.0000,0.880030960 660.0000,0.900154799 720.0000,0.930340557 780.0000,0.966718266 840.0000,0.987616099
        """,
        """
        0.0000,0.000000000 9.3000,0.094427245 11.4000,0.108359133 13.5000,0.127708978 15.6000,0.138544892 17.7000,0.149380805 19.8000,0.159442724
        21.9000,0.169504644 24.0000,0.178018576 26.1000,0.186532508 28.2000,0.195046440 30.3000,0.203560372 32.4000,0.215170279 34.5000,0.222136223
        36.6000,0.229876161 38.7000,0.236068111 40.8000,0.242260062 42.9000,0.250000000 45.0000,0.256191950 47.1000,0.262383901 49.2000,0.270123839
        70.2000,0.331269350 72.3000,0.335913313 74.4000,0.342105263 76.5000,0.346749226 78.6000,0.352167183 80.7000,0.356811146 82.8000,0.361455108
        84.9000,0.364551084 87.0000,0.369195046 89.1000,0.375386997 91.2000,0.380030960 93.3000,0.383900929 95.4000,0.387770898 97.5000,0.392414861
        99.6000,0.395510836 101.7000,0.399380805 103.8000,0.403250774 105.9000,0.407894737 108.0000,0.414086687 110.1000,0.417182663 129.0000,0.453560372
        131.1000,0.456656347 133.2000,0.460526316 135.3000,0.463622291 137.4000,0.466718266 139.5000,0.470588235 141.6000,0.474458204 143.7000,0.477554180
        145.8000,0.479876161 147.9000,0.484520124 150.0000,0.487616099 152.1000,0.490712074 154.2000,0.493808050 156.3000,0.497678019 158.4000,0.500773994
        160.5000,0.503095975 162.6000,0.506191950 164.7000,0.509287926 166.8000,0.513931889 168.9000,0.517027864 189.9000,0.546439628 192.0000,0.549535604
        194.1000,0.551083591 196.2000,0.554179567 198.3000,0.556501548 200.4000,0.558823529 202.5000,0.561919505 204.6000,0.565015480 206.7000,0.566563467
        208.8000,0.569659443 210.9000,0.571981424 213.0000,0.574303406 215.1000,0.577399381 217.2000,0.578947368 219.3000,0.582043344 221.4000,0.583591331
        223.5000,0.586687307 225.6000,0.589783282 227.7000,0.592105263 229.8000,0.594427245 250.8000,0.619195046 252.9000,0.620743034 255.0000,0.622291022
        257.1000,0.625386997 259.2000,0.626934985 261.3000,0.630030960 263.4000,0.633126935 265.5000,0.635448916 267.6000,0.637770898 269.7000,0.639318885
        271.8000,0.642414861 273.9000,0.643962848 276.0000,0.645510836 278.1000,0.648606811 280.2000,0.650928793 282.3000,0.653250774 284.4000,0.654798762
        286.5000,0.656346749 288.6000,0.657894737 290.7000,0.659442724 309.6000,0.678018576 311.7000,0.679566563 313.8000,0.681888545 315.9000,0.684210526
        318.0000,0.685758514 320.1000,0.688854489 322.2000,0.690402477 324.3000,0.691950464 326.4000,0.693498452 328.5000,0.695046440 330.6000,0.696594427
        332.7000,0.698916409 334.8000,0.701238390 336.9000,0.704334365 339.0000,0.705882353 341.1000,0.707430341 343.2000,0.708978328 345.3000,0.710526316
        347.4000,0.713622291 349.5000,0.715170279 370.5000,0.732198142 372.6000,0.733746130 374.7000,0.735294118 376.8000,0.737616099 378.9000,0.738390093
        381.0000,0.741486068 383.1000,0.742260062 385.2000,0.744582043 387.3000,0.745356037 389.4000,0.746904025 391.5000,0.749226006 393.6000,0.750000000
        395.7000,0.752321981 397.8000,0.753869969 399.9000,0.755417957 402.0000,0.756965944 404.1000,0.758513932 406.2000,0.760061920 408.3000,0.761609907
        410.4000,0.763157895 429.3000,0.777863777 431.4000,0.779411765 433.5000,0.781733746 435.6000,0.783281734 437.7000,0.784829721 439.8000,0.786377709
        441.9000,0.787925697 444.0000,0.789473684 446.1000,0.791021672 448.2000,0.791795666 450.3000,0.792569659 452.4000,0.794891641 454.5000,0.796439628
        456.6000,0.797213622 458.7000,0.798761610 460.8000,0.800309598 462.9000,0.801857585 465.0000,0.803405573 467.1000,0.804179567 469.2000,0.805727554
        490.2000,0.820433437 492.3000,0.821981424 494.4000,0.823529412 496.5000,0.824303406 498.6000,0.825077399 500.7000,0.826625387 502.8000,0.828173375
        504.9000,0.829721362 507.0000,0.831269350 509.1000,0.832817337 511.2000,0.834365325 513.3000,0.835913313 515.4000,0.836687307 517.5000,0.838235294
        519.6000,0.839009288 521.7000,0.840557276 523.8000,0.842105263 525.9000,0.843653251 528.0000,0.845201238 530.1000,0.846749226 549.0000,0.857585139
        551.1000,0.859133127 553.2000,0.859907121 555.3000,0.860681115 557.4000,0.862229102 559.5000,0.863777090 561.6000,0.864551084 563.7000,0.865325077
        565.8000,0.866873065 567.9000,0.868421053 570.0000,0.869969040 572.1000,0.871517028 574.2000,0.872291022 576.3000,0.873839009 578.4000,0.874613003
        580.5000,0.876160991 582.6000,0.877708978 584.7000,0.879256966 586.8000,0.880804954 588.9000,0.881578947 591.0000,0.882352941 609.9000,0.893188854
        612.0000,0.894736842 614.1000,0.895510836 616.2000,0.896284830 618.3000,0.897832817 620.4000,0.898606811 622.5000,0.899380805 624.6000,0.900928793
        626.7000,0.902476780 628.8000,0.903250774 630.9000,0.904024768 633.0000,0.905572755 635.1000,0.906346749 637.2000,0.907120743 639.3000,0.908668731
        641.4000,0.909442724 643.5000,0.910990712 645.6000,0.911764706 647.7000,0.913312693 649.8000,0.914086687 670.8000,0.924922601 672.9000,0.925696594
        675.0000,0.927244582 677.1000,0.928018576 679.2000,0.928792570 681.3000,0.930340557 683.4000,0.931888545 685.5000,0.931888545 687.6000,0.933436533
        689.7000,0.934984520 691.8000,0.934984520 693.9000,0.936532508 696.0000,0.937306502 698.1000,0.938080495 700.2000,0.939628483 702.3000,0.941176471
        704.4000,0.941176471 706.5000,0.942724458 708.6000,0.943498452 710.7000,0.944272446 729.6000,0.953560372 731.7000,0.953560372 733.8000,0.955108359
        735.9000,0.955882353 738.0000,0.957430341 740.1000,0.958204334 742.2000,0.958978328 744.3000,0.959752322 746.4000,0.961300310 748.5000,0.961300310
        750.6000,0.962848297 752.7000,0.964396285 754.8000,0.964396285 756.9000,0.965944272 759.0000,0.967492260 761.1000,0.967492260 763.2000,0.969040248
        765.3000,0.969814241 767.4000,0.970588235 769.5000,0.971362229 790.5000,0.980650155 792.6000,0.981424149 794.7000,0.982198142 796.8000,0.983746130
        798.9000,0.984520124 801.0000,0.985294118 803.1000,0.986068111 805.2000,0.986842105 807.3000,0.987616099 809.4000,0.988390093 811.5000,0.989164087
        813.6000,0.989938080 815.7000,0.991486068 817.8000,0.992260062 819.9000,0.993034056 822.0000,0.993808050 824.1000,0.994582043 826.2000,0.995356037
        828.3000,0.996130031 830.4000,0.996130031 840.0000,1.000000000
        """,
    ),
    "pu-1273-o2-05": (
        1273.0, 0.05, 7, "a",
        """
        30.0000,0.050746269 60.0000,0.100746269 120.0000,0.170149254 180.0000,0.220895522 240.0000,0.280597015 300.0000,0.301492537 360.0000,0.320895522
        420.0000,0.350746269 480.0000,0.370149254 540.0000,0.376865672 600.0000,0.391044776
        """,
        """
        0.0000,0.000000000 7.2000,0.024626866 9.3000,0.030597015 11.4000,0.035820896 13.5000,0.040298507 15.6000,0.043283582 17.7000,0.047761194
        19.8000,0.052238806 40.8000,0.082089552 42.9000,0.085074627 45.0000,0.088059701 47.1000,0.091044776 49.2000,0.092537313 70.2000,0.116417910
        72.3000,0.119402985 74.4000,0.120895522 76.5000,0.122388060 78.6000,0.125373134 80.7000,0.126865672 82.8000,0.128358209 84.9000,0.131343284
        87.0000,0.132835821 89.1000,0.135074627 91.2000,0.136567164 93.3000,0.138805970 95.4000,0.140298507 97.5000,0.141791045 99.6000,0.144029851
        101.7000,0.146268657 103.8000,0.147761194 105.9000,0.149253731 108.0000,0.151492537 110.1000,0.153731343 129.0000,0.169402985 131.1000,0.170149254
        133.2000,0.171641791 135.3000,0.173880597 137.4000,0.176119403 139.5000,0.177611940 141.6000,0.179104478 143.7000,0.180597015 145.8000,0.182089552
        147.9000,0.183582090 150.0000,0.185074627 152.1000,0.186567164 154.2000,0.188059701 156.3000,0.189552239 158.4000,0.191044776 160.5000,0.192537313
        162.6000,0.194029851 164.7000,0.194776119 166.8000,0.197014925 168.9000,0.198507463 189.9000,0.212686567 192.0000,0.214179104 194.1000,0.215671642
        196.2000,0.217164179 198.3000,0.218656716 200.4000,0.219402985 202.5000,0.220895522 204.6000,0.222388060 206.7000,0.223880597 208.8000,0.224626866
        210.9000,0.226119403 213.0000,0.228358209 215.1000,0.229104478 217.2000,0.229850746 219.3000,0.231343284 221.4000,0.232089552 223.5000,0.234328358
        225.6000,0.235820896 227.7000,0.236567164 229.8000,0.237313433 250.8000,0.250000000 252.9000,0.251492537 255.0000,0.252238806 257.1000,0.253731343
        259.2000,0.255223881 261.3000,0.255970149 263.4000,0.256716418 265.5000,0.258208955 267.6000,0.259701493 269.7000,0.261194030 271.8000,0.261940299
        273.9000,0.262686567 276.0000,0.264179104 278.1000,0.265671642 280.2000,0.266417910 282.3000,0.267910448 284.4000,0.268656716 286.5000,0.270149254
        288.6000,0.270895522 290.7000,0.272388060 309.6000,0.283582090 311.7000,0.285074627 313.8000,0.285820896 315.9000,0.286567164 318.0000,0.287313433
        320.1000,0.288805970 322.2000,0.289552239 324.3000,0.291044776 326.4000,0.291791045 328.5000,0.292537313 330.6000,0.294029851 332.7000,0.295522388
        334.8000,0.296268657 336.9000,0.297014925 339.0000,0.297761194 341.1000,0.299253731 343.2000,0.300746269 345.3000,0.301492537 347.4000,0.302238806
        349.5000,0.303731343 370.5000,0.313432836 372.6000,0.314179104 374.7000,0.315671642 376.8000,0.316417910 378.9000,0.317164179 381.0000,0.317910448
        383.1000,0.319402985 385.2000,0.320149254 387.3000,0.320895522 389.4000,0.322388060 391.5000,0.323134328 393.6000,0.324626866 395.7000,0.324626866
        397.8000,0.326119403 399.9000,0.326865672 402.0000,0.328358209 404.1000,0.329104478 406.2000,0.329850746 408.3000,0.330597015 410.4000,0.331343284
        429.3000,0.339552239 431.4000,0.340298507 433.5000,0.341791045 435.6000,0.343283582 437.7000,0.343283582 439.8000,0.344776119 441.9000,0.345522388
        444.0000,0.346268657 446.1000,0.347014925 448.2000,0.347761194 450.3000,0.349253731 452.4000,0.350000000 454.5000,0.350746269 456.6000,0.351492537
        458.7000,0.352238806 460.8000,0.352985075 462.9000,0.353731343 465.0000,0.354477612 467.1000,0.355970149 469.2000,0.356716418 490.2000,0.364925373
        492.3000,0.365671642 494.4000,0.366417910 496.5000,0.367164179 498.6000,0.368656716 500.7000,0.369402985 502.8000,0.369402985 504.9000,0.370895522
        507.0000,0.371641791 509.1000,0.372388060 511.2000,0.373134328 513.3000,0.373880597 515.4000,0.374626866 517.5000,0.375373134 519.6000,0.376119403
        521.7000,0.376865672 523.8000,0.378358209 525.9000,0.379104478 528.0000,0.379104478 530.1000,0.380597015 549.0000,0.387313433 551.1000,0.388059701
        553.2000,0.388805970 555.3000,0.389552239 557.4000,0.390298507 559.5000,0.391044776 561.6000,0.391791045 563.7000,0.392537313 565.8000,0.393283582
        567.9000,0.394776119 570.0000,0.394776119 572.1000,0.395522388 574.2000,0.396268657 576.3000,0.397761194 578.4000,0.397761194 580.5000,0.398507463
        582.6000,0.400000000 584.7000,0.400746269 586.8000,0.400746269 588.9000,0.401492537 591.0000,0.402985075 600.0000,0.405000000
        """,
    ),
    "pu-1273-o2-10": (
        1273.0, 0.10, 7, "b",
        """
        30.0000,0.140298507 60.0000,0.200746269 120.0000,0.301492537 180.0000,0.381343284 240.0000,0.420895522 300.0000,0.470895522 360.0000,0.520895522
        420.0000,0.560447761 480.0000,0.595522388 540.0000,0.620895522 600.0000,0.650746269
        """,
        """
        0.0000,0.000000000 7.2000,0.047014925 9.3000,0.057462687 11.4000,0.065671642 13.5000,0.074626866 15.6000,0.079104478 17.7000,0.086567164
        19.8000,0.094776119 40.8000,0.147014925 42.9000,0.151492537 45.0000,0.155970149 47.1000,0.160447761 49.2000,0.163432836 70.2000,0.202985075
        72.3000,0.207462687 74.4000,0.210447761 76.5000,0.213432836 78.6000,0.217910448 80.7000,0.220895522 82.8000,0.223134328 84.9000,0.226865672
        87.0000,0.229850746 89.1000,0.232835821 91.2000,0.234328358 93.3000,0.237313433 95.4000,0.241791045 97.5000,0.243283582 99.6000,0.246268657
        101.7000,0.250746269 103.8000,0.253731343 105.9000,0.255223881 108.0000,0.258208955 110.1000,0.261194030 129.0000,0.287313433 131.1000,0.289552239
        133.2000,0.292537313 135.3000,0.295522388 137.4000,0.298507463 139.5000,0.300000000 141.6000,0.302238806 143.7000,0.304477612 145.8000,0.307462687
        147.9000,0.308955224 150.0000,0.311940299 152.1000,0.313432836 154.2000,0.316417910 156.3000,0.317910448 158.4000,0.320895522 160.5000,0.322388060
        162.6000,0.325373134 164.7000,0.326865672 166.8000,0.329104478 168.9000,0.331343284 189.9000,0.353731343 192.0000,0.355970149 194.1000,0.358208955
        196.2000,0.360447761 198.3000,0.361194030 200.4000,0.364179104 202.5000,0.365671642 204.6000,0.367910448 206.7000,0.369402985 208.8000,0.371641791
        210.9000,0.373134328 213.0000,0.376119403 215.1000,0.376865672 217.2000,0.379104478 219.3000,0.381343284 221.4000,0.382835821 223.5000,0.385074627
        225.6000,0.386567164 227.7000,0.388059701 229.8000,0.390298507 250.8000,0.408955224 252.9000,0.410447761 255.0000,0.411940299 257.1000,0.414179104
        259.2000,0.416417910 261.3000,0.417910448 263.4000,0.419402985 265.5000,0.420895522 267.6000,0.422388060 269.7000,0.424626866 271.8000,0.425373134
        273.9000,0.427611940 276.0000,0.429850746 278.1000,0.431343284 280.2000,0.432835821 282.3000,0.434328358 284.4000,0.435820896 286.5000,0.438059701
        288.6000,0.438805970 290.7000,0.441044776 309.6000,0.455223881 311.7000,0.456716418 313.8000,0.458208955 315.9000,0.459701493 318.0000,0.461194030
        320.1000,0.463432836 322.2000,0.464179104 324.3000,0.465671642 326.4000,0.467910448 328.5000,0.469402985 330.6000,0.470149254 332.7000,0.472388060
        334.8000,0.473880597 336.9000,0.475373134 339.0000,0.476865672 341.1000,0.478358209 343.2000,0.479850746 345.3000,0.481343284 347.4000,0.482835821
        349.5000,0.484328358 370.5000,0.497761194 372.6000,0.499253731 374.7000,0.501492537 376.8000,0.502238806 378.9000,0.502985075 381.0000,0.505223881
        383.1000,0.505970149 385.2000,0.508208955 387.3000,0.508955224 389.4000,0.510447761 391.5000,0.511940299 393.6000,0.513432836 395.7000,0.514179104
        397.8000,0.515671642 399.9000,0.516417910 402.0000,0.518656716 404.1000,0.519402985 406.2000,0.520895522 408.3000,0.522388060 410.4000,0.523880597
        429.3000,0.535074627 431.4000,0.535820896 433.5000,0.537313433 435.6000,0.538805970 437.7000,0.539552239 439.8000,0.541044776 441.9000,0.542537313
        444.0000,0.544029851 446.1000,0.544776119 448.2000,0.546268657 450.3000,0.547761194 452.4000,0.548507463 454.5000,0.549253731 456.6000,0.550746269
        458.7000,0.552238806 460.8000,0.553731343 462.9000,0.554477612 465.0000,0.555223881 467.1000,0.556716418 469.2000,0.558208955 490.2000,0.569402985
        492.3000,0.570149254 494.4000,0.571641791 496.5000,0.572388060 498.6000,0.573880597 500.7000,0.575373134 502.8000,0.576119403 504.9000,0.577611940
        507.0000,0.578358209 509.1000,0.579104478 511.2000,0.579850746 513.3000,0.581343284 515.4000,0.582835821 517.5000,0.583582090 519.6000,0.585074627
        521.7000,0.585820896 523.8000,0.586567164 525.9000,0.588059701 528.0000,0.588805970 530.1000,0.590298507 549.0000,0.599253731 551.1000,0.600746269
        553.2000,0.601492537 555.3000,0.602985075 557.4000,0.603731343 559.5000,0.604477612 561.6000,0.605970149 563.7000,0.606716418 565.8000,0.607462687
        567.9000,0.608955224 570.0000,0.609701493 572.1000,0.610447761 574.2000,0.611940299 576.3000,0.612686567 578.4000,0.613432836 580.5000,0.614925373
        582.6000,0.615671642 584.7000,0.616417910 586.8000,0.617910448 588.9000,0.618656716 591.0000,0.619402985 600.0000,0.624000000
        """,
    ),
    "pu-1273-o2-15": (
        1273.0, 0.15, 7, "c",
        """
        30.0000,0.187313433 60.0000,0.270895522 120.0000,0.381343284 180.0000,0.460447761 240.0000,0.541791045 300.0000,0.602238806 360.0000,0.641044776
        420.0000,0.691791045 480.0000,0.731343284 540.0000,0.781343284 600.0000,0.800746269
        """,
        """
        0.0000,0.000000000 7.2000,0.058955224 9.3000,0.073134328 11.4000,0.084328358 13.5000,0.094776119 15.6000,0.101492537 17.7000,0.111194030
        19.8000,0.121641791 40.8000,0.187313433 42.9000,0.192537313 45.0000,0.197761194 47.1000,0.203731343 49.2000,0.206716418 70.2000,0.255970149
        72.3000,0.260447761 74.4000,0.264179104 76.5000,0.268656716 78.6000,0.273134328 80.7000,0.277611940 82.8000,0.279850746 84.9000,0.283582090
        87.0000,0.288059701 89.1000,0.292537313 91.2000,0.294776119 93.3000,0.298507463 95.4000,0.302985075 97.5000,0.305970149 99.6000,0.310447761
        101.7000,0.313432836 103.8000,0.317910448 105.9000,0.320149254 108.0000,0.323880597 110.1000,0.328358209 129.0000,0.355223881 131.1000,0.358208955
        133.2000,0.361194030 135.3000,0.364179104 137.4000,0.367164179 139.5000,0.370149254 141.6000,0.373134328 143.7000,0.376119403 145.8000,0.379104478
        147.9000,0.380597015 150.0000,0.383582090 152.1000,0.386567164 154.2000,0.389552239 156.3000,0.392537313 158.4000,0.394776119 160.5000,0.398507463
        162.6000,0.401492537 164.7000,0.402985075 166.8000,0.405970149 168.9000,0.408955224 189.9000,0.432835821 192.0000,0.435820896 194.1000,0.438059701
        196.2000,0.440298507 198.3000,0.441791045 200.4000,0.444776119 202.5000,0.447014925 204.6000,0.449253731 206.7000,0.450746269 208.8000,0.453731343
        210.9000,0.455970149 213.0000,0.458208955 215.1000,0.460447761 217.2000,0.462686567 219.3000,0.465671642 221.4000,0.467164179 223.5000,0.469402985
        225.6000,0.471641791 227.7000,0.473880597 229.8000,0.476119403 250.8000,0.496268657 252.9000,0.498507463 255.0000,0.500000000 257.1000,0.501492537
        259.2000,0.503731343 261.3000,0.505970149 263.4000,0.507462687 265.5000,0.509701493 267.6000,0.511940299 269.7000,0.513432836 271.8000,0.514925373
        273.9000,0.517164179 276.0000,0.519402985 278.1000,0.520895522 280.2000,0.522388060 282.3000,0.524626866 284.4000,0.526865672 286.5000,0.528358209
        288.6000,0.529850746 290.7000,0.532835821 309.6000,0.548507463 311.7000,0.550746269 313.8000,0.552238806 315.9000,0.553731343 318.0000,0.555223881
        320.1000,0.556716418 322.2000,0.558208955 324.3000,0.560447761 326.4000,0.561940299 328.5000,0.563432836 330.6000,0.564925373 332.7000,0.567164179
        334.8000,0.568656716 336.9000,0.570149254 339.0000,0.571641791 341.1000,0.573134328 343.2000,0.575373134 345.3000,0.576865672 347.4000,0.577611940
        349.5000,0.579850746 370.5000,0.595522388 372.6000,0.596268657 374.7000,0.598507463 376.8000,0.600000000 378.9000,0.600746269 381.0000,0.602238806
        383.1000,0.603731343 385.2000,0.605970149 387.3000,0.606716418 389.4000,0.608208955 391.5000,0.609701493 393.6000,0.611940299 395.7000,0.612686567
        397.8000,0.614179104 399.9000,0.615671642 402.0000,0.617164179 404.1000,0.617910448 406.2000,0.619402985 408.3000,0.621641791 410.4000,0.623134328
        429.3000,0.635074627 431.4000,0.636567164 433.5000,0.638059701 435.6000,0.638805970 437.7000,0.640298507 439.8000,0.641791045 441.9000,0.643283582
        444.0000,0.644776119 446.1000,0.645522388 448.2000,0.647014925 450.3000,0.648507463 452.4000,0.650000000 454.5000,0.650746269 456.6000,0.652238806
        458.7000,0.653731343 460.8000,0.655223881 462.9000,0.655970149 465.0000,0.657462687 467.1000,0.658955224 469.2000,0.660447761 490.2000,0.671641791
        492.3000,0.673880597 494.4000,0.674626866 496.5000,0.676119403 498.6000,0.677611940 500.7000,0.678358209 502.8000,0.679104478 504.9000,0.680597015
        507.0000,0.682089552 509.1000,0.683582090 511.2000,0.683582090 513.3000,0.685074627 515.4000,0.686567164 517.5000,0.688059701 519.6000,0.688805970
        521.7000,0.689552239 523.8000,0.691044776 525.9000,0.692537313 528.0000,0.693283582 530.1000,0.694776119 549.0000,0.704477612 551.1000,0.705970149
        553.2000,0.706716418 555.3000,0.707462687 557.4000,0.708955224 559.5000,0.710447761 561.6000,0.711194030 563.7000,0.712686567 565.8000,0.713432836
        567.9000,0.714925373 570.0000,0.715671642 572.1000,0.716417910 574.2000,0.717910448 576.3000,0.719402985 578.4000,0.719402985 580.5000,0.720895522
        582.6000,0.722388060 584.7000,0.723134328 586.8000,0.723880597 588.9000,0.725373134 591.0000,0.726119403 600.0000,0.731000000
        """,
    ),
    "pu-1273-o2-20": (
        1273.0, 0.20, 7, "d",
        """
        30.0000,0.211194030 60.0000,0.291791045 120.0000,0.411194030 180.0000,0.491791045 240.0000,0.571641791 300.0000,0.620895522 360.0000,0.691791045
        420.0000,0.731343284 480.0000,0.770895522 540.0000,0.816417910 600.0000,0.841044776
        """,
        """
        0.0000,0.000000000 7.2000,0.073134328 9.3000,0.088805970 11.4000,0.102238806 13.5000,0.114925373 15.6000,0.123134328 17.7000,0.134328358
        19.8000,0.145522388 40.8000,0.220149254 42.9000,0.227611940 45.0000,0.233582090 47.1000,0.239552239 49.2000,0.244029851 70.2000,0.298507463
        72.3000,0.303731343 74.4000,0.308208955 76.5000,0.312686567 78.6000,0.317910448 80.7000,0.322388060 82.8000,0.325373134 84.9000,0.329850746
        87.0000,0.334328358 89.1000,0.338805970 91.2000,0.341791045 93.3000,0.346268657 95.4000,0.350746269 97.5000,0.354477612 99.6000,0.358955224
        101.7000,0.363432836 103.8000,0.367910448 105.9000,0.370149254 108.0000,0.374626866 110.1000,0.379104478 129.0000,0.410447761 131.1000,0.411940299
        133.2000,0.416417910 135.3000,0.419402985 137.4000,0.422388060 139.5000,0.425373134 141.6000,0.428358209 143.7000,0.431343284 145.8000,0.435820896
        147.9000,0.437313433 150.0000,0.440298507 152.1000,0.444776119 154.2000,0.447761194 156.3000,0.449253731 158.4000,0.452238806 160.5000,0.456716418
        162.6000,0.459701493 164.7000,0.461940299 166.8000,0.465671642 168.9000,0.468656716 189.9000,0.494029851 192.0000,0.497014925 194.1000,0.500000000
        196.2000,0.502985075 198.3000,0.504477612 200.4000,0.507462687 202.5000,0.509701493 204.6000,0.511940299 206.7000,0.514925373 208.8000,0.517164179
        210.9000,0.519402985 213.0000,0.522388060 215.1000,0.523880597 217.2000,0.526865672 219.3000,0.529850746 221.4000,0.532089552 223.5000,0.535074627
        225.6000,0.537313433 227.7000,0.540298507 229.8000,0.541791045 250.8000,0.564179104 252.9000,0.566417910 255.0000,0.567910448 257.1000,0.570149254
        259.2000,0.572388060 261.3000,0.574626866 263.4000,0.576119403 265.5000,0.578358209 267.6000,0.580597015 269.7000,0.582835821 271.8000,0.584328358
        273.9000,0.586567164 276.0000,0.588805970 278.1000,0.591044776 280.2000,0.592537313 282.3000,0.594776119 284.4000,0.597014925 286.5000,0.599253731
        288.6000,0.600746269 290.7000,0.602985075 309.6000,0.620149254 311.7000,0.622388060 313.8000,0.623134328 315.9000,0.625373134 318.0000,0.626865672
        320.1000,0.629104478 322.2000,0.629850746 324.3000,0.632089552 326.4000,0.634328358 328.5000,0.635820896 330.6000,0.637313433 332.7000,0.639552239
        334.8000,0.641791045 336.9000,0.643283582 339.0000,0.644776119 341.1000,0.646268657 343.2000,0.648507463 345.3000,0.650746269 347.4000,0.651492537
        349.5000,0.653731343 370.5000,0.669402985 372.6000,0.671641791 374.7000,0.673134328 376.8000,0.674626866 378.9000,0.676119403 381.0000,0.677611940
        383.1000,0.679104478 385.2000,0.680597015 387.3000,0.682089552 389.4000,0.683582090 391.5000,0.685074627 393.6000,0.686567164 395.7000,0.688059701
        397.8000,0.689552239 399.9000,0.691044776 402.0000,0.693283582 404.1000,0.694029851 406.2000,0.696268657 408.3000,0.697761194 410.4000,0.700000000
        429.3000,0.711940299 431.4000,0.713432836 433.5000,0.714925373 435.6000,0.716417910 437.7000,0.717910448 439.8000,0.718656716 441.9000,0.720895522
        444.0000,0.721641791 446.1000,0.722388060 448.2000,0.724626866 450.3000,0.726119403 452.4000,0.727611940 454.5000,0.728358209 456.6000,0.729850746
        458.7000,0.732089552 460.8000,0.732835821 462.9000,0.734328358 465.0000,0.735820896 467.1000,0.737313433 469.2000,0.738805970 490.2000,0.751492537
        492.3000,0.752985075 494.4000,0.753731343 496.5000,0.755223881 498.6000,0.756716418 500.7000,0.757462687 502.8000,0.758208955 504.9000,0.759701493
        507.0000,0.761940299 509.1000,0.762686567 511.2000,0.763432836 513.3000,0.764925373 515.4000,0.766417910 517.5000,0.767164179 519.6000,0.768656716
        521.7000,0.770149254 523.8000,0.771641791 525.9000,0.773134328 528.0000,0.773880597 530.1000,0.775373134 549.0000,0.785820896 551.1000,0.787313433
        553.2000,0.788059701 555.3000,0.789552239 557.4000,0.790298507 559.5000,0.791044776 561.6000,0.791791045 563.7000,0.793283582 565.8000,0.794776119
        567.9000,0.796268657 570.0000,0.797014925 572.1000,0.798507463 574.2000,0.799253731 576.3000,0.800746269 578.4000,0.801492537 580.5000,0.802985075
        582.6000,0.804477612 584.7000,0.805223881 586.8000,0.805970149 588.9000,0.806716418 591.0000,0.808208955 600.0000,0.813000000
        """,
    ),
}


def exterior_options_from_args(args):
    dimensions = {
        "tube_radius_m": args.chamber_radius_mm,
        "inlet_radius_m": args.inlet_radius_mm,
        "outlet_radius_m": args.outlet_radius_mm,
        "height_above_m": args.height_above_mm,
        "height_below_m": args.height_below_mm,
    }
    rectangular_args = (*dimensions.values(), args.gas_axial_cells, args.gas_direction,
                        args.gas_flow_l_min, args.gas_flow_reference_temp_c, args.inlet_velocity_m_s)
    if not args.external_domain:
        if any(value is not None for value in (*rectangular_args, args.gas_domain, args.gas_radius_ratio,
                                                args.gas_radial_cells, args.gas_angular_refinement)):
            raise ValueError("Gas-domain options require --external-domain.")
        return None

    old_geometry = args.gas_domain == "spherical" or (args.gas_domain is None and args.gas_radius_ratio is not None)
    if old_geometry:
        if any(value is not None for value in rectangular_args):
            raise ValueError("Chamber, opening and axial-grid options require --gas-domain rectangular.")
        defaults = ExteriorFlowOptions()
        values = {"radius_ratio": args.gas_radius_ratio, "radial_cells": args.gas_radial_cells,
                  "angular_refinement": args.gas_angular_refinement}
        return replace(defaults, **{key: value for key, value in values.items() if value is not None})

    if args.gas_radius_ratio is not None:
        raise ValueError("--gas-radius-ratio applies to --gas-domain spherical.")
    values = {key: value * 1e-3 for key, value in dimensions.items() if value is not None}
    flow_m3_s = args.gas_flow_l_min * 1e-3 / 60 if args.gas_flow_l_min is not None else None
    velocity = args.inlet_velocity_m_s if args.inlet_velocity_m_s is not None else args.gas_velocity
    settings = {"radial_cells": args.gas_radial_cells, "axial_cells": args.gas_axial_cells,
                "angular_refinement": args.gas_angular_refinement, "flow_m3_s": flow_m3_s,
                "direction": args.gas_direction, "inlet_velocity_m_s": velocity,
                "flow_reference_K": (None if args.gas_flow_reference_temp_c is None
                                     else args.gas_flow_reference_temp_c + 273.15)}
    values.update({key: value for key, value in settings.items() if value is not None})
    return RectangularGasOptions(**values)


def cli():
    parser = argparse.ArgumentParser(description="Single-pellet drying and axisymmetric magnetite oxidation.")
    parser.add_argument("--mode", choices=("oxidation", "drying"), default="oxidation",
                        help="choose magnetite oxidation (default) or drying")
    parser.add_argument("--threads", type=int, default=DEFAULT_SOLVER_THREADS,
                        help="thread budget for a single case (default: 8)")
    parser.add_argument("--sparse-solver", choices=("auto", "superlu", "pardiso"), default="auto",
                        help="auto uses multithreaded PARDISO for large sparse systems when available")
    gas = parser.add_argument_group("external gas domain")
    gas.add_argument("--external-domain", action="store_true", help="couple the gas domain to the pellet")
    gas.add_argument("--gas-domain", choices=("rectangular", "spherical"),
                     help="gas-domain shape (default rectangular with --external-domain)")
    gas.add_argument("--gas-radial-cells", type=int,
                     help="radial layers near the pellet, including the transition in the rectangular domain")
    gas.add_argument("--gas-angular-refinement", type=int,
                     help="target angular refinement of the gas mesh relative to the pellet")
    gas.add_argument("--mesh-only", action="store_true", help="export the meshes without solving the flow or pellet")
    gas.add_argument("--gas-radius-ratio", type=float, help="spherical domain outer radius in pellet radii")
    gas.add_argument("--gas-axial-cells", type=int,
                     help="axial cells from the pellet centre to each end (default: geometry-adaptive)")
    gas.add_argument("--chamber-radius-mm", type=float, help="inside cylinder radius in mm")
    gas.add_argument("--inlet-radius-mm", type=float, help="circular inlet opening radius in mm")
    gas.add_argument("--outlet-radius-mm", type=float, help="circular outlet opening radius in mm")
    gas.add_argument("--height-above-mm", type=float, help="axial distance from the pellet centre to the upper end")
    gas.add_argument("--height-below-mm", type=float, help="axial distance from the pellet centre to the lower end")
    gas.add_argument("--gas-direction", choices=("up", "down"), help="direction from inlet to outlet")
    inlet_driver = gas.add_mutually_exclusive_group()
    inlet_driver.add_argument("--gas-flow-l-min", type=float, help="volume flow rate in litres per minute")
    inlet_driver.add_argument("--inlet-velocity-m-s", type=float, help="area-mean inlet velocity in m/s")
    gas.add_argument("--gas-flow-reference-temp-c", type=float, help="temperature at which the stated volume flow is measured")
    dry = parser.add_argument_group("single-pellet drying")
    dry.add_argument("--drying-model", choices=("axisymmetric", "radial"), default="axisymmetric",
                     help="two-dimensional axisymmetric finite volumes (default), or the V6.4 radial wet core")
    dry.add_argument("--drying-surface-transfer", choices=("auto", "reference-film", "resolved"), default="auto",
                     help="gas-side drying boundary. Auto uses reference-film on the rectangular domain.")
    dry.add_argument("--drying-case", choices=("all", "custom", "A", "B", "C"), default="all",
                     help="all runs the default pellet and A/B/C. Overrides apply to the custom case.")
    dry.add_argument("--density-source", choices=("specimen", "bed"), default="specimen",
                     help="A/B/C density from specimen mass and diameter (default), or packed-bed composition")
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--diameter-mm", type=float, help="pellet diameter in mm")
    size.add_argument("--pellet-radius-mm", type=float, help="pellet radius in mm")
    dry.add_argument("--initial-water", type=float, help="wet-basis mass fraction, e.g. 0.08 for 8 wt%%")
    dry.add_argument("--dry-density", type=float, help="dry pellet mass per pellet volume (kg/m³)")
    dry.add_argument("--initial-temp-c", type=float)
    dry.add_argument("--gas-temp-c", type=float)
    dry.add_argument("--gas-velocity", type=float, help="gas velocity (m/s)")
    dry.add_argument("--humidity-ratio", type=float, help="kg vapour per kg dry air")
    dry.add_argument("--pressure-pa", type=float, help="absolute gas pressure (Pa)")
    dry.add_argument("--critical-water", type=float, help="transition start (kg water/m³ pellet)")
    dry.add_argument("--transition-end-water", type=float, help="transition end (kg water/m³ pellet)")
    dry.add_argument("--reynolds", type=float, help="prescribed Reynolds number")
    dry.add_argument("--alpha", type=float, help="film transfer correction factor")
    dry.add_argument("--beta", type=float, help="ratio of molecular to effective diffusivity")
    dry.add_argument("--darcy-coefficient", type=float, help="pressure-driven transport coefficient (s), 0 disables it")
    dry.add_argument("--emissivity", type=float)
    dry.add_argument("--radiation-temp-c", type=float)
    dry.add_argument("--radial-cells", type=int)
    axis_defaults = AxisymmetricDryingOptions()
    dry.add_argument("--angular-cells", type=int,
                     help="pellet angular volumes (48 with a rectangular gas domain, otherwise 12)")
    dry.add_argument("--transfer-asymmetry", type=float, default=axis_defaults.transfer_asymmetry,
                     help="surface transfer multiplier amplitude in [0, 1); 0 gives a symmetric boundary")
    dry.add_argument("--liquid-diffusivity", type=float, default=axis_defaults.liquid_diffusivity_m2_s,
                     help="maximum effective liquid diffusivity in m²/s")
    dry.add_argument("--phase-change-coefficient", type=float, default=axis_defaults.phase_change_coefficient_s_inv,
                     help="volumetric evaporation coefficient in 1/s")
    dry.add_argument("--front-water-fraction", type=float, default=axis_defaults.front_water_fraction,
                     help="local W/W0 level used to locate the axisymmetric drying front")
    dry.add_argument("--end-s", type=float)
    dry.add_argument("--output-step-s", type=float)
    dry.add_argument("--max-step-s", type=float)
    dry.add_argument("--output", type=Path)
    dry.add_argument("--front-times-s", type=float, nargs="+",
                     help="times for the wet-front cross sections in seconds")
    dry.add_argument("--no-plots", action="store_true")
    add_oxidation_arguments(parser)
    args = parser.parse_args()

    try:
        if args.pellet_radius_mm is not None:
            args.diameter_mm = 2.0 * args.pellet_radius_mm
        args.exterior = exterior_options_from_args(args)
        if args.exterior is not None:
            args.exterior.validate()
        rectangular = isinstance(args.exterior, RectangularGasOptions)
        if args.mesh_only and not rectangular:
            raise ValueError("--mesh-only requires --external-domain with a rectangular gas domain.")
        if args.angular_cells is None:
            args.angular_cells = RECTANGULAR_PELLET_ANGULAR_CELLS if rectangular else axis_defaults.angular_cells
        if rectangular and args.radial_cells is None:
            args.radial_cells = RECTANGULAR_PELLET_RADIAL_CELLS
        if args.drying_surface_transfer == "resolved" and (
                args.mode != "drying" or args.drying_model != "axisymmetric" or args.exterior is None):
            raise ValueError("--drying-surface-transfer resolved requires axisymmetric drying with --external-domain.")
        run = drying_cli if args.mode == "drying" else oxidation_cli
        if args.mesh_only:
            run(args)
        else:
            with solver_resources(args.threads, args.sparse_solver):
                run(args)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    cli()
