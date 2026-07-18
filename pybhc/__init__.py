from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np
import xarray as xr

from ._pybhc import BHCError, BHCRunError, BHCSetupError, _run_2d

__version__ = "0.1.0"
__all__ = [
    "BHCRun",
    "BoundaryCondition",
    "BHCError",
    "BHCSetupError",
    "BHCRunError",
]

_RUN_TYPE_CHARS: dict[str, str] = {
    "coherent_TL":   "C",
    "incoherent_TL": "I",
    "rays":          "R",
    "eigenrays":     "E",
    "arrivals":      "A",
}

_BC_CHARS: dict[str, str] = {
    "rigid":           "R",
    "vacuum":          "V",
    "acousto_elastic": "A",
}


@dataclass
class BoundaryCondition:
    """Acoustic boundary condition for the ocean surface or bottom.

    For type "rigid" and "vacuum" all other fields are unused.
    For type "acousto_elastic" the half-space parameters below are required.
    """
    type: str = "rigid"          # "rigid", "vacuum", or "acousto_elastic"
    speed: float = 1700.0        # compressional speed, m/s
    shear_speed: float = 0.0     # shear speed, m/s; 0.0 = fluid bottom
    density: float = 1.5         # g/cm³
    attenuation: float = 0.5     # dB/wavelength


class BHCRun:
    """A single bellhopcuda simulation run.

    All spatial inputs are in meters; frequency is in Hz.  Construct with
    all parameters, then call execute() to run the simulation.

    Parameters
    ----------
    freq : float
        Source frequency, Hz.
    source_depths : array_like
        Source depth(s), m.  In v0.1 pass a single-element array.
    receiver_depths : array_like
        Receiver depth grid, m.
    receiver_ranges : array_like
        Receiver range grid, m.
    ssp : xr.Dataset
        Sound speed profile.  Must have a "depth" coordinate (m) and a
        "speed" variable (m/s).  Optional variables: "density" (g/cm³),
        "attenuation" (dB/wavelength).  Missing variables default to
        1.0 g/cm³ and 0.0 dB/wavelength with a runtime warning.
    run_type : str
        One of "coherent_TL", "incoherent_TL", "rays", "eigenrays",
        "arrivals".  Default "coherent_TL".
    bathymetry : xr.DataArray or None
        Range-dependent seafloor depth.  Must have a "range" coordinate (m)
        and depth values (m), monotonically increasing in range.  If None a
        flat bottom at ssp.depth.max() is used.
    top_bc : BoundaryCondition or None
        Surface boundary condition.  Defaults to vacuum (pressure-release).
    bottom_bc : BoundaryCondition or None
        Bottom boundary condition.  Defaults to rigid.
    n_beams : int or None
        Number of launch beams.  If None bhc auto-estimates the count and
        spreads beams over its default angle range.  If set without
        beam_angles a fan from -80° to 80° is used automatically.
    beam_angles : array_like or None
        Explicit launch elevation angles in degrees (monotonically
        increasing).  Overrides n_beams if both are given.
    num_threads : int
        Worker threads passed to bhc.  -1 = all logical cores.
    max_memory : int
        Memory limit for bhc, bytes.  Default 4 GiB.
    """

    def __init__(
        self,
        freq: float,
        source_depths,
        receiver_depths,
        receiver_ranges,
        ssp: xr.Dataset,
        run_type: str = "coherent_TL",
        bathymetry: Optional[xr.DataArray] = None,
        top_bc: Optional[BoundaryCondition] = None,
        bottom_bc: Optional[BoundaryCondition] = None,
        n_beams: Optional[int] = None,
        beam_angles=None,
        num_threads: int = -1,
        max_memory: int = 4 * 1024 ** 3,
    ):
        if run_type not in _RUN_TYPE_CHARS:
            raise ValueError(
                f"Unknown run_type {run_type!r}. "
                f"Valid options: {list(_RUN_TYPE_CHARS)}"
            )

        self.freq            = float(freq)
        self.source_depths   = np.asarray(source_depths,   dtype=np.float64)
        self.receiver_depths = np.asarray(receiver_depths, dtype=np.float64)
        self.receiver_ranges = np.asarray(receiver_ranges, dtype=np.float64)
        self.ssp             = ssp
        self.run_type        = run_type
        self.bathymetry      = bathymetry
        self.top_bc          = top_bc     if top_bc     is not None else BoundaryCondition(type="vacuum")
        self.bottom_bc       = bottom_bc  if bottom_bc  is not None else BoundaryCondition(type="rigid")
        self.n_beams         = n_beams
        self.beam_angles     = None if beam_angles is None else np.asarray(beam_angles, dtype=np.float64)
        self.num_threads     = int(num_threads)
        self.max_memory      = int(max_memory)

    def execute(self) -> xr.Dataset:
        """Run the simulation and return an xr.Dataset.

        Returns
        -------
        xr.Dataset
            Variables: transmission_loss (dB, float32) and
            complex_pressure (complex64), both on a
            receiver_depth × receiver_range grid.
            Simulation inputs are preserved as dataset attributes.
        """
        # --- Extract and validate SSP -------------------------------------------
        ssp = self.ssp
        if "depth" not in ssp.coords:
            raise ValueError("SSP dataset must have a 'depth' coordinate")
        if "speed" not in ssp:
            raise ValueError("SSP dataset must have a 'speed' variable")

        ssp_z     = ssp.coords["depth"].values.astype(np.float64)
        ssp_c     = ssp["speed"].values.astype(np.float64)

        if "density" in ssp:
            ssp_rho = ssp["density"].values.astype(np.float64)
        else:
            warnings.warn(
                "SSP 'density' not provided; defaulting to 1.0 g/cm³",
                stacklevel=2,
            )
            ssp_rho = np.ones(len(ssp_z), dtype=np.float64)

        if "attenuation" in ssp:
            ssp_alpha = ssp["attenuation"].values.astype(np.float64)
        else:
            warnings.warn(
                "SSP 'attenuation' not provided; defaulting to 0.0 dB/wavelength",
                stacklevel=2,
            )
            ssp_alpha = np.zeros(len(ssp_z), dtype=np.float64)

        ocean_depth = float(ssp_z[-1])

        # ── Boundary conditions ───────────────────────────────────────────────
        top_bc = self.top_bc
        bot_bc = self.bottom_bc

        if top_bc.type not in _BC_CHARS:
            raise ValueError(
                f"Unknown top_bc type {top_bc.type!r}. "
                f"Valid options: {list(_BC_CHARS)}"
            )
        if bot_bc.type not in _BC_CHARS:
            raise ValueError(
                f"Unknown bottom_bc type {bot_bc.type!r}. "
                f"Valid options: {list(_BC_CHARS)}"
            )

        # ── Cast position arrays to match bhc's exact types ───────────────────
        # Pos->Sz and Pos->Rz are float* in bhc regardless of BHC_USE_FLOATS.
        # float32 precision is more than adequate for ocean depth values.
        src_z_f32  = self.source_depths.astype(np.float32)
        rcvr_z_f32 = self.receiver_depths.astype(np.float32)

        # ── Resolve beam specification ────────────────────────────────────────
        if self.beam_angles is not None:
            _beam_angles = self.beam_angles
            _n_beams     = 0  # ignored by C++ when explicit angles are provided
        elif self.n_beams is not None:
            # Generate a default fan; extsetup_rayelevations requires filled angles
            _beam_angles = np.linspace(-80.0, 80.0, self.n_beams)
            _n_beams     = 0
        else:
            _beam_angles = None
            _n_beams     = 0  # 0 → bhc auto-estimates count and angles

        # ── Optional bathymetry ───────────────────────────────────────────────
        _bathy_r = _bathy_z = None
        if self.bathymetry is not None:
            bathy = self.bathymetry
            if "range" not in bathy.coords:
                raise ValueError("bathymetry DataArray must have a 'range' coordinate")
            _bathy_r = bathy.coords["range"].values.astype(np.float64)
            _bathy_z = bathy.values.astype(np.float64)

        # ── Call C++ binding ──────────────────────────────────────────────────
        raw = _run_2d(
            self.freq,
            src_z_f32,
            rcvr_z_f32,
            self.receiver_ranges,
            ssp_z, ssp_c, ssp_rho, ssp_alpha,
            ocean_depth,
            _RUN_TYPE_CHARS[self.run_type],
            # top BC half-space params
            _BC_CHARS[top_bc.type],
            float(top_bc.speed), float(top_bc.shear_speed),
            float(top_bc.density), float(top_bc.attenuation),
            # bottom BC half-space params
            _BC_CHARS[bot_bc.type],
            float(bot_bc.speed), float(bot_bc.shear_speed),
            float(bot_bc.density), float(bot_bc.attenuation),
            self.num_threads,
            self.max_memory,
            _n_beams,
            _bathy_r,
            _bathy_z,
            _beam_angles,
        )
        # raw: complex64, shape (NRz, NRr)

        # ── TL — -20 log10(|p|) ───────────────────────────────────────────────
        tl = (-20.0 * np.log10(np.abs(raw))).astype(np.float32)

        # ── Determine reported n_beams for output attrs ───────────────────────
        if self.beam_angles is not None:
            reported_n_beams = len(self.beam_angles)
        elif self.n_beams is not None:
            reported_n_beams = self.n_beams
        else:
            reported_n_beams = "auto"

        # ── Wrap in xarray ────────────────────────────────────────────────────
        coords = {
            "receiver_depth": (
                ["receiver_depth"],
                self.receiver_depths,
                {"units": "m", "long_name": "Receiver Depth"},
            ),
            "receiver_range": (
                ["receiver_range"],
                self.receiver_ranges,
                {"units": "m", "long_name": "Receiver Range"},
            ),
        }

        return xr.Dataset(
            {
                "transmission_loss": xr.DataArray(
                    tl,
                    dims=["receiver_depth", "receiver_range"],
                    attrs={
                        "units":     "dB",
                        "long_name": "Relative Transmission Loss",
                        "note":      "-20*log10(|p|); relative to unit source pressure at 1 m",
                    },
                ),
                "complex_pressure": xr.DataArray(
                    raw,
                    dims=["receiver_depth", "receiver_range"],
                    attrs={
                        "units":     "normalized",
                        "long_name": "Complex Acoustic Pressure",
                        "note":      "Normalized: source pressure = 1 at 1 m",
                    },
                ),
            },
            coords=coords,
            attrs={
                "freq":          self.freq,
                "source_depth":  float(self.source_depths[0]),
                "ocean_depth":   ocean_depth,
                "run_type":      self.run_type,
                "n_beams":       reported_n_beams,
                "top_bc":        top_bc.type,
                "bottom_bc":     bot_bc.type,
                "bhc_version":   "v1.5",
                "pybhc_version": __version__,
            },
        )
