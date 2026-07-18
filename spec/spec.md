# pybhc — Python Bindings for bellhopcuda
## Project Spec v0.1 (DRAFT)

---

## 1. Project Overview

**What is this?**
Python bindings for [bellhopcuda](https://github.com/A-New-BellHope/bellhopcuda), the C++/CUDA port of the BELLHOP underwater acoustics ray tracer. The goal is to allow users to set up, run, and retrieve results from bellhopcuda entirely in Python with numpy arrays, without reading or writing any files.
The package also must be highly portable with straightforward pip installs. 

**Out of scope for v0.1:**
- Full 3D / Nx2D run modes (2D first, others later)
- CUDA support (CPU multithreaded only in v0.1, CUDA as a later optional extra)
- Exposing every bhc parameter (focus on the common-case API first)
- Support for runs besides *(incomplete — TODO: fill in)*

**Upstream version pinned to:** bellhopcuda v1.5

---

## 2. Repository Layout

```
pybhc/
├── extern/
│   ├── bellhopcuda/        # submodule, pinned to v1.5
│   └── pybind11/           # submodule
├── src/
│   └── pybhc.cpp           # pybind11 binding layer
├── pybhc/
│   └── __init__.py         # Python-side API, dataclasses, helpers
├── tests/
│   └── test_basic.py
├── spec/
│   └── spec.md             # this file
├── CMakeLists.txt
└── pyproject.toml
```

> **[CE]** Note: `CMakeLists.txt` currently references `src/pybhc.cpp` but the file on disk
> is `src/bybhc.cpp` (typo). One or the other needs to be fixed before the build works.

---

## 3. Build System

**Build backend:** `scikit-build-core` (bridges CMake and pip)

**CMake minimum version:** 3.27 (required by bellhopcuda)

**C++ standard:** C++17

**CUDA:** Disabled in v0.1. Controlled by a CMake option `PYBHC_ENABLE_CUDA=OFF` so it can be added later without restructuring.

**Key CMake targets:**
- `bellhopcxxlib` — the bellhopcuda shared library (built as part of the submodule)
- `pybhc` — the pybind11 extension module, links against `bellhopcxxlib`

**Python support:** 3.9+

**Platform support for v0.1:** Linux and macOS. Windows is planned and necessary in the long term, but lets get this running in linux first.

> **[CE]** The `real` scalar type in bellhopcuda defaults to `double` (unless the library is
> compiled with `BHC_USE_FLOATS`). However, some specific arrays — notably source depths
> (`Pos->Sz`) and receiver depths (`Pos->Rz`) — are `float*` regardless. NumPy dtypes in
> the binding layer need to match per-array, not uniformly. Worth deciding at build time
> whether to compile bhc with or without `BHC_USE_FLOATS` and locking that in.

---

## 4. Python API Design

### 4.1 Top-Level Entry Point

The primary interface is a `BHCRun` class that holds all parameters and produces results.

```python
import pybhc
import numpy as np
import xarray as xr

# --- Inputs ---

ssp = xr.Dataset(
    {
        "speed":       xr.DataArray([1500., 1490., 1480.], dims="depth", attrs={"units": "m/s"}),
        "density":     xr.DataArray([1.0,   1.0,   1.0  ], dims="depth", attrs={"units": "g/cm3"}),
        "attenuation": xr.DataArray([0.0,   0.0,   0.0  ], dims="depth", attrs={"units": "dB/wavelength"}),
    },
    coords={"depth": ("depth", [0., 100., 200.], {"units": "m"})},
    attrs={"long_name": "Sound Speed Profile"},
)

run = pybhc.BHCRun(
    freq             = 250.0,                        # Hz
    source_depths    = np.array([50.0]),             # meters
    receiver_depths  = np.linspace(0., 200., 100),   # meters
    receiver_ranges  = np.linspace(100., 10e3, 200), # meters
    ssp              = ssp,
    run_type         = "coherent_TL",
)

# --- Execute ---
result = run.execute()   # returns xr.Dataset

# --- Outputs ---
result["transmission_loss"]   # DataArray, shape (receiver_depth, receiver_range), dB
result["complex_pressure"]    # DataArray, shape (receiver_depth, receiver_range), complex64

# Simulation inputs are preserved as dataset attributes
result.attrs["freq"]           # 250.0
result.attrs["source_depth"]   # 50.0
result.attrs["run_type"]       # "coherent_TL"
```

### 4.2 Input Types

Scalar inputs are plain Python types. Array inputs that carry coordinate information
(SSP, bathymetry) are xarray objects. Simple position arrays are plain NumPy arrays;
all are in SI units (meters, Hz) with no unit conversion required from the caller.

| Parameter | Python type | Units | Notes |
|---|---|---|---|
| `freq` | `float` | Hz | |
| `source_depths` | `np.ndarray` (float64, 1D) | m | |
| `receiver_depths` | `np.ndarray` (float64, 1D) | m | |
| `receiver_ranges` | `np.ndarray` (float64, 1D) | m | |
| `ssp` | `xr.Dataset` | see §4.3 | depth coord in m |
| `bathymetry` | `xr.DataArray` or `None` | see §4.3 | flat rigid bottom if None |
| `top_bc` | `BoundaryCondition` or `None` | — | pressure-release if None |
| `bottom_bc` | `BoundaryCondition` or `None` | — | rigid if None |
| `run_type` | `str` | — | see mapping below |
| `n_beams` | `int` or `None` | — | auto-estimated if None |
| `beam_angles` | `np.ndarray` or `None` | degrees | auto if None |

**`run_type` mapping** — the bhc `RunType` string encodes several options in a 7-character
field. The remaining characters (beam type, source type, grid type, dimensionality) are
fixed internally for v0.1 as `"<mode>G RR  "` (geometric hat beams, point source,
rectilinear grid, 2D):

| `run_type` string | bhc `RunType[0]` | Description |
|---|---|---|
| `"coherent_TL"` | `'C'` | coherent pressure sum → TL field |
| `"incoherent_TL"` | `'I'` | intensity sum, smoother field → TL field |
| `"rays"` | `'R'` | ray geometry only (v0.1 output TBD) |
| `"eigenrays"` | `'E'` | rays connecting source to receivers (v0.1 output TBD) |
| `"arrivals"` | `'A'` | arrival times and amplitudes (v0.1 output TBD) |

All bhc unit flags (`RrInKm`, `rangeInKm`, etc.) are set internally by the wrapper.
The caller always provides meters.

### 4.3 Structured Input Types

#### Sound Speed Profile — `xr.Dataset`

The SSP is an `xr.Dataset` with a single `depth` coordinate (meters) and up to three
variables. Only `speed` is required; `density` and `attenuation` default to 1.0 g/cm³
and 0.0 dB/wavelength respectively if omitted.

```python
ssp = xr.Dataset(
    {
        "speed": xr.DataArray(
            [1500., 1490., 1480.],
            dims="depth",
            attrs={"units": "m/s", "long_name": "Compressional Sound Speed"},
        ),
        # optional:
        "density": xr.DataArray(
            [1.0, 1.0, 1.0],
            dims="depth",
            attrs={"units": "g/cm3"},
        ),
        "attenuation": xr.DataArray(
            [0.0, 0.0, 0.0],
            dims="depth",
            attrs={"units": "dB/wavelength"},
        ),
    },
    coords={"depth": ("depth", [0., 100., 200.], {"units": "m"})},
)
```

Internally maps to `ssp->z`, `ssp->alphaR`, `ssp->rho`, `ssp->alphaI` in bhc.
Range-dependent SSP (bhc "quad" mode) is deferred to v0.2.

**TBD: confirm that 1.0 g/cm³ and 0.0 dB/wavelength are acceptable defaults for
the intended use cases, or whether the wrapper should require them explicitly.**

#### Bathymetry — `xr.DataArray`

Bathymetry is a 1D `DataArray` giving seafloor depth as a function of range. If
`None`, a flat bottom at `ocean_depth = ssp.depth.max()` is assumed.

```python
bathymetry = xr.DataArray(
    [200., 185., 150.],
    coords={"range": ("range", [0., 5000., 10000.], {"units": "m"})},
    dims="range",
    attrs={"units": "m", "long_name": "Bathymetry (seafloor depth)"},
)
```

Bathymetry and boundary conditions are distinct concepts in bhc:
- **Bathymetry** (`extsetup_bathymetry`) — the geometric shape of the seafloor
- **Boundary condition** — what happens physically at that surface

Both must be set independently. The wrapper should set bathymetry from the
`DataArray` and boundary conditions from `BoundaryCondition` objects.

#### Boundary Conditions — `BoundaryCondition`

```python
@dataclass
class BoundaryCondition:
    type: str = "rigid"      # "rigid", "vacuum", or "acousto_elastic"
    # only used when type == "acousto_elastic":
    speed: float       = 1700.0   # compressional speed, m/s
    shear_speed: float = 0.0      # shear speed, m/s (0 = fluid)
    density: float     = 1.5      # g/cm³
    attenuation: float = 0.5      # dB/wavelength
```

Default top BC is `vacuum` (pressure-release surface). Default bottom BC is `rigid`.
These match bhc's defaults (`'V'` and `'R'`).

**TBD: confirm whether these three BC types are sufficient for the intended use cases.**

### 4.4 Output Types

`execute()` returns an `xr.Dataset` with receiver depth and receiver range as
coordinates. Simulation inputs are attached as dataset-level attributes so that a
saved result is fully self-describing.

```python
result = xr.Dataset(
    {
        "transmission_loss": xr.DataArray(
            tl_data,          # float32, shape (n_receiver_depths, n_receiver_ranges)
            dims=["receiver_depth", "receiver_range"],
            attrs={
                "units":     "dB",
                "long_name": "Relative Transmission Loss",
                "note":      "-20*log10(|p|); relative to unit source pressure at 1 m",
            },
        ),
        "complex_pressure": xr.DataArray(
            p_data,           # complex64, shape (n_receiver_depths, n_receiver_ranges)
            dims=["receiver_depth", "receiver_range"],
            attrs={
                "units":     "normalized",
                "long_name": "Complex Acoustic Pressure",
                "note":      "Normalized: source pressure = 1 at 1 m",
            },
        ),
    },
    coords={
        "receiver_depth": (
            ["receiver_depth"], rcvr_depths,
            {"units": "m", "long_name": "Receiver Depth"},
        ),
        "receiver_range": (
            ["receiver_range"], rcvr_ranges,
            {"units": "m", "long_name": "Receiver Range"},
        ),
    },
    attrs={
        # --- simulation inputs, for self-describing outputs ---
        "freq":               250.0,    # Hz
        "source_depth":       50.0,     # m  (first source; expand if NSz > 1 later)
        "ocean_depth":        200.0,    # m
        "run_type":           "coherent_TL",
        "n_beams":            512,      # actual count used (auto or user-specified)
        "top_bc":             "vacuum",
        "bottom_bc":          "rigid",
        "bhc_version":        "v1.5",
        "pybhc_version":      "0.1.0",
    },
)
```

**On TL units:** bhc returns complex pressure normalized to unit source pressure at 1 m.
There is no absolute source level in the model. `transmission_loss` is therefore
**relative TL in dB**, not dB re 1 µPa. Both variables are included in the result so
the caller can apply their own source level or phase information if needed. This is 
typical of propagation models, we only seek to characterize relative loss, not absolute 
pressure/level. Source characteristics are only included in this workflow to the extent
that bellhop needs them - for example, it does need to know where the source is, what its
freuqency is, and potentially if the source has directionality. These inputs only serve to
inform propagation.


**On internal array layout:** bhc returns `uAllSources` as a flat `complex64` array of
size `NSz × Ntheta × NRz × NRr`. In 2D with one source this is `[NRz × NRr]` row-major
(index `iz * NRr + ir`). The wrapper reshapes this to `(NRz, NRr)` before wrapping in
xarray. Arrivals and ray output types are out of scope for v0.1 but should be addable
as new Dataset variables without changing the TL interface.

### 4.5 Open API Questions

> **[CE]** All questions below have been answered by reading `bhc.hpp`, `api.cpp`, and the
> module source files. Original questions are preserved; answers are in sub-bullets.

- [x] What is the exact name/signature of the bhc init/setup/run functions?
  > The lifecycle is: `setup()` → (modify params) → `run()` → (read outputs) → `finalize()`.
  > All functions live in the `bhc::` namespace. Key signatures for 2D:
  > ```cpp
  > bool bhc::setup(const bhcInit&, bhcParams<false>&, bhcOutputs<false,false>&);
  > bool bhc::run(bhcParams<false>&, bhcOutputs<false,false>&);
  > void bhc::finalize(bhcParams<false>&, bhcOutputs<false,false>&);
  > bool bhc::echo(bhcParams<false>&);   // validate + print summary, optional
  > ```
  > `run()` may be called multiple times before `finalize()` if parameters are changed
  > between runs. `bhcInit` carries setup options (thread count, memory limit, file path,
  > callbacks); see section 4.6 below.

- [x] How does bhc represent the SSP internally — struct of arrays or array of structs?
  > Struct of arrays. `SSPStructure` holds separate fixed-size arrays for depth (`z`),
  > compressional speed (`alphaR`), density (`rho`), attenuation (`alphaI`), shear speed
  > (`betaR`, `betaI`), each of length up to `MaxSSP = 100001`. `NPts` tracks how many
  > points are in use. A `dirty` flag must be set to `true` after any manual edit to
  > trigger reprocessing on the next `run()`.

- [x] What does bhc return for TL — a flat float array? What shape/order?
  > See section 4.4 above. bhc returns `outputs.uAllSources`: a flat `complex float*`
  > (complex pressure, not dB). Shape for 2D rectilinear grid with one source:
  > `[NRz × NRr]`, row-major, index `iz * NRr + ir`. TL in dB = `-20 * log10(|p|)`.

- [x] What units does bhc expect for ranges — km or meters?
  > Mixed, and controlled per-array by boolean flags on the relevant struct. Summary for
  > the arrays relevant to 2D TL:
  >
  > | Array | Flag | Recommended wrapper behaviour |
  > |---|---|---|
  > | Receiver ranges `Pos->Rr` | `Pos->RrInKm` | Accept meters, set flag false |
  > | Beam bounding box `Beam->Box.x` | `Beam->rangeInKm` | Set in meters, flag false |
  > | 1D SSP depths `ssp->z` | none (always meters) | Accept meters directly |
  > | Bathymetry ranges | `bdinfo->bot.rangeInKm` | Accept meters, set flag false |
  >
  > The wrapper should accept meters everywhere and manage the flags internally.

- [x] How are errors/failures signaled from the C++ side — return codes, exceptions, stderr?
  > bhc catches all internal exceptions at the API boundary and returns `false` from
  > `setup()` / `run()`. Error messages are delivered via two callbacks set in `bhcInit`:
  > - `prtCallback` — print-file messages (verbose run summary); if null, written to a
  >   `.prt` file on disk
  > - `outputCallback` — terminal/fatal messages; if null, printed to stdout
  >
  > The pybind11 layer should install C++ lambdas for both callbacks that accumulate
  > messages into a string buffer, then raise a `BHCSetupError` or `BHCRunError` if the
  > function returned `false`. This way Python always sees an exception, never a silent
  > failure or unexpected stdout output.
  >
  > **Important:** when `FileRoot = nullptr` (no env file), `prtCallback` must not be null
  > — bhc will not write a `.prt` file and messages will be lost. The pybind11 layer must
  > always install a callback.

- [x] What is the `extsetup` function family — enumerate the ones relevant to 2D TL runs
  > Required for 2D TL:
  > - `extsetup_sz(params, N)` — allocate source depth slots, then fill `Pos->Sz[:]`
  > - `extsetup_rcvrdepths(params, N)` — allocate receiver depth slots, fill `Pos->Rz[:]`
  > - `extsetup_rcvrranges(params, N)` — allocate receiver range slots, fill `Pos->Rr[:]`
  >
  > Optional for 2D TL (auto-computed if omitted):
  > - `extsetup_rayelevations(params, N)` — explicit ray fan; skip to let bhc auto-estimate
  > - `extsetup_blocking(params, bool)` — default true (blocking); false for async
  >
  > Not needed for simple 2D TL (3D / special-case only):
  > `extsetup_sxsy`, `extsetup_rcvrbearings`, `extsetup_raybearings`, `extsetup_sbp`,
  > `extsetup_freqvec`, `extsetup_altimetry`, `extsetup_bathymetry`, `extsetup_trc`,
  > `extsetup_brc`, `extsetup_ssp_quad`, `extsetup_ssp_hexahedral`

- [x] Does bhc require explicit memory deallocation after a run?
  > Yes. `bhc::finalize()` must be called to free all internal allocations. bhc tracks its
  > own memory and will log a warning if any bytes are leaked at finalize time. Since
  > `run()` can be called many times before `finalize()`, the recommended Python lifecycle
  > is: one `setup()` per `BHCRun` object, many `run()` calls, one `finalize()` in
  > `__del__` or `__exit__`. See section 6.

### 4.6 `bhcInit` Fields Relevant to the Python API

> **[CE]** `bhcInit` is the struct passed to `setup()`. Its fields that matter for the
> Python binding:
>
> | Field | Type | Recommended Python exposure |
> |---|---|---|
> | `FileRoot` | `const char*` | Always `nullptr` (no file I/O); set internally |
> | `numThreads` | `int32_t` | Expose as `BHCRun(num_threads=-1)` constructor arg |
> | `maxMemory` | `size_t` | Expose as optional constructor arg; default 4 GiB |
> | `prtCallback` | fn ptr | Install internally; never expose to Python |
> | `outputCallback` | fn ptr | Install internally; never expose to Python |
> | `completedCallback` | fn ptr | Only useful in async mode; defer to later |
> | `gpuIndex` | `int` | Defer to CUDA support milestone |
> | `useRayCopyMode` | `bool` | Advanced; expose as optional kwarg or omit v0.1 |

---

## 5. Error Handling

**Philosophy:** all bhc errors should surface as Python exceptions, never silent failures or return codes that the caller has to check.

**Proposed exception hierarchy:**
```python
class BHCError(Exception): pass
class BHCSetupError(BHCError): pass   # bad parameter values
class BHCRunError(BHCError): pass     # failure during ray trace
```

> **[CE]** bhc signals errors by returning `false` from API functions and delivering a
> message string via `outputCallback`. The pybind11 binding layer should:
> 1. Install a C++ lambda for `outputCallback` that writes into a `std::string` buffer
> 2. After every bhc API call, check the return value
> 3. If `false`, raise the appropriate Python exception with the buffered message as the
>    exception text
> 4. Clear the buffer after each call
>
> The `prtCallback` (verbose print-file output) can be handled separately — either
> discarded, written to Python logging, or exposed as a debug option. **TBD.**

---

## 6. Memory Management

bellhopcuda allocates internal arrays via its `extsetup` functions. The Python wrapper must ensure:

- bhc context is initialized before any setup calls
- bhc context is properly freed when the `BHCRun` object is garbage collected (use `__del__` or a context manager)
- numpy arrays returned from `result` either own their data (copy) or keep the bhc context alive (reference) — **TBD: decide which**

Recommendation for v0.1: copy all output data into numpy-owned arrays at `execute()` time, then free the bhc context. Simpler and safer, performance cost is acceptable for v0.1.

> **[CE]** Supporting the copy-on-execute recommendation: `uAllSources` for a typical 2D
> run (e.g. 200 receivers × 200 ranges × 1 source) is 200 × 200 × 8 bytes ≈ 320 KB.
> Copying is negligible. A context manager interface is also worth considering:
> ```python
> with pybhc.BHCRun() as run:
>     run.freq = 250.0
>     ...
>     result = run.execute()
> # finalize() called automatically on __exit__
> ```

---

## 7. Testing Strategy

**Test framework:** pytest

**v0.1 test cases:**
- Isovelocity flat-bottom 2D TL run — compare output shape and a spot-check value against known-good result from bellhopcuda CLI
- Bad parameter input raises `BHCSetupError`
- Object can be created and garbage collected without leaks (run under valgrind or similar)

**Reference outputs:** generate golden outputs from the bellhopcuda CLI using the same input parameters, store as `.npy` files in `tests/fixtures/`.

> **[CE]** The bellhopcuda CLI reads `.env` files and writes `.shd` files. bhc also
> exposes `bhc::writeout()` and `bhc::readout()` for reading/writing those binary files
> from C++. A convenient test workflow: write a known `.env` file, run the CLI to produce
> a `.shd`, then read that `.shd` into Python via `bhc::readout()` (or use an existing
> BELLHOP `.shd` reader) to generate the golden `.npy`. This avoids having to trust the
> CLI and the Python binding simultaneously. **TBD: confirm test workflow before
> implementing fixtures.**

---

## 8. Packaging and Distribution

**v0.1:** source distribution only (`pip install .` from a cloned repo with submodules). No PyPI upload yet.

> **[CE]** `pyproject.toml` currently has no `dependencies` key. With xarray as part of
> the API, the following should be added:
> ```toml
> [project]
> dependencies = ["numpy", "xarray"]
> ```

**Later:**
- Binary wheels via `cibuildwheel` on GitHub Actions for Linux/macOS/Windows
- Optional `[cuda]` extra that builds against CUDA toolkit if present
- PyPI release once API is stable

---

## 9. What Claude Code Should Do With This Spec

When starting a Claude Code session, point it at:
1. This spec file (`spec/spec.md`)
2. `extern/bellhopcuda/include/bhc/bhc.hpp`
3. `extern/bellhopcuda/include/bhc/structs.hpp`
4. `docs/bellhopcuda-api-overview.md` and `docs/example-2d-tl-run.md`

> **[CE]** The open API questions in section 4.5 have been answered. An implementation
> session should no longer need to re-read the bhc headers from scratch; the docs above
> contain the relevant details. However, it should still verify any struct field it writes
> to against `structs.hpp` before using it.

Ask it to:
1. Resolve any remaining **TBD** items with the user before writing code
2. Implement `src/pybhc.cpp` (pybind11 binding layer)
3. Implement `pybhc/__init__.py` (Python API layer)
4. Fix the `src/bybhc.cpp` vs `src/pybhc.cpp` filename discrepancy in `CMakeLists.txt`

Do not ask it to generate bindings before the TBDs are resolved — design decisions made
during implementation are hard to undo.

---

## 10. Implementation Status (as of 2026-07-18)

The core v0.1 implementation is complete and `pip install -e .` works on Linux.

### What is done

- `src/pybhc.cpp` — pybind11 binding layer wrapping the full bhc 2D lifecycle
- `pybhc/__init__.py` — `BHCRun`, `BoundaryCondition`, exception classes, xarray wrapping
- `CMakeLists.txt` — uses `ExternalProject_Add` to build bellhopcuda in its own CMake
  invocation (avoids submodule `CMAKE_SOURCE_DIR` issue without requiring a fork)
- `pyproject.toml` — `numpy` and `xarray` dependencies added
- One patch to the bellhopcuda submodule: `config/CMakeLists.txt` guards the clang-format
  git hook installer with `if(IS_DIRECTORY "${PROJECT_SOURCE_DIR}/.git")` so it is skipped
  when `.git` is a submodule file rather than a directory. All other submodule files are
  unmodified.

### Build notes

- bellhopcuda is statically linked into `_pybhc.so` — no bundled `.so` runtime dependency
- bellhopcuda build artifacts land in `extern/bellhopcuda/bin/` (its own CMake puts outputs
  in `${CMAKE_SOURCE_DIR}/bin`). This directory should be in `.gitignore`.
- The `static_assert(sizeof(bhc::real) == sizeof(double))` in `pybhc.cpp` guards against
  accidentally building with `BHC_USE_FLOATS`.
- Submodules must be initialized before `pip install` (`git submodule update --init --recursive`).

### Known implementation decisions

- **Flat-bottom geometry**: `extsetup_bathymetry` is always called even for a flat bottom,
  because the default geometry from `setup(FileRoot=nullptr)` has points at 5000 m which
  fails validation when the SSP only covers a shallower ocean.
- **Auto beam angles**: when `beam_angles=None` and `n_beams=None`, `alpha.n` is left
  as-is after `setup()` — the `Default()` call inside `setup()` already auto-estimates a
  valid count and fills the angles array. Do not override it to 0.
- **n_beams without beam_angles**: the Python layer generates `linspace(-80°, 80°, n_beams)`
  as explicit angles rather than trying to set only the count in the C++ struct.
- **Receiver depth precision**: `Pos->Rz` is `float*` in bhc regardless of `BHC_USE_FLOATS`;
  the Python layer casts `float64` receiver depths to `float32` before passing them.

---

## 11. Next Steps

### Immediate (needed to call v0.1 complete)

1. **Numerical validation** — run the isovelocity flat-bottom scenario through the
   bellhopcuda CLI (binaries in `cli-testing/bin/`) and compare TL values against
   `pybhc.BHCRun.execute()` output. The shapes and warnings are confirmed correct;
   actual pressure values have not been spot-checked against a reference yet.

2. **Test suite** — implement `tests/test_basic.py` per the strategy in §7:
   - Shape and dtype checks for a coherent TL run
   - Verify `BHCSetupError` is raised on bad input (e.g. empty source_depths)
   - Golden fixture comparison once CLI reference outputs are generated

3. **`.gitignore`** — add `extern/bellhopcuda/bin/` (build artifacts from ExternalProject)

### Near-term (v0.1 polish)

4. **macOS CI** — test the build on macOS; the ExternalProject approach should work
   unmodified but has not been verified.

5. **Upstream the submodule patch** — the `IS_DIRECTORY .git` guard in
   `extern/bellhopcuda/config/CMakeLists.txt` is a genuine bug fix for any user building
   bellhopcuda as a git submodule. Worth opening a PR against the upstream repo so we can
   eventually drop our local patch.

6. **`pip install` from a fresh clone** — verify the full workflow: `git clone --recursive`,
   `pip install .`, `import pybhc`. The editable install has been tested; a non-editable
   wheel install has not.

### Later (post v0.1)

7. **Binary wheels** via `cibuildwheel` on GitHub Actions — see §8. Requires verifying
   that the ExternalProject build works inside the `cibuildwheel` container environment.

8. **Ray / eigenray / arrivals output** — `run_type` "rays", "eigenrays", and "arrivals"
   are accepted by the Python API and dispatched to bhc correctly, but `execute()` always
   returns the `uAllSources` TL array regardless. These need their own output paths in
   `run_2d()` and corresponding `xr.Dataset` structures.

9. **Range-dependent SSP** — deferred to v0.2 per the original spec. The `extsetup_ssp_quad`
   path is already documented in `docs/`.

---

*[CE] = Claude edit. Sections 1–9 added 2026-05-09. Sections 10–11 added 2026-07-18.*
