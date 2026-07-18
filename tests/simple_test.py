import pybhc
import numpy as np
import xarray as xr

ssp = xr.Dataset(
    {"speed": xr.DataArray([1500., 1500.], dims="depth")},
    coords={"depth": ("depth", [0., 200.])},
)

run = pybhc.BHCRun(
    freq=250.0,
    source_depths=np.array([50.0]),
    receiver_depths=np.linspace(0., 200., 40),
    receiver_ranges=np.linspace(100., 10000., 99),
    ssp=ssp,
    run_type="coherent_TL",
)

result = run.execute()
print(result)
print("\nTL range:", result["transmission_loss"].values.min(), "to", result["transmission_loss"].values.max(), "dB")
