"""AIFS  vs ECMWF IFS, same start time: two figures, two panels each.
The IFS forecast is downloaded from ECMWF open data (CC BY 4.0) the first time; needs internet.
"""
import argparse, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as tri
from matplotlib.colors import BoundaryNorm, ListedColormap
import cartopy.crs as ccrs
import cartopy.feature as cfeature

REGION = (33, 72, -15, 40)                     # lat_min, lat_max, lon_min, lon_max (Europe)
PROJ = DATA = ccrs.PlateCarree()
LON, LAT = np.meshgrid(np.arange(-20, 45.01, 0.25), np.arange(28, 77.01, 0.25))

# ECMWF- colorbars 
T_LEVELS = np.arange(-24, 29, 4)               # degC (13 bins + below/above)
T_COLORS = ["#4b0082", "#6a0dad", "#3c3cdc", "#1e78ff", "#50b4ff", "#a0dcff", "#c8f0e6",
            "#78c878", "#2da02d", "#f0f064", "#ffc832", "#ff8c1e", "#f03c1e", "#b4001e", "#780050"]
P_LEVELS = [0.5, 2, 4, 10, 25, 50, 100, 250]   # mm in 6 h (7 bins + above)
P_COLORS = ["#b4f0fa", "#4bb4f0", "#0050c8", "#14a014", "#ffd700", "#ff8c00", "#dc0000", "#a000c8"]


#load data from IFS fields
def to_n320(field):
    """0.25 deg open-data field same as the initial conditions)."""
    import earthkit.regrid as ekr
    v = np.roll(field.to_numpy(), -field.shape[1] // 2, axis=1)
    return ekr.interpolate(v, {"grid": (0.25, 0.25)}, {"grid": "N320"})


def get_ifs(init, leads, cache):
    import earthkit.data as ekd
    from ecmwf.opendata import Client
    os.makedirs(cache, exist_ok=True)
    target = os.path.join(cache, f"ifs_{init:%Y%m%d%H}_steps{'-'.join(map(str, leads))}.grib2")
    if not os.path.exists(target):
        Client(source="ecmwf", model="ifs").retrieve(
            date=init.strftime("%Y-%m-%d"), time=init.hour, type="fc",
            step=leads, param=["2t", "msl", "tp"], target=target)
    return {(f.metadata("shortName"), int(f.metadata("step"))): to_n320(f)
            for f in ekd.from_source("file", target)}


def aifs_step(out, valid):
    f = os.path.join(out, "steps", f"aifs_{valid.astype(object):%Y%m%d%H}.npz")
    if not os.path.exists(f):
        raise SystemExit(f"{f} not found: is this valid time inside your forecast?")
    return dict(np.load(f))


# ---------- plotting ----------
def two_panel(fields, kind, title, out_png, lon, lat):
    """fields: [(name, main_field, msl_Pa), ...] on the N320 points."""
    sel = (lat > REGION[0] - 8) & (lat < REGION[1] + 8) & (lon > REGION[2] - 8) & (lon < REGION[3] + 8)
    T = tri.Triangulation(lon[sel], lat[sel])
    rg = lambda x: tri.LinearTriInterpolator(T, x[sel])(LON, LAT)

    if kind == "t2m":
        cmap, levels, label = ListedColormap(T_COLORS[1:-1]), T_LEVELS, "2 m temperature (°C)"
        cmap.set_under(T_COLORS[0]); cmap.set_over(T_COLORS[-1]); extend = "both"
    else:
        cmap, levels, label = ListedColormap(P_COLORS[:-1]), P_LEVELS, "precipitation in the last 6 h (mm)"
        cmap.set_over(P_COLORS[-1]); extend = "max"
    norm = BoundaryNorm(levels, cmap.N)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.3), layout="constrained",
                             subplot_kw={"projection": PROJ})
    for ax, (name, main, msl) in zip(axes, fields):
        ax.set_extent([REGION[2], REGION[3], REGION[0], REGION[1]], crs=DATA)
        val = rg(main) - 273.15 if kind == "t2m" else rg(main)
        cf = ax.contourf(LON, LAT, val, levels=levels, cmap=cmap, norm=norm, extend=extend, transform=DATA)
        ax.coastlines("50m", linewidth=0.6)
        ax.add_feature(cfeature.BORDERS.with_scale("50m"), linestyle=":", linewidth=0.4)
        cs = ax.contour(LON, LAT, rg(msl) / 100, levels=np.arange(940, 1061, 5),
                        colors="k", linewidths=0.6, transform=DATA)
        ax.clabel(cs, fontsize=7, fmt="%d", inline_spacing=2)
        ax.set_title(name, fontsize=11, loc="left", pad=3)

    cb = fig.colorbar(cf, ax=axes, orientation="horizontal", shrink=0.6, aspect=45, pad=0.02,
                      ticks=levels, spacing="uniform", format="%g")
    cb.set_label(f"{label};  black contours: sea-level pressure (hPa)", fontsize=9)
    cb.ax.tick_params(labelsize=8)
    fig.suptitle(title, fontsize=12, fontweight="normal")
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_png)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="aifs_output")
    ap.add_argument("--valid", default="2027-01-01T00")
    a = ap.parse_args()

    valid = np.datetime64(a.valid, "h")
    d = aifs_step(a.out, valid)
    init = d["init"].astype("datetime64[h]")[()]
    lead = int((valid - init) / np.timedelta64(1, "h"))
    lat, lon = d["lat"], (d["lon"] + 180) % 360 - 180

    # AIFS 6-h precipitation (convert if the run stored a running total)
    tp_aifs = d["tp"]
    try:
        prev = aifs_step(a.out, valid - np.timedelta64(6, "h"))["tp"]
        if np.all(tp_aifs >= prev - 1e-9):
            tp_aifs = tp_aifs - prev
    except SystemExit:
        pass
    ifs = get_ifs(init.astype(object), [lead - 6, lead], os.path.join(a.out, "ecmwf_cache"))
    tp_ifs = ifs[("tp", lead)] - ifs[("tp", lead - 6)]          # IFS: running total since the start

    when = f"valid {str(valid).replace('T', ' ')} UTC  |  start {str(init).replace('T', ' ')} UTC (+{lead} h)"
    tag = f"{valid.astype(object):%Y%m%d%H}"
    two_panel([("AIFS ", d["2t"], d["msl"]), ("IFS ", ifs[("2t", lead)], ifs[("msl", lead)])],
              "t2m", f"2 m temperature and sea-level pressure- ECMWF  {when}",
              os.path.join(a.out, f"aifs_vs_ifs_t2m_{tag}.png"), lon, lat)
    two_panel([("AIFS ", tp_aifs * 1000, d["msl"]), ("IFS", tp_ifs * 1000, ifs[("msl", lead)])],
              "tp", f"6-hour precipitation and sea-level pressure- ECMWF   {when}",
              os.path.join(a.out, f"aifs_vs_ifs_tp_{tag}.png"), lon, lat)


if __name__ == "__main__":
    main()
