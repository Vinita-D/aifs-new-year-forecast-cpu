"""Plot the AIFS forecast steps saved by run_aifs_cpu.py.

  python plot_aifs.py      # -> aifs_output/maps/*.png and aifs_output/aifs_forecast.gif
"""
import argparse, glob, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as tri
from matplotlib.colors import BoundaryNorm
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# Same map as in the WCD paper
PROJ = ccrs.Orthographic(central_longitude=-5, central_latitude=10)
REGION = (15, 90, -80, 40)                 # lat_min, lat_max, lon_min, lon_max
DATA = ccrs.PlateCarree()

# Regular 0.5 degree grid used for plotting
LON, LAT = np.meshgrid(np.arange(-120, 90.1, 0.5), np.arange(-10, 89.6, 0.5))
PR_LEVELS = [0.2, 0.5, 1, 2, 5, 10, 20, 50]     # mm in 6 h


def load(f):
    d = dict(np.load(f))
    d["lon"] = (d["lon"] + 180) % 360 - 180
    return d


def regrid(d):
    """Interpolate the model points to the regular grid (avoids plotting artefacts)."""
    sel = (d["lat"] > -15) & (d["lon"] > -125) & (d["lon"] < 95)
    T = tri.Triangulation(d["lon"][sel], d["lat"][sel])
    f = lambda x: tri.LinearTriInterpolator(T, x[sel])(LON, LAT)
    t2m = f(d["2t"]) - 273.15                  # K -> degC
    msl = f(d["msl"]) / 100                    # Pa -> hPa
    pr = f(d["tp"]) * 1000 if "tp" in d else None   # m -> mm
    return t2m, msl, pr


def plot_step(d, out_png, region):
    t2m, msl, pr = regrid(d)
    la0, la1, lo0, lo1 = region

    fig, axes = plt.subplots(1, 2, figsize=(15, 5), layout="constrained",
                             subplot_kw={"projection": PROJ})
    for ax in axes:
        ax.set_extent([lo0, lo1, la0, la1], crs=DATA)
        ax.coastlines("50m", linewidth=0.6)
        ax.add_feature(cfeature.BORDERS.with_scale("50m"), linestyle=":", linewidth=0.4)
        cs = ax.contour(LON, LAT, msl, levels=np.arange(940, 1060, 4),
                        colors="0.2", linewidths=0.6, transform=DATA)
        ax.clabel(cs, fontsize=10, fmt="%d")

    cf = axes[0].contourf(LON, LAT, t2m, levels=np.arange(-24, 25, 2),
                          cmap="RdBu_r", extend="both", transform=DATA)
    fig.colorbar(cf, ax=axes[0], shrink=0.8, aspect=25, label="°C")
    axes[0].set_title("2 m temperature and sea-level pressure")

    if pr is not None:
        cmap = plt.get_cmap("YlGnBu", len(PR_LEVELS))
        norm = BoundaryNorm(PR_LEVELS, cmap.N, extend="max")
        pf = axes[1].contourf(LON, LAT, pr, levels=PR_LEVELS, cmap=cmap, norm=norm,
                              extend="max", transform=DATA)
        axes[1].contour(LON, LAT, t2m, levels=[0], colors="m", linewidths=0.9,
                        linestyles="--", transform=DATA)
        fig.colorbar(pf, ax=axes[1], shrink=0.6, aspect=25, label="mm")
        axes[1].set_title("Precipitation (last 6 h)  (dashed: 0 °C at 2 m)")

    init = d["init"].astype("datetime64[h]")
    valid = d["valid"].astype("datetime64[h]")
    lead = int((valid - init) / np.timedelta64(1, "h"))
    fig.suptitle("New Year's forecast with AIFS \n"
                 f"init {str(init).replace('T', ' ')} UTC, valid {str(valid).replace('T', ' ')} UTC  (+{lead} h)",
                 fontsize=15)
    fig.savefig(out_png, dpi=250, bbox_inches="tight")
    plt.close(fig)


def main(out="aifs_output", region=REGION):
    files = sorted(glob.glob(os.path.join(out, "steps", "aifs_*.npz")))
    if not files:
        raise SystemExit(f"No steps found in {out}/steps. Run the forecast first.")
    steps = [load(f) for f in files]

    # If rain only ever increases, it is a running total: convert to 6-hour amounts
    if len(steps) > 1 and all("tp" in d for d in steps) and \
            all(np.all(b["tp"] >= a["tp"] - 1e-9) for a, b in zip(steps, steps[1:])):
        for i in range(len(steps) - 1, 0, -1):
            steps[i]["tp"] = steps[i]["tp"] - steps[i - 1]["tp"]

    map_dir = os.path.join(out, "maps")
    os.makedirs(map_dir, exist_ok=True)
    pngs = []
    for f, d in zip(files, steps):
        png = os.path.join(map_dir, os.path.basename(f).replace(".npz", ".png"))
        plot_step(d, png, region)
        pngs.append(png)
        print("Saved", png, flush=True)

    if len(pngs) > 1:
        from PIL import Image
        frames = [Image.open(p).convert("RGB") for p in pngs]
        size = frames[0].size
        frames = [im.resize(size) for im in frames]
        gif = os.path.join(out, "aifs_forecast.gif")
        frames[0].save(gif, save_all=True, append_images=frames[1:], duration=700, loop=0)
        print("Saved", gif)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="aifs_output")
    ap.add_argument("--region", nargs=4, type=float, default=REGION)
    a = ap.parse_args()
    main(a.out, tuple(a.region))