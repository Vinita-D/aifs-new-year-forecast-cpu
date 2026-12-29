"""Compare your AIFS run  with ECMWF forecasts from the same start time.
"""
import argparse, glob, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.tri as tri, matplotlib.colors as mcolors

import earthkit.data as ekd, earthkit.regrid as ekr
from ecmwf.opendata import Client

REGION = (33, 72, -15, 40)
PR_LEVELS = [0.2, 0.5, 1, 2, 5, 10, 20, 50]


def load_steps(out):
    files = sorted(glob.glob(os.path.join(out, "steps", "aifs_*.npz")))
    if not files:
        raise SystemExit(f"No steps in {out}/steps: run the forecast first.")
    steps = [dict(np.load(f)) for f in files]
    if len(steps) > 1 and all(np.all(b["tp"] >= a["tp"] - 1e-9) for a, b in zip(steps, steps[1:])):
        for a, b in reversed(list(zip(steps, steps[1:]))):
            b["tp"] = b["tp"] - a["tp"]
    return steps


def to_n320(field):
    v = np.roll(field.to_numpy(), -field.shape[1] // 2, axis=1)
    return ekr.interpolate(v, {"grid": (0.25, 0.25)}, {"grid": "N320"})


def download(model, init, leads, cache):
    #ECMWF open-data forecast (model 'ifs' or 'aifs-single') from `init`, on the N320 grid
    target = os.path.join(cache, f"{model}_{init:%Y%m%d%H}.grib2")
    if not os.path.exists(target):
        Client(source="ecmwf", model=model).retrieve(
            date=init.strftime("%Y-%m-%d"), time=init.hour, type="fc",
            step=sorted(set([0] + leads)), param=["2t", "msl", "tp"], target=target)
    out = {}
    for f in ekd.from_source("file", target):
        out[(f.metadata("shortName"), int(f.metadata("step")))] = to_n320(f)
    return out


def analysis(valid, cache):
    target = os.path.join(cache, f"ifs_an_{valid:%Y%m%d%H}.grib2")
    if not os.path.exists(target):
        Client(source="ecmwf", model="ifs").retrieve(
            date=valid.strftime("%Y-%m-%d"), time=valid.hour, type="fc", step=0,
            param=["2t", "msl"], target=target)
    return {f.metadata("shortName"): to_n320(f) for f in ekd.from_source("file", target)}


def six_hour_tp(fc, lead):
    if ("tp", lead) not in fc or ("tp", lead - 6) not in fc:
        return None
    return (fc[("tp", lead)] - fc[("tp", lead - 6)]) * 1000.0  # m accumulated -> mm in 6 h


def scores(a, b, sel):
    d = a[sel] - b[sel]
    return float(np.nanmean(d)), float(np.sqrt(np.nanmean(d ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="aifs_output")
    ap.add_argument("--truth", action="store_true", help="verify against the IFS analysis")
    a = ap.parse_args()
    cmp_dir = os.path.join(a.out, "comparison"); os.makedirs(cmp_dir, exist_ok=True)
    cache = os.path.join(a.out, "ecmwf_cache"); os.makedirs(cache, exist_ok=True)

    steps = load_steps(a.out)
    init = steps[0]["init"].astype("datetime64[h]").item()
    leads = [int((s["valid"].astype("datetime64[h]") - steps[0]["init"].astype("datetime64[h]"))
                 / np.timedelta64(1, "h")) for s in steps]
    lat = steps[0]["lat"]; lon = np.where(steps[0]["lon"] > 180, steps[0]["lon"] - 360, steps[0]["lon"])
    sel = (lat >= REGION[0]) & (lat <= REGION[1]) & (lon >= REGION[2]) & (lon <= REGION[3])
    print(f"Your AIFS run: init {init:%Y-%m-%d %H} UTC, leads {leads[0]}-{leads[-1]} h")

    refs = {}
    for model, label in [("ifs", "IFS (physics)"), ("aifs-single", "official AIFS (ECMWF, GPU)")]:
        try:
            refs[label] = download(model, init, leads, cache); print("Downloaded", label)
        except Exception as e:
            print(f"Could not download {label}: {e}")
    if not refs:
        raise SystemExit("Nothing downloaded: open data may no longer hold this start time.")

    # ---- 1. Scores per lead time: your AIFS minus each reference ----
    rows, fig, axes = [], *plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    for label, fc in refs.items():
        res = {k: [] for k in ["2t_bias", "2t_rmse", "msl_bias", "msl_rmse"]}
        for s, L in zip(steps, leads):
            for var, scale in [("2t", 1.0), ("msl", 0.01)]:
                if (var, L) in fc:
                    b, r = scores(s[var] * scale, fc[(var, L)] * scale, sel)
                else:
                    b = r = np.nan
                res[f"{var}_bias"].append(b); res[f"{var}_rmse"].append(r)
        for ax, key in zip(axes.flat, res):
            ax.plot(leads, res[key], marker="o", label=f"your AIFS vs {label}")
        rows.append((label, res))
    titles = ["2 m temperature: mean difference (K)", "2 m temperature: RMS difference (K)",
              "sea-level pressure: mean difference (hPa)", "sea-level pressure: RMS difference (hPa)"]
    for ax, t in zip(axes.flat, titles):
        ax.set_title(t, fontsize=10); ax.axhline(0, color="grey", lw=0.5); ax.grid(alpha=0.3)
    for ax in axes[1]: ax.set_xlabel("lead time (h)")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Your AIFS run (CPU, JET) compared with ECMWF forecasts, Europe, init {init:%Y-%m-%d %H} UTC")
    fig.tight_layout(); p = os.path.join(cmp_dir, "difference_vs_lead_time.png")
    fig.savefig(p, dpi=130); plt.close(fig); print("Saved", p)

    print(f"\nAt the last step (+{leads[-1]} h), over Europe:")
    for label, res in rows:
        print(f"  vs {label:<28} 2 m T: bias {res['2t_bias'][-1]:+.2f} K, RMS {res['2t_rmse'][-1]:.2f} K | "
              f"MSLP: bias {res['msl_bias'][-1]:+.2f} hPa, RMS {res['msl_rmse'][-1]:.2f} hPa")

    # ---- 2. Precipitation maps at the last step ----
    import cartopy.crs as ccrs, cartopy.feature as cfeature
    L = leads[-1]; last = steps[-1]
    panels = [("your AIFS (CPU, JET)", last["tp"] * 1000.0)]
    panels += [(lab, six_hour_tp(fc, L)) for lab, fc in refs.items() if six_hour_tp(fc, L) is not None]
    wide = (lat >= REGION[0] - 2) & (lat <= REGION[1] + 2) & (lon >= REGION[2] - 2) & (lon <= REGION[3] + 2)
    T = tri.Triangulation(lon[wide], lat[wide])
    cmap = plt.get_cmap("YlGnBu", len(PR_LEVELS))
    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 6),
                             subplot_kw={"projection": ccrs.PlateCarree()})
    for ax, (lab, pr) in zip(np.atleast_1d(axes), panels):
        ax.set_extent([REGION[2], REGION[3], REGION[0], REGION[1]], crs=ccrs.PlateCarree())
        ax.coastlines(resolution="50m", linewidth=0.7); ax.add_feature(cfeature.BORDERS, linestyle=":", linewidth=0.5)
        pf = ax.tricontourf(T, pr[wide], levels=PR_LEVELS, cmap=cmap,
                            norm=mcolors.BoundaryNorm(PR_LEVELS, cmap.N), extend="max")
        ax.set_title(lab)
    fig.colorbar(pf, ax=axes, shrink=0.7, label="precipitation, last 6 h (mm)")
    valid = last["valid"].astype("datetime64[h]")
    fig.suptitle(f"6-h precipitation, valid {str(valid).replace('T', ' ')} UTC (+{L} h)")
    p = os.path.join(cmp_dir, "precipitation_last_step.png")
    fig.savefig(p, dpi=120, bbox_inches="tight"); plt.close(fig); print("Saved", p)

    # ---- 3. Optional: verify against the IFS analysis (after the valid times) ----
    if a.truth:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        models = {"your AIFS (CPU)": None, **refs}
        for lab in models:
            r2t, rmsl, Ls = [], [], []
            for s, Lh in zip(steps, leads):
                valid = s["valid"].astype("datetime64[h]").item()
                try:
                    an = analysis(valid, cache)
                except Exception as e:
                    print(f"No analysis for {valid}: {e}"); continue
                if lab == "your AIFS (CPU)":
                    t2, ms = s["2t"], s["msl"]
                elif ("2t", Lh) in models[lab]:
                    t2, ms = models[lab][("2t", Lh)], models[lab][("msl", Lh)]
                else:
                    continue
                r2t.append(scores(t2, an["2t"], sel)[1]); rmsl.append(scores(ms / 100, an["msl"] / 100, sel)[1]); Ls.append(Lh)
            axes[0].plot(Ls, r2t, marker="o", label=lab); axes[1].plot(Ls, rmsl, marker="o", label=lab)
        axes[0].set_title("RMSE 2 m temperature vs IFS analysis (K)"); axes[1].set_title("RMSE sea-level pressure vs IFS analysis (hPa)")
        for ax in axes: ax.set_xlabel("lead time (h)"); ax.grid(alpha=0.3)
        axes[0].legend(fontsize=8); fig.tight_layout()
        p = os.path.join(cmp_dir, "verification_vs_analysis.png"); fig.savefig(p, dpi=130); plt.close(fig)
        print("Saved", p)


if __name__ == "__main__":
    main()
