"""Run ECMWF AIFS Single v2.0 on CPU (no GPU, no flash-attn).
Adapted from the ECMWF/DestinE ML course notebook m4/run_AIFS_v2.0 (Apache-2.0).

Usage:
  python run_aifs_cpu.py --download-only     # fetch the LATEST initial conditions (needs internet)
  sbatch run_aifs.sbatch                    # run the forecast on a big JET node, then make the maps
Every 6-hour step is saved in aifs_output/steps/; plot_aifs.py draws them (maps + animation).
CLAUDE used to debug and produce various set of codes.
"""
import argparse, datetime, os, pickle, time
from collections import defaultdict
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--lead", type=int, default=12, help="forecast length in hours (multiple of 6)")
p.add_argument("--until", default=None, help="run until this valid time instead, e.g. 2027-01-01T00")
p.add_argument("--download-only", action="store_true")
p.add_argument("--out", default="aifs_output")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
IC_FILE = os.path.join(a.out, "initial_state.pkl")
if a.download_only and os.path.exists(IC_FILE):
    os.remove(IC_FILE)   # always fetch the newest initial conditions

# ---------- 1. Initial conditions from ECMWF open data ----------
if not os.path.exists(IC_FILE):
    import earthkit.data as ekd, earthkit.regrid as ekr
    from ecmwf.opendata import Client as OpendataClient
    ekd.config.set({"cache-policy": "user"})
    PARAM_SFC = ["10u", "10v", "2d", "2t", "msl", "skt", "sp", "tcw", "lsm", "z", "slor", "sdor", "sd"]
    PARAM_SOIL = ["vsw", "sot"]
    PARAM_WAVE = ["wmb", "h1012", "h1214", "h1417", "h1721", "h2125", "h2530", "mwd", "cdww", "mwp", "swh"]
    PARAM_PL = ["gh", "t", "u", "v", "q"]
    LEVELS = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50, 10]
    SOURCE = "ecmwf"
    DATE = OpendataClient(SOURCE).latest()
    print("Initial date:", DATE, flush=True)

    def get_open_data(param, levelist=[], **kw):
        fields = defaultdict(list)
        for date in [DATE - datetime.timedelta(hours=12), DATE]:
            for f in ekd.from_source("ecmwf-open-data", date=date, param=param, levelist=levelist, source=SOURCE, **kw):
                v = np.roll(f.to_numpy(), -f.shape[1] // 2, axis=1)
                v = ekr.interpolate(v, {"grid": (0.25, 0.25)}, {"grid": "N320"})
                name = f"{f.metadata('param')}_{f.metadata('levelist')}" if levelist else f.metadata("param")
                fields[name].append(v)
        return {k: np.stack(v) for k, v in fields.items()}

    fields = {}
    fields.update(get_open_data(PARAM_SFC, levtype="sfc"))
    fields.update(get_open_data(PARAM_WAVE, stream="wave"))
    soil = get_open_data(PARAM_SOIL, levelist=[1, 2])
    fields.update(get_open_data(PARAM_PL, levelist=LEVELS))
    mwd = np.deg2rad(fields.pop("mwd"))
    fields["cos_mwd"], fields["sin_mwd"] = np.cos(mwd), np.sin(mwd)
    for k, v in {"sot_1": "stl1", "sot_2": "stl2", "vsw_1": "swvl1", "vsw_2": "swvl2"}.items():
        fields[v] = soil[k]
    fields.pop("q_10", None); fields.pop("q_50", None)
    sea = fields["lsm"][0].flatten() == 0
    for k in ["sd", "swvl1", "swvl2"]:
        fields[k][:, sea] = np.nan
    for lev in LEVELS:
        fields[f"z_{lev}"] = fields.pop(f"gh_{lev}") * 9.80665
    with open(IC_FILE, "wb") as fh:
        pickle.dump(dict(date=DATE, fields=fields), fh)
    print("Saved initial conditions:", IC_FILE, flush=True)
if a.download_only:
    from huggingface_hub import snapshot_download
    snapshot_download("ecmwf/aifs-single-2.0")   # model weights (~1 GB), cached in ~/.cache/huggingface
    print("Downloaded the AIFS checkpoint. Now submit: sbatch run_aifs.sbatch")
    raise SystemExit

# ---------- 2. Load AIFS on CPU and run ----------
import torch
from cpu_patch import install_stub, use_sdpa
install_stub()
from anemoi.inference.runners.simple import SimpleRunner
torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count())))
os.environ.setdefault("ANEMOI_INFERENCE_NUM_CHUNKS", "16")

with open(IC_FILE, "rb") as fh:
    input_state = pickle.load(fh)
runner = SimpleRunner({"huggingface": "ecmwf/aifs-single-2.0"}, device="cpu")
print("Attention layers switched to SDPA:", use_sdpa(runner.model), flush=True)

if a.until:
    until = datetime.datetime.fromisoformat(a.until)
    a.lead = int((until - input_state["date"]).total_seconds() // 3600) // 6 * 6
print(f"Initial time {input_state['date']:%Y-%m-%d %H} UTC, lead time {a.lead} h ({a.lead // 6} steps)", flush=True)

KEEP = ["2t", "msl", "tp", "sf", "10u", "10v", "z_500", "tcc"]   # fields saved at every step
step_dir = os.path.join(a.out, "steps"); os.makedirs(step_dir, exist_ok=True)
t0 = time.time()
for state in runner.run(input_state=input_state, lead_time=a.lead):
    print(f"step valid {state['date']}  ({time.time()-t0:.0f} s)", flush=True)
    np.savez_compressed(os.path.join(step_dir, f"aifs_{state['date']:%Y%m%d%H}.npz"),
                        lat=state["latitudes"], lon=state["longitudes"],
                        init=np.datetime64(input_state["date"]), valid=np.datetime64(state["date"]),
                        **{k: state["fields"][k] for k in KEEP if k in state["fields"]})

# ---------- 3. Maps + animation ----------
import plot_aifs
plot_aifs.main(a.out)
