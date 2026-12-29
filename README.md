# Running ECMWF's AI weather model AIFS on CPUs: a New Year's Eve forecast

Model: **AIFS Single 2.0**, ECMWF's machine-learning weather model, run **without a GPU** on one CPU node
of the University of Vienna HPC cluster (less than 200 GB memory).
Forecast for **1 January 2027, 00 UTC** (start 28 December 2026, 06 UTC, +90 h), compared with ECMWF's
physics-based model IFS from the same start time.
![2 m temperature: AIFS vs IFS](aifs_output/aifs_vs_ifs_t2m_2027010100.png)
![6-hour precipitation: AIFS vs IFS](aifs_output/aifs_vs_ifs_tp_2027010100.png)
## Interpretation
AIFS closely agrees with the IFS forecast on the big picture: a low-pressure system over northern Europe
(about 980 hPa in IFS, 985 hPa in AIFS).
IFS shows more local detail, such as colder mountains and patchier, sharper rain; AIFS is smoother, as expected.
Both show mild conditions in Central Europe (0 to 8 °C), warmer air over the Mediterranean (8 to 20 °C),
and below-zero temperatures in Norway and the Alps.
Rain is expected around Ireland, along the north Atlantic coast and on the Adriatic coast of the Balkans,
with a drier Mediterranean and most of Greece dry.

- **Model:** AIFS Single 2.0 (a graph neural network with a transformer processor, about 250 million parameters, PyTorch),
  run with ECMWF's `anemoi-inference`. The weights come from Hugging Face: `ecmwf/aifs-single-2.0`.
- **Initial conditions:** ECMWF open data (IFS analysis fields, 13 pressure levels plus surface and soil fields),
  interpolated to the model grid (N320, about 31 km). Start time: `<YYYY-MM-DD HH> UTC`.
- **Forecast:** autoregressive 6-hour steps up to `+<NN> h`, so one model step is applied `<NN/6>` times.
- **No GPU:** AIFS normally needs the GPU-only
  so the checkpoint can be loaded, and switches the 16 attention layers to PyTorch's standard
  `scaled_dot_product_attention`. The forecast is runs on one large-memory CPU node (48 cores, 400 GB RAM) as a SLURM batch job.
- **Comparison:** the IFS forecast from the same start time, from ECMWF open data, interpolated to the same grid.



## Files
| File | What it does |
|---|---|
| `setup_on_jet.sh` | creates the micromamba environment (CPU PyTorch + anemoi) |
| `run_aifs_cpu.py` | downloads initial conditions, runs AIFS on CPU, saves every 6-hour step |
| `cpu_patch.py` | the CPU workaround (flash-attn placeholder + switch to PyTorch attention) |
| `run_aifs.sbatch` | SLURM job for one CPU node |
| `plot_aifs.py` | maps of every step and an animation |
| `plot_aifs_vs_ifs.py` | the two figures above (AIFS vs IFS) |
| `compare_ifs.py` | differences per lead time, and verification against the IFS analysis |

## How to reproduce
```bash
bash setup_on_jet.sh
micromamba run -n aifs python run_aifs_cpu.py --download-only   # latest initial conditions + model weights
sbatch run_aifs.sbatch                                          # forecast on a CPU node
micromamba run -n aifs python plot_aifs_vs_ifs.py               # figures (needs internet)
```

## Credits
- Adapted from the ECMWF / Destination Earth course *Machine Learning for Earth System Modelling*
  (notebook `m4/run_AIFS_v2.0`, https://github.com/ecmwf-training/2026-ml-esm-training, Apache-2.0).
- AIFS model: ECMWF. See the model card at https://huggingface.co/ecmwf/aifs-single-2.0 for the licence.
- Initial conditions and IFS forecasts: ECMWF open data, CC BY 4.0.
