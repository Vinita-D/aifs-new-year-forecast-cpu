#!/bin/bash
# One-time setup on JET (needs internet). About 10-15 minutes.
set -e
if micromamba env list | grep -qw aifs; then
    echo "Environment aifs already exists: adding what is missing."
    micromamba install -q -y -n aifs -c conda-forge pip cartopy matplotlib
else
    micromamba create -q -y -c conda-forge -n aifs python=3.11 pip cartopy matplotlib
fi
RUN="micromamba run -n aifs"
$RUN pip install -q --index-url https://download.pytorch.org/whl/cpu torch==2.7.0
$RUN pip install -q "anemoi-inference[huggingface]==0.8.3" anemoi-graphs==0.6.4 torch-geometric==2.6.1 \
    anemoi-models==0.9.3 anemoi-utils==0.4.33 anemoi-datasets==0.5.26 earthkit-regrid==0.5.1 \
    ecmwf-opendata==0.3.29 "earthkit-data<1.0.0"
# remember where the environment python is (used by run_aifs.sbatch)
$RUN python -c "import sys; print(sys.executable)" > aifs_python.txt
echo "Python of the aifs environment: $(cat aifs_python.txt)"
echo "Setup done. Next: micromamba run -n aifs python run_aifs_cpu.py --download-only"
