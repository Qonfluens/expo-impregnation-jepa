# Image for one cross-validation fold on Scaleway Serverless Jobs
# (generate.py -> learn/run_cv.py -> learn/fit_stan_cv.R), see scaleway/README.md.
# Build from the repository root:
#   docker build -f scaleway/Dockerfile -t expo-jepa-cv .
# Any R image with rstan and posterior can serve as BASE (missing packages are installed).
ARG BASE=rocker/r-ver:4.5.2
FROM ${BASE}

RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-venv rclone ca-certificates libtbb12 \
    && rm -rf /var/lib/apt/lists/* \
    && install2.r --error --skipinstalled --ncpus -1 rstan StanHeaders posterior \
    && mkdir -p /opt/tbb && ln -s /usr/lib/x86_64-linux-gnu/libtbb.so.12 /opt/tbb/libtbb.so
# models compiled at run time by rstan need "libtbb.so" with the oneTBB (2021) symbols of
# the StanHeaders headers; RcppParallel's libtbb.so is a linker script to the older TBB 2019
ENV LD_LIBRARY_PATH=/opt/tbb
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir numpy scipy \
    && /opt/venv/bin/pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

WORKDIR /opt/expo
COPY . /opt/expo
# the Stan model is compiled at run time (about 1 min, 4 GB of RAM): not on the build machine
ENTRYPOINT ["/bin/sh", "/opt/expo/scaleway/entrypoint.sh"]
