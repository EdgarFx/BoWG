# BoWG (IROS 2025) — loop-closure detector, built headless on Ubuntu 22.04 (OpenCV 4.5, Boost).
#
# Build:   docker build -t osrr/edgarfx__bowg:demo .
#
# Demo (headless, CPU-only): runs the BoWG demo detector on each dataset found under /data
# (New_College, City_Centre, Bicocca, as unzipped from the authors' public Google Drive folder),
# using the paper's per-dataset configs (config/demo_*.yaml with paths rewritten), and prints
# precision / recall / per-image time and a final "[demo] RESULT: PASS|FAIL" line.
#          bash docker/fetch_data.sh <data>          # gdown, ~1 GB of zips, unzipped into <data>
#          docker run --rm --cpus=3 -v <data>:/data -v <out>:/out osrr/edgarfx__bowg:demo
#          docker run --rm --cpus=3 -v <data>:/data -v <out>:/out osrr/edgarfx__bowg:demo NC   # one dataset (NC|CC|BI)
#
# Other entry points:
#          docker run --rm osrr/edgarfx__bowg:demo /bowg/build/demo --help
#          docker run --rm -v <imgs>:/imgs osrr/edgarfx__bowg:demo /bowg/build/train_voc /imgs /imgs/voc.bin

FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake libopencv-dev libboost-dev python3 \
    && rm -rf /var/lib/apt/lists/*

COPY CMakeLists.txt LICENSE /bowg/
COPY include /bowg/include
COPY src /bowg/src
COPY demo /bowg/demo
COPY config /bowg/config
COPY support_files /bowg/support_files
COPY docker /bowg/docker
WORKDIR /bowg
RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
    && cmake --build build -j3

WORKDIR /bowg/build
ENTRYPOINT ["bash", "/bowg/docker/run_demo.sh"]
CMD ["NC", "CC", "BI"]
