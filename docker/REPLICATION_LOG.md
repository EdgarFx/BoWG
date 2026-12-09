---
venue: IROS
year: 2025
repo: EdgarFx__BoWG
url: https://github.com/EdgarFx/BoWG
commit: e5e2ced
paper: "Bag-of-Word-Groups (BoWG): A Robust and Efficient Loop Closure Detection Method Under Perceptual Aliasing"
languages: C++
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/run_demo.sh, docker/fetch_data.sh
base_image: ubuntu:22.04
gpu_required: "no"
data: downloaded New College + City Centre + Bicocca25b image sets with ground truth from the authors' public Google Drive (840 MB zips)
demo: runs the BoWG demo detector headless on New College, City Centre and Bicocca25b with the paper configs and reports precision, recall and per-image time
run_command: bash docker/fetch_data.sh <data> && docker build -t osrr/edgarfx__bowg:demo . && docker run --rm --cpus=3 -v <data>:/data:ro -v <out>:/out osrr/edgarfx__bowg:demo
result: success
result_detail: "5 runs, precision 100% everywhere; recall NC 93.99-94.23% (paper 94.23), CC 90.30-91.04% (paper 91.04), BI 71.27-72.01% (paper 72.39); 7-23 ms/image CPU (paper 8-19 ms)"
fixes: none needed in the code; Docker build from scratch; headless runner rewrites the hard-coded dataset paths of config/demo_*.yaml
image_size: 1.6 GB
build_minutes: 2
work_minutes: 25
date: "2026-12-07"
---

## Summary
BoWG builds cleanly on Ubuntu 22.04 (OpenCV 4.5.4, Boost) and its demo detector, run headless on
CPU with the authors' per-dataset configs and their public dataset/ground-truth package, reproduces
Table I of the paper: precision 100% on all three datasets and recall at 100% precision matching
the paper's values within 0-1 percentage point (exact match for New College and City Centre in
one of five runs). Per-image times are in the range of Table II. The RANSAC is seeded from the
clock, so recall varies slightly between runs (a few true positives).

## Repository
- C++ library (`src/BoWG`, `src/DVision`, `src/DUtils`), `demo/demo.cpp`, `src/Train_Voc/train_voc.cpp`.
- Vocabularies in `support_files/` (`bovisa_brief_k10L6.bin` used by the configs, ~1M words), BRIEF pattern.
- `config/demo_NC.yaml`, `demo_CC.yaml`, `demo_BI.yaml` with the paper's parameters, but hard-coded
  author paths (`/home/shawn/...`) for images, results and ground truth.
- No Dockerfile upstream, no tests. Optional VINS-Fusion integration lives in a separate repo
  (BoWG_VINS_Loop) and was not attempted.

## Steps
1. Read README, CMakeLists, demo.cpp and configs. The demo reads all images of `image_path`,
   queries after the first `dislocal`=70 images, writes `query: match` lines and computes
   precision/recall against `ground_truth.txt` (`query: id1,id2,...`). GUI is only used with `--gui`.
2. Dataset: the README's Google Drive folder is public. Listed it anonymously with
   `gdown.download_folder(skip_download=True, use_cookies=False)`: three zips
   (New_College.zip 286 MB, City_Centre.zip 286 MB, Bicocca.zip 269 MB) and downloaded them with
   `gdown --no-cookies` (about 3 minutes). Each contains `images/` (NC 1073 jpg, CC 1237 jpg,
   BI 1757 png = Bicocca25b at ~1 Hz) and `ground_truth.txt` (416 / 536 / 268 loop events).
   Wrapped in `docker/fetch_data.sh`.
3. `Dockerfile`: ubuntu:22.04 + build-essential, cmake, libopencv-dev, libboost-dev; copies the
   source dirs (not `.git`), builds Release with -j3. Built first time (only -Wsign-compare
   warnings), ~2 min including apt.
4. `docker/run_demo.sh`: for each dataset present under `/data`, copies `config/demo_<DS>.yaml`
   to `/out` with `image_path`/`results_path`/`gt_path` and `../support_files` rewritten, runs
   `./demo --config ...` from `/bowg/build`, parses Precision/Recall/time, prints a summary and
   `[demo] RESULT: PASS` if all datasets produced metrics.
5. Ran the full demo 5 times (`--cpus=3`) to measure run-to-run variance. The outputs of
   CC and BI differ between runs: `DUtils::Random::SeedRandOnce()` seeds `srand` from the clock
   for the RANSAC in the geometric check.

## Result
First run (host i7-11700KF, 16 threads; container limited to 3 CPUs; load average 4.2-4.6):
```
[demo] ===== New_College (1073 images) =====
time = 14.5141s
Loop Events Num: 416
True Positives: 391
False Positives: 0
Wrong Matching Num: 0
Precision: 100.00%
Recall: 93.99%
...
[demo] ===== summary =====
[demo]   New_College: precision=100.00% recall=93.99% total=14.5141s per_image=13.53ms
[demo]   City_Centre: precision=100.00% recall=90.49% total=20.0907s per_image=16.24ms
[demo]   Bicocca: precision=100.00% recall=71.64% total=12.7005s per_image=7.23ms
[demo] RESULT: PASS (3/3 datasets)
```

Five runs vs. paper (Table I recall at 100% precision; Table II average time per image, paper on
an Intel i9 @ 2.2 GHz). Our time is the demo's total wall time (including vocabulary loading) /
number of images; host load average 4.2 (runs 1-2) up to 13.8 (runs 4-5):

| Dataset | Recall, 5 runs (%) | Paper BoWG | Paper DBoW2 | ms/image (ours) | Paper BoWG ms | Paper DBoW2 ms |
|---|---|---|---|---|---|---|
| New College (1073) | 93.99, 93.99, 93.99, 94.23, 93.99 | 94.23 | 60.53 | 13.5-19.4 | 15.1 | 11.3 |
| City Centre (1237) | 90.49, 90.30, 90.67, 91.04, 90.30 | 91.04 | 59.63 | 16.2-23.0 | 18.6 | 12.5 |
| Bicocca25b (1757) | 71.64, 72.01, 71.64, 72.01, 71.27 | 72.39 | 60.07 | 7.2-10.9 | 8.3 | 6.3 |

Precision was 100.00% (0 false positives, 0 wrong matches) in all 15 dataset runs. The paper's
values are reached exactly for NC and CC (run 4); Bicocca stays 0.4-1.1 points below (192-193
vs. 194 TPs). Slower runs coincide with higher host load.

## How to reproduce
```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/EdgarFx__BoWG.git
cd EdgarFx__BoWG
bash docker/fetch_data.sh <data>          # gdown (installed in a venv if missing), ~840 MB of zips
docker build -t osrr/edgarfx__bowg:demo .
docker run --rm --cpus=3 -v <data>:/data:ro -v <out>:/out osrr/edgarfx__bowg:demo          # NC CC BI
docker run --rm --cpus=3 -v <data>:/data:ro -v <out>:/out osrr/edgarfx__bowg:demo NC       # one dataset
```
`<out>` receives `<DS>_config.yaml`, `<DS>_output.txt` (detected loops) and `<DS>_log.txt`.
Add `-u $(id -u):$(id -g)` to keep host ownership of the outputs.

## Limitations / notes
- Baselines (DBoW2, FAB-MAP, RTAB-MAP, BoWP, FILD++, ...) are not bundled and were not rerun;
  the table quotes the paper's numbers. iBoW-LCD is not in the paper.
- Only the operating point of the shipped configs is evaluated (recall at 100% precision);
  the PR curves of Fig. 7/8 (no temporal/geometric check, varying thresholds) were not regenerated.
- The ground truth comes from the authors' package; the demo counts a query as TP if its match is
  in the listed GT ids.
- Results are not deterministic (clock-seeded RANSAC); variance is ±1-3 true positives.
- The 10 Hz Bicocca25b scalability test (17,565 images), the pipe-environment experiment and the
  VINS-Fusion/EuRoC integration were not run. GUI mode (`--gui`) not tested (headless host).
