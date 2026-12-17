# Chronos-2 and TiDE on rented RTX 4090s (RunPod)

Each model trains three seeds. A seed gives the same model wherever and with whatever else it runs, so each seed gets
its own pod and the three run at the same time; the import on the Mac combines them and refuses a missing seed.

Every full run stops its own pod when it ends, whether it finished or failed, so the GPU is never billed after the run
(`runpodctl` and a key limited to that pod come installed on every pod). A stopped pod keeps `/workspace`, where the
results are saved; only its disk is billed, a few cents a day, until it's terminated (section 3).

| Model | Pods | Time per pod | GPU-hours |
|---|---|---|---|
| Chronos-2 (fine-tuned, plus the zero shot versions on seed 42's pod) | 3 | about 1.5 hours (17 Dec 2026) | about 4.5 |
| TiDE | 3 | about 6 to 9 hours (17 Dec 2026: the same 4090 ran an epoch 1.5 times faster on some machines than others) | about 18 to 27 |

Run the timing check on the pod you rent before leaving a long run, and set any time limit from it, well above the slowest estimate: a run stopped before it finishes keeps only the stages it has saved (TiDE saves each stage; Chronos-2 saves nothing until the end).

## 1. Rent a pod

RunPod → Pods → Deploy: **Secure Cloud**, **RTX 4090**, 1 GPU, the **RunPod Pytorch** template (any 2.x), container
disk 30 GB, "Start Jupyter Notebook" on, and under Storage **Add volume → Volume disk, 30 GB** (it mounts at `/workspace`). Without the volume disk, `/workspace` is erased when the pod stops itself, the results with it. When it's running: Connect → **Jupyter Lab**. Open a terminal in Jupyter Lab
for the commands below, and upload the three files from the Mac's `data/` folder (`gpu_input.csv.gz`,
`gpu_input.csv.gz.dates.csv`, `gpu_input.csv.gz.day_ahead.csv.gz`) into `/workspace/input` with the upload button.

## 2a. A Chronos-2 pod

```bash
cd /workspace && mkdir -p input
git clone --depth 1 -b plan-f https://github.com/osamasibair/GB-Power-Market-Forecasting-and-Trading-End-to-End-ML-Pipeline.git repo
pip install -q chronos-forecasting==2.3.2 pandas          # about a minute
cd repo
python src/chronos2.py --from-file /workspace/input/gpu_input.csv.gz --time-steps 5 --micro-tasks 2 --device cuda   # timing, about 3 minutes
```

If the timing run runs out of memory, use `--micro-tasks 1` (the same training, smaller pieces). Then the full run,
with this pod's seed (42, 1 or 2):

```bash
nohup sh -c "python src/chronos2.py --from-file /workspace/input/gpu_input.csv.gz --seeds 42 --micro-tasks 2 --device cuda \
    --to-file /workspace/chronos2_runs_42.csv.gz > /workspace/chronos2_42.log 2>&1; runpodctl stop pod \$RUNPOD_POD_ID" \
    > /workspace/stop_42.log 2>&1 &
tail -n 3 /workspace/chronos2_42.log     # progress; it ends with "saved ...", then the pod stops itself
```

## 2b. A TiDE pod

TiDE's official code needs TensorFlow 2.10.1, which needs Python 3.10 and CUDA 11 libraries, in their own environment:

```bash
cd /workspace && mkdir -p input
git clone --depth 1 -b plan-f https://github.com/osamasibair/GB-Power-Market-Forecasting-and-Trading-End-to-End-ML-Pipeline.git repo
pip install -q uv
uv venv -q -p 3.10 /workspace/tide-env
uv pip install -q --python /workspace/tide-env tensorflow==2.10.1 "numpy<2" "pandas<2.3" scikit-learn absl-py tqdm \
    nvidia-cuda-runtime-cu11 nvidia-cublas-cu11 nvidia-cufft-cu11 nvidia-curand-cu11 nvidia-cusolver-cu11 \
    nvidia-cusparse-cu11 "nvidia-cudnn-cu11==8.6.0.163"     # about 3 minutes
export LD_LIBRARY_PATH=$(ls -d /workspace/tide-env/lib/python3.10/site-packages/nvidia/*/lib | paste -sd:):$LD_LIBRARY_PATH
/workspace/tide-env/bin/python -c "import tensorflow as tf; print(tf.__version__, tf.config.list_physical_devices('GPU'))"
cd repo
/workspace/tide-env/bin/python src/tide.py --from-file /workspace/input/gpu_input.csv.gz --time-epoch   # timing, about 5 to 10 minutes
```

The check should print `2.10.1` and one GPU. Then the full run, with this pod's seed:

```bash
nohup sh -c "/workspace/tide-env/bin/python src/tide.py --from-file /workspace/input/gpu_input.csv.gz --seeds 42 \
    --to-file /workspace/tide_runs_42.csv.gz > /workspace/tide_42.log 2>&1; runpodctl stop pod \$RUNPOD_POD_ID" \
    > /workspace/stop_42.log 2>&1 &
tail -n 3 /workspace/tide_42.log     # it ends with "saved ...", then the pod stops itself
```

## 3. Bring the results back

Each pod stops itself when its run ends. For each one: on the Pods page, **Start** it (if its GPU has been taken
meanwhile, choose to start it with zero GPUs, which is enough to reach the files), open Jupyter Lab, check its log ends
with "saved", download its file (right click → Download) into the Mac's `data/` folder, then **terminate the pod**
(a stopped pod still bills for its disk). If a log ends with an error instead, send it before terminating. With all
six files there:

```bash
python src/chronos2.py --import data/chronos2_runs_42.csv.gz data/chronos2_runs_1.csv.gz data/chronos2_runs_2.csv.gz
python src/tide.py --import data/tide_runs_42.csv.gz data/tide_runs_1.csv.gz data/tide_runs_2.csv.gz
```
