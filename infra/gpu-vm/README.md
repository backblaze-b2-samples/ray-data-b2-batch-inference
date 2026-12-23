# Run the sample on a GPU host

## Requirements

Measured on a validation host with two NVIDIA A16 GPUs (16 GB each), 12 vCPU, 120 GB RAM, Ubuntu 24.04,
driver 580.178.04 (CUDA 13.0; the torch wheel brings its CUDA 13.2 runtime): 64 one-minute raw HEVC
dashcam segments (2.4 GB) labeled in 97 seconds of labeling time, about 0.66 clips per second across an
interrupted and a resumed attempt (0.77 clips per second once warm), with two labelers at 44.5% mean GPU
utilization.

| Resource | Requirement |
| --- | --- |
| GPU | One or more NVIDIA GPUs with CUDA support; one labeler runs per GPU |
| VRAM | 8 GB per GPU (3.4 GB peak per labeler measured) |
| Driver | NVIDIA driver with CUDA 13 support (the PyPI torch build on Linux uses CUDA 13) |
| RAM | 32 GB (11 GB peak measured with two labelers) |
| Disk | 50 GB free (37 GB used on the validation host: OS, CUDA libraries, models and a 2.4 GB corpus unpacked) |
| OS | Linux with Bash, GNU coreutils, and curl; tested on Ubuntu 24.04 |

The default GPU check uses `nvidia-smi`. `bash infra/gpu-vm/setup.sh verify` also runs the offline
tests and `infra/gpu-vm/gpu_smoke.py`, which labels the example clips on the GPU without B2.

## Copy the sample to the host

From the sample repository root on your local machine, copy a clean checkout, then open a shell on the host.

```bash
scp -r . user@gpu-host:sample
ssh user@gpu-host
cd sample
```

Prepare any sample configuration on the host as described in the main README. Keep credential files out of the copied checkout and report directory.

## Set up and verify

Run the sample's `gpu:setup` and `gpu:verify` entries from the repository root on the host. These are package scripts or commands listed in the sample's `AGENTS.md`. They call the following script directly.

```bash
bash infra/gpu-vm/setup.sh setup
bash infra/gpu-vm/setup.sh verify
```

Setup waits for cloud-init when available and installs the pinned uv version if needed. The sample steps store model and dependency caches on the writable local filesystem with the most free space. Mount any additional disk and make it writable by the setup user before running the script.

Setup stops on the first error. After fixing it, rerun setup to resume. To run the sample setup again, remove `.local/gpu-setup.done`. Verify can run separately on a prepared host. It runs each check and returns a nonzero status if any check fails.

## Reports

Open `.local/gpu-reports/summary.md` for the latest run and follow its links to the step logs. Set `REPORT_DIR` to use another output directory.

## What setup and verify do

Setup installs the locked environment and downloads both models at their pinned revisions.
Verify prints the GPU and driver, checks that torch sees CUDA, runs the offline tests and labels
the example clips on the GPU; it reports every result before failing. Neither needs B2
credentials. For the multi-node run, see [docs/cluster.md](../../docs/cluster.md).
