# Run the sample on a GPU host

## Requirements

Measured on the GPU validation host; see the run notes in the main README's limits.

| Resource | Requirement |
| --- | --- |
| GPU | One or more NVIDIA GPUs with CUDA support; one labeler runs per GPU |
| VRAM | To be measured on the validation host |
| Driver | NVIDIA driver with CUDA 13 support (the PyPI torch build on Linux uses CUDA 13) |
| RAM | To be measured on the validation host |
| Disk | To be measured on the validation host |
| OS | Linux with Bash, GNU coreutils, and curl. Record the distribution and release tested with the sample. |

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
