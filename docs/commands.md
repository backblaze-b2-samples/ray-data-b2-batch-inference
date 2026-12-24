# Commands

## Install

The README installs `b2-video-labels` globally. Other ways:

- Try it without installing: `uvx --from git+https://github.com/backblaze-b2-samples/ray-data-b2-batch-inference b2-video-labels -h`.
- From a clone, `make install` installs the same command from your checkout; `uv run b2-video-labels`
  runs it without installing (after `make setup`).

Every command reads the `B2_*` variables from the environment, filling gaps from a `.env` in the
current directory. Progress goes to stderr; results go to stdout (`--json` for machine-readable
output). Every command takes `--prefix`, the root prefix in both buckets (`demo` makes a fresh
one, `ray-data-b2-batch-inference/<UTC timestamp>/`, when it is omitted). `make demo` passes
`PREFIX`, else `B2_SAMPLE_ROOT`, so keys limited to that prefix work: `make demo PREFIX=<prefix>`.

## Reference

| Command | What it does |
|---|---|
| `b2-video-labels demo [--examples <folder>]` | Uploads the bundled example clips (or the clips in `--examples`), labels them, writes release `demo` and delivers it; prints the label summary, delivery receipt, throughput report and the cleanup command. |
| `b2-video-labels upload <files or folders> --collection C --date YYYY-MM-DD` | Uploads video files to `capture/C/YYYY-MM-DD/`; existing keys are left unchanged. Two files with the same name are refused before anything is uploaded. |
| `b2-video-labels label` | Labels every clip under `capture/` with Ray Data and writes Parquet under `labels/<run-id>/`, plus `_run.json` and `_report.json`. |
| `b2-video-labels label --run-id <run-id>` | Resumes an interrupted or failed run: labels only the clips not yet in B2, with the same options. Run one `label` per run id at a time. |
| `b2-video-labels show --run-id <run-id> [--limit N]` | Prints a label summary for a run, at most N clips (default 20). |
| `b2-video-labels release --run-id <run-id> --name N` | Copies a finished run's Parquet files to `releases/N/v<n>/` and writes `manifest.json` last. An interrupted release of the same run is finished in place; otherwise it takes the next version. |
| `b2-video-labels deliver --name N [--version V]` | Stops unless the delivery key is denied listing and reading the source bucket and `deliveries/N/v<n>/` holds nothing but this release. Checks the release against its manifest, copies it with the delivery key to `deliveries/N/v<n>/` in the recipient bucket, reads each file and the manifest back, checks the prefix holds exactly the release and stores a receipt under `receipts/N/`. |
| `b2-video-labels cleanup` | Deletes what the tool wrote under the prefix: the clips `upload` uploaded, `labels/`, `releases/`, `receipts/` and the recipient's `deliveries/`. Other footage is never touched. |

## Labeling options

`label` (and, where marked, `demo`) also takes:

| Option | Default | Meaning |
|---|---|---|
| `--collection C`, `--date YYYY-MM-DD` | all | Label only one collection or capture date. |
| `--sample-every S` | 2 | Seconds between sampled keyframes. |
| `--max-frames N` | 16 | Keyframes per clip at most. |
| `--box-threshold T` | 0.5 | Minimum RT-DETR score for a box. |
| `--tags FILE` | road scene, weather, light | JSON object of tag groups, each with 2 or more labels: `{"terrain": ["a desert", "a forest"]}`. |
| `--prompt TEXT` | `a dashcam photo of {}.` | Text CLIP scores each tag with; `{}` marks the label, exactly once. Set it with `--tags` for footage that is not from a dashcam, for example `a photo of {} taken by a warehouse robot.` |
| `--raw-fps F` (also `demo`) | 20 | Frame rate assumed for raw `.hevc`/`.h264` streams, which carry no timestamps. |
| `--device auto\|cpu\|cuda\|mps` (also `demo`) | auto | `auto` uses NVIDIA GPUs when Ray sees them, otherwise the CPU. |
| `--actors N` | one per GPU, or 1 | Labeler actors; each loads both models. |
| `--batch-size N` | 4 | Clips per labeler batch. With 1, each clip is written as soon as it is labeled. |
| `--ray-address ADDR` (also `demo`) | local | Connect to a running Ray cluster, for example `auto` on a cluster node ([cluster.md](cluster.md)). |

## Output layout

```text
source bucket, under --prefix:
  capture/<collection>/<date>/<clip>            footage (read only)
  labels/<run-id>/_run.json                     clip list and options of the run
  labels/<run-id>/collection=<c>/date=<d>/*.parquet   one row per clip
  labels/<run-id>/_report.json                  throughput report, one entry per attempt
  releases/<name>/v<n>/labels/...               copies of the run's Parquet files
  releases/<name>/v<n>/manifest.json            label files, covered clips, SHA-256 checksums
  receipts/<name>/v<n>.json                     delivery receipt
  _sample/uploads.json                          what upload wrote, for cleanup
recipient bucket, under --prefix:
  deliveries/<name>/v<n>/labels/... and manifest.json
```

Each Parquet row: `clip_key`, `clip_bytes`, `clip_sha256`, `codec`, `width`, `height`,
`duration_s`, `frames_decoded`, `tags` (list of group, label, score), `keyframes` (list of
frame index, time and boxes with label, score and normalized `x0`, `y0`, `x1`, `y1`), `status`
(`ok` or `error`), `error`, `run_id`, `labeled_at`. `collection` and `date` are partition columns
in the path; readers such as `pyarrow.dataset` with Hive partitioning restore them.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Success |
| 2 | Configuration: a missing variable, an invalid option or prefix, a resumed run with other options, two upload files with one name, or a delivery key that can reach the source bucket |
| 3 | Prerequisite: no clips, no such run or release, or the input path is not video |
| 4 | B2 refused access to a prefix (the message names it and the key) |
| 5 | B2 or network failure |
| 6 | Integrity: a checksum, coverage or duplicate check failed, or the delivery prefix holds objects outside the release |
| 7 | Labeling failed (a model, the device or the cluster); labels written so far are kept |
| 130 | Interrupted (Ctrl+C or SIGTERM); the message gives the resume command |

## Tests

| Command | What it runs |
|---|---|
| `make test-offline` | Offline tests: a local S3 server, real Ray, test doubles for the models. No credentials. |
| `make test-live` | Against real B2 with both keys and the real models: interruption and resume, schema, report, release, delivery, key isolation, cleanup. |
| `make test` | Both. |

The live tests write under `LIVE_TEST_PREFIX` and delete what they wrote. With keys restricted to
a prefix, as in [setup-b2.md](setup-b2.md), set it to a root both keys cover that holds nothing
else, such as keys created for `ray-data-b2-batch-inference/live-tests/`; the tests refuse a prefix that is
not empty. Without it they use a fresh `ray-data-b2-batch-inference/live-tests-<timestamp>/` prefix,
which needs keys without a prefix restriction.

```bash
LIVE_TEST_PREFIX=ray-data-b2-batch-inference/live-tests/ make test-live
```
