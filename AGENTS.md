# AGENTS.md

Canonical instructions for AI coding agents and people working on `ray-data-b2-batch-inference`.
`CLAUDE.md` only points here.

## What this is

A Python CLI, `b2-video-labels`, that labels video stored in Backblaze B2 with Ray Data batch
inference (OpenCLIP zero-shot clip tags, RT-DETR keyframe boxes), writes resumable partitioned
Parquet labels and a throughput report to B2, and delivers versioned releases to a separate
recipient bucket through a scoped key.

- Entrypoints: `b2-video-labels` (`src/ray_video_labels/cli.py`, `main`); the labeling job is
  `run_labeling` in `src/ray_video_labels/pipeline.py`; releases and delivery are
  `create_release` and `deliver` in `src/ray_video_labels/release.py`.
- Extension points: a new model or label type goes in `ModelLabeler` (`models.py`) plus a column in
  `LABEL_SCHEMA` (`pipeline.py`); new input formats in `video.py` (`sample_frames`,
  `VIDEO_SUFFIXES`); new output stages after `write_parquet` in `run_labeling`.

## Commands

| Purpose | Command | Needs B2 credentials |
|---|---|---|
| Setup | `make setup` | No |
| Offline tests | `make test-offline` | No |
| Tests against real B2 | `make test-live` | Yes |
| Demo against real B2 | `make demo` | Yes |
| Cleanup | `make cleanup PREFIX=<prefix>` | Yes |
| gpu:setup | `bash infra/gpu-vm/setup.sh setup` | No |
| gpu:verify | `bash infra/gpu-vm/setup.sh verify` | No |

## B2 integration

- boto3 and PyArrow over the S3-compatible API, endpoint `https://s3.<B2_REGION>.backblazeb2.com`.
  Every storage client sets the user agent `b2ai-ray-data-batch-inference` where it is
  constructed, in `src/ray_video_labels/storage.py`: `s3_client` passes
  `Config(user_agent_extra=...)`; `arrow_filesystem` (the `pyarrow.fs.S3FileSystem` Ray Data
  reads and writes through) has no user-agent parameter, so the AWS SDK for C++ inside PyArrow
  gets it from `AWS_SDK_UA_APP_ID`, set in the driver and passed to Ray workers by
  `ray_env_vars()`. `tests/test_pipeline.py::test_every_request_carries_the_user_agent` checks
  every request, from the driver and Ray workers.
- Configuration comes only from the environment or `.env`, under `B2_APPLICATION_KEY_ID`,
  `B2_APPLICATION_KEY`, `B2_BUCKET_NAME`, `B2_REGION` and `B2_PUBLIC_URL_BASE` (unused), plus the
  recipient bucket's `B2_APPLICATION_KEY_ID_2`, `B2_APPLICATION_KEY_2` and `B2_BUCKET_NAME_2`, with
  no aliases (`src/ray_video_labels/config.py`).
- Every key goes under a prefix given at run time (`--prefix`); `demo` defaults to
  `ray-data-b2-batch-inference/<UTC timestamp>/`. The live tests take a prefix that must be empty and clean up
  only what they wrote (`b2-video-labels cleanup`, which deletes only clips `upload` recorded in
  `_sample/uploads.json` and the sample's own `labels/`, `releases/`, `receipts/` and
  `deliveries/`). No bucket, lifecycle, CORS or key changes; footage is never modified.
- B2 answers a write the key may not make by closing the connection; `Bucket.put` then checks
  with a list and reports `AccessDenied` naming the prefix (`_diagnose_write`).

## Conventions

- Credentials, account and bucket ids, tokens and signed URLs never reach output, logs or commits;
  bucket names stay out of the sample's own output, though Ray Data's local logs under `/tmp/ray` record
  the paths it reads. `.env` and `.local/` stay gitignored.
- Keep the user informed: a command that does work prints at once (`--help`, `--version`,
  usage and validation errors print only their own text); announce each step that may take
  over 10 seconds (what it does, size or duration if known); show n of N, bytes or percent
  when the total is known; progress goes to stderr and animates only on a terminal.
- Missing prerequisites, invalid configuration and external failures give short, actionable,
  secret-safe errors that callers can tell apart (exit codes in `docs/commands.md`). An error or
  interrupted run leaves the sample usable: labels already written stay, and `--run-id` resumes.
- A model failure fails the Ray job on purpose (its clips are not written, so resume retries
  them); only undecodable input is recorded per clip as `status = error`.
- Library safety defaults for untrusted input stay on: model weights load only from safetensors
  at pinned revisions (`load_safetensors_only`, tested in `tests/test_cli_and_config.py`).
- Running under `uv run`, Ray would package the working directory for workers; the sample sets
  `RAY_ENABLE_UV_RUN_RUNTIME_ENV=0` before importing Ray (`pipeline.py`).
- Known limitations and follow-ups are in `docs/exec-plans/tech-debt-tracker.md`: update it when you find or fix one.
