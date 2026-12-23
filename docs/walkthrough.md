# Walkthrough

Label the six example dashcam clips in `examples/capture/` stage by stage: upload, label with Ray
Data, interrupt and resume, inspect, release and deliver. The clips are 10-second cuts of a
comma2k19 drive: three H.264 MP4, two HEVC MP4 and one raw HEVC stream
([ASSETS.md](../ASSETS.md)). Everything runs on a CPU; a GPU only makes it faster.

## 1. Set up

This clones the sample, installs its locked dependencies and the `b2-video-labels` command. Create
the buckets and keys first, and keep `B2_SAMPLE_ROOT` exported: [setup-b2.md](setup-b2.md).

```bash
git clone https://github.com/backblaze-b2-samples/ray-data-b2-batch-inference
cd ray-data-b2-batch-inference
make setup
make install
cp .env.example .env
```

Then fill in `.env` with the values from [setup-b2.md](setup-b2.md).

**Expected:**

**In the terminal:**

- `make setup` ends without an error, and `b2-video-labels --version` prints the version.

**On disk:**

- `.env` holds your two keys, both bucket names and the region.

If a command fails, see [If it does not work](setup-b2.md#if-it-does-not-work).

## 2. Upload the example clips

The pipeline reads footage from `capture/<collection>/<date>/` under your prefix. This uploads the
six clips as collection `drive` on one capture date.

```bash
b2-video-labels upload examples/capture --collection drive --date 2026-01-15 --prefix "$B2_SAMPLE_ROOT"
```

**Expected:**

**In the terminal:**

- Six numbered lines, one per clip, then a line saying 6 clips were uploaded.

**In B2:**

- The source bucket has six clips under `<prefix>capture/drive/2026-01-15/`.

## 3. Label, and interrupt the run

This starts a labeling run: Ray Data reads the clips from B2, PyAV samples a frame every half
second, OpenCLIP tags each clip and RT-DETR finds objects on each sampled frame. `--batch-size 1`
writes each clip's Parquet row as soon as it is labeled, so you can see resume at work. The first
run downloads the two models (about 0.8 GB).

```bash
b2-video-labels label --prefix "$B2_SAMPLE_ROOT" --sample-every 0.5 --max-frames 20 --batch-size 1
```

Note the run id from the line that starts with `Run`. When Ray's progress bars show the first
clips written, press Ctrl+C.

**Expected:**

**In the terminal:**

- The run line shows 6 clips, 0 already labeled.
- After Ctrl+C, a message says how many clips this attempt labeled and to resume by running the
  same command with `--run-id <run-id>`.

**In B2:**

- `<prefix>labels/<run-id>/collection=drive/date=2026-01-15/` holds one Parquet file per clip
  labeled so far, and `<prefix>labels/<run-id>/_report.json` records an `interrupted` attempt.

If the run finished before you pressed Ctrl+C, every clip is already labeled: step 4 then has
nothing left to do, which it says.

## 4. Resume the run

The same command with the run id from step 3 labels only the clips that are not yet in B2.

```bash
b2-video-labels label --prefix "$B2_SAMPLE_ROOT" --sample-every 0.5 --max-frames 20 --batch-size 1 --run-id <run-id>
```

**Expected:**

**In the terminal:**

- The run line shows 6 clips, with the clips from step 3 already labeled and the rest to label.
- The throughput report lists two attempts, `interrupted` then `complete`, each with clips
  labeled, clips per second and megabytes read; the total is 6 clips, 6 ok.

**In B2:**

- Six Parquet files under `<prefix>labels/<run-id>/`, one per clip, with no clip twice.

## 5. Look at the labels

`show` prints each clip's tags and how many boxes of each class its keyframes have.

```bash
b2-video-labels show --prefix "$B2_SAMPLE_ROOT" --run-id <run-id>
```

**Expected:**

- Six clips, each with a scene, weather and light tag and a score. The drive is on a foggy
  morning, so `fog` and `daytime` lead.
- Every clip has `car` boxes; several also have `traffic light` boxes. `clip-05-raw.hevc` is
  listed with codec `hevc`, labeled straight from the raw stream.

## 6. Write a release

A release copies the run's Parquet files to a versioned prefix and writes the manifest last, so
a release with a manifest is always complete.

```bash
b2-video-labels release --prefix "$B2_SAMPLE_ROOT" --run-id <run-id> --name drive-labels
```

**Expected:**

**In the terminal:**

- Release drive-labels v1 is written, with 6 label files and 6 clips.

**In B2:**

- `<prefix>releases/drive-labels/v1/` holds `labels/` and `manifest.json`. Open the manifest: it
  lists each label file and each clip with its SHA-256.

## 7. Deliver the release

The delivery key copies the release into the recipient bucket. Each file is checked against the
manifest before upload and read back after; the manifest goes last.

```bash
b2-video-labels deliver --prefix "$B2_SAMPLE_ROOT" --name drive-labels
```

**Expected:**

**In the terminal:**

- A delivery receipt for `drive-labels v1`: 7 objects, 6 files read back with matching SHA-256,
  manifest written last.
- The delivery key was refused both listing and reading the source bucket.

**In B2:**

- The recipient bucket has only `<prefix>deliveries/drive-labels/v1/`, with the six label files
  and `manifest.json`.
- The source bucket has the receipt at `<prefix>receipts/drive-labels/v1.json`.

## 8. Clean up

This deletes what the walkthrough wrote, in both buckets: the six uploaded clips, the labels, the
release, the receipt and the delivery.

```bash
b2-video-labels cleanup --prefix "$B2_SAMPLE_ROOT"
```

**Expected:**

- A line with the number of object versions deleted.
- Nothing left under `<prefix>` in either bucket.
