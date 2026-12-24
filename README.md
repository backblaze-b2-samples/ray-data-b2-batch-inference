# Ray Data batch inference on video in Backblaze B2

Label captured video at scale with Ray Data batch inference, reading the footage straight from S3-compatible storage with a custom endpoint. `b2-video-labels` decodes H.264 and HEVC clips with PyAV inside `map_batches`, tags each clip with OpenCLIP zero-shot labels, finds objects on sampled keyframes with RT-DETR, writes resumable partitioned Parquet labels with a throughput report, and delivers a versioned, checksum-verified release into a customer's separate bucket through its own scoped key. It stores the footage, labels and releases in [Backblaze B2 Cloud Storage](https://www.backblaze.com/sign-up/ai-cloud-storage?utm_source=github&utm_medium=referral&utm_campaign=ai_artifacts&utm_content=b2ai-ray-data-batch-inference) through Ray Data, PyArrow and boto3.

## Example output

The demo labels the six bundled dashcam clips (10 seconds each, from comma2k19) and prints a label summary, the delivery receipt and the throughput report. Output similar to (illustrative, from a CPU run on a laptop):

```text
Label summary (6 clips):
  capture/demo/<date>/clip-00.mp4 [h264, 10 s, 5 keyframes]
    tags: a highway (0.54), fog (0.81), daytime (1.00)
    boxes: 47 car, 14 traffic light, 3 truck, 1 person, 1 backpack
  capture/demo/<date>/clip-03-hevc.mp4 [hevc, 10 s, 5 keyframes]
    tags: an intersection (0.62), fog (0.88), daytime (1.00)
    boxes: 39 car, 14 traffic light, 1 truck
  ...

Delivery receipt: release demo v1 -> <prefix>deliveries/demo/v1/
  3 objects, 25.0 KB, 2 files read back with matching SHA-256, manifest written last (sha256 <hash>...)
  delivery key on the source bucket: list denied, read denied

Throughput report (run <run-id>):
  attempt 1: complete, 6 clips in 11.45 s = 0.524 clips/s, 6.0 MB read, GPU utilization n/a (no GPU), 1 node(s), 1 labeler(s) on cpu, Ray 2.61.0
```

In B2, the source bucket then holds the clips under `capture/`, one Parquet row per clip under `labels/<run-id>/collection=…/date=…/`, the release under `releases/demo/v1/` (manifest last) and the receipt under `receipts/`; the recipient bucket holds only `deliveries/demo/v1/`.

## Why Backblaze B2

The footage is the largest and slowest-changing part of a labeling pipeline. Keeping it in B2 lets every labeling run, on a laptop or a GPU cluster in any cloud, read it in place over the S3-compatible API, and write labels and releases next to it. Delivering to a customer is a copy into their own bucket with a key that can reach nothing else.

## Quick start

You need a Backblaze B2 source bucket, a recipient bucket and the two application keys in [docs/setup-b2.md](docs/setup-b2.md), which shows how to create them and export `B2_SAMPLE_ROOT`. `b2-video-labels` is a sample, not part of the official B2 CLI. It reads the variables in [.env.example](.env.example) from the environment or from a `.env` in the current directory. Python 3.12 or 3.13 and [uv](https://docs.astral.sh/uv/) are required; no GPU is needed.

The demo uploads the bundled clips, labels them, writes a release and delivers it; its first run downloads the two models (about 0.8 GB):

```bash
uv tool install git+https://github.com/backblaze-b2-samples/ray-data-b2-batch-inference
b2-video-labels demo --prefix "$B2_SAMPLE_ROOT"
```

It produces the [example output](#example-output). Step by step, with your own commands for each stage, interruption and resume: [docs/walkthrough.md](docs/walkthrough.md).

This deletes what the demo wrote under the prefix, in both buckets: the uploaded clips, labels, releases, receipts and deliveries.

```bash
b2-video-labels cleanup --prefix "$B2_SAMPLE_ROOT"
```

## When to use it

- You have recorded video (driving, robotics, inspection) in object storage and want first-pass tags and boxes as Parquet, without copying the footage to local disk first.
- You want the same job on a laptop CPU, one GPU machine or a multi-node Ray cluster ([docs/cluster.md](docs/cluster.md)), with measured throughput per run.
- You sell or share labeled datasets and need verified, versioned delivery into a recipient's bucket.

It is not a fit for human annotation review, model training or fine-tuning, real-time or streaming inference, or pose and tracking (see the related samples below).

## Limits

- Tags are zero-shot: one top label per group from a fixed vocabulary (road scene, weather, light). Pass your own with `--tags tags.json`, and a matching `--prompt` (default `a dashcam photo of {}.`), for other footage. The OpenCLIP model card calls the model a research output and asks for in-domain testing before deployed use: check its tags on your footage.
- Boxes are the 80 COCO classes, at a 0.5 score threshold (`--box-threshold`), on keyframes sampled every 2 seconds, at most 16 per clip (`--sample-every`, `--max-frames`). Frames are resized to 960 pixels on the long side; boxes are stored normalized to 0-1.
- RT-DETR often boxes the dashcam car's own hood as a `car` spanning the bottom of the frame; filter boxes with `y0` above about 0.6 that span the full width before counting vehicles.
- Raw `.hevc` and `.h264` streams carry no timestamps: frame times assume 20 fps, the comma2k19 camera rate (`--raw-fps`).
- Each clip is decoded in memory on one worker, so very long clips need memory to match: split hours-long recordings first.
- The recipient bucket must be in the same region as the source bucket (one `B2_REGION`).
- Resume works per clip: a clip is either fully labeled in B2 or labeled again. A resumed run must use the same options, and only one `label` may run for a run id at a time: two at once can label the same clips, and the duplicate check then refuses the run.
- The sample never creates buckets or keys and never deletes or overwrites footage it did not upload.

## FAQ

**Does it need a GPU?**
No. Without an NVIDIA GPU it labels on the CPU (about 0.3 to 0.5 of the 10-second example clips per second on an Apple M-series laptop, measured). With GPUs visible to Ray it runs one labeler per GPU and records their utilization in the report: on a host with two NVIDIA A16 GPUs it labeled 64 one-minute dashcam segments in about 97 seconds of labeling time (about 0.66 clips per second) ([infra/gpu-vm/README.md](infra/gpu-vm/README.md)).

**How does Ray Data reach B2?**
Through `pyarrow.fs.S3FileSystem` with the endpoint derived from `B2_REGION`. PyArrow has no user-agent option; the AWS SDK inside it reads `AWS_SDK_UA_APP_ID`, which the sample sets for the driver and every Ray worker, so its requests carry `b2ai-ray-data-batch-inference` like the boto3 clients'.

**What happens if a run is interrupted?**
Ctrl+C or SIGTERM records the attempt as interrupted and prints the resume command. Parquet files only appear in B2 once complete, and each row holds a whole clip, so `b2-video-labels label --run-id <run-id> --prefix <prefix>` labels only the missing clips and checks every clip appears exactly once. Run one `label` per run id at a time.

**How is the delivery key kept from the source footage?**
It is created for the recipient bucket only. Before each delivery the sample tries to list and read the source bucket with it and records the result in the receipt; unless both are denied it stops before writing anything.

**How do I label my own footage?**
Upload it with `b2-video-labels upload <folder> --collection <name> --date <YYYY-MM-DD> --prefix "$B2_SAMPLE_ROOT"`, or copy it to `capture/<collection>/<date>/` under the prefix yourself, then run `label`, `release` and `deliver` ([docs/commands.md](docs/commands.md)).

## Docs and license

- [docs/walkthrough.md](docs/walkthrough.md): each stage with the example clips, including interruption and resume.
- [docs/commands.md](docs/commands.md): every command and option, exit codes, other ways to install.
- [docs/setup-b2.md](docs/setup-b2.md): the buckets and keys.
- [docs/cluster.md](docs/cluster.md): the same job on a multi-node Ray cluster.
- [infra/gpu-vm/README.md](infra/gpu-vm/README.md): running on a GPU host.
- Related: [b2-ai-data-provider-reference-architectures](https://github.com/backblaze-b2-samples/b2-ai-data-provider-reference-architectures) (release delivery), [yolo11-batch-detection-pipeline](https://github.com/backblaze-b2-samples/yolo11-batch-detection-pipeline) and [bytetrack-dataset-builder](https://github.com/backblaze-b2-samples/bytetrack-dataset-builder) (single-process detection and tracking), [mmpose-video-keypoint-extraction](https://github.com/backblaze-b2-samples/mmpose-video-keypoint-extraction) (pose), [airflow-b2-capture-curation](https://github.com/backblaze-b2-samples/airflow-b2-capture-curation) (upstream curation), [b2-model-training-reference-architectures](https://github.com/backblaze-b2-samples/b2-model-training-reference-architectures) (training on the labels).

MIT, see [LICENSE](LICENSE). Third-party models, data and software: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
