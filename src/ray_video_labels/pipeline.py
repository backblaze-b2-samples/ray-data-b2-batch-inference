"""The labeling job: Ray Data reads clips from B2, labels them, and writes Parquet back to B2.

Layout under the root prefix (all keys relative to it):

    capture/<collection>/<date>/<clip>          source footage (read only, never modified)
    labels/<run-id>/_run.json                   the run's clip list and parameters (first attempt)
    labels/<run-id>/collection=<c>/date=<d>/*.parquet   one row per clip
    labels/<run-id>/_report.json                throughput report, one entry per attempt

Resume: Parquet objects appear in B2 only when their upload completes, and each row holds one
whole clip. A run started again with the same run id reads the clip keys already written,
labels only the rest, and checks that every clip appears exactly once.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
import uuid
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import progress, signals
from .errors import ConfigError, IntegrityError, Interrupted, LabelingError, PrerequisiteError
from .models import (CLIP_ARCH, CLIP_REPO, CLIP_REVISION, DETR_REPO, DETR_REVISION, DEFAULT_TAGS,
                     PROMPT, ModelLabeler)
from .storage import Bucket, arrow_filesystem, arrow_path, is_denied, ray_env_vars, sha256, translate
from .video import is_video_key, sample_frames

# Under `uv run`, Ray would otherwise package the working directory and re-create the environment
# on every worker; this sample runs workers from the installed environment instead.
os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")

TAG = pa.struct([("group", pa.string()), ("label", pa.string()), ("score", pa.float32())])
BOX = pa.struct([("label", pa.string()), ("score", pa.float32()), ("x0", pa.float32()),
                 ("y0", pa.float32()), ("x1", pa.float32()), ("y1", pa.float32())])
KEYFRAME = pa.struct([("frame_index", pa.int32()), ("time_s", pa.float32()),
                      ("boxes", pa.list_(BOX))])

LABEL_SCHEMA = pa.schema([
    ("clip_key", pa.string()),
    ("collection", pa.string()),
    ("date", pa.string()),
    ("clip_bytes", pa.int64()),
    ("clip_sha256", pa.string()),
    ("codec", pa.string()),
    ("width", pa.int32()),
    ("height", pa.int32()),
    ("duration_s", pa.float32()),
    ("frames_decoded", pa.int32()),
    ("tags", pa.list_(TAG)),
    ("keyframes", pa.list_(KEYFRAME)),
    ("status", pa.string()),
    ("error", pa.string()),
    ("run_id", pa.string()),
    ("labeled_at", pa.string()),
])
# Columns stored in each Parquet file; collection and date live in the partition path.
FILE_COLUMNS = [f.name for f in LABEL_SCHEMA if f.name not in ("collection", "date")]


@dataclass
class LabelOptions:
    sample_every: float = 2.0
    max_frames: int = 16
    raw_fps: float = 20.0
    box_threshold: float = 0.5
    tags: dict = field(default_factory=lambda: DEFAULT_TAGS)
    prompt: str = PROMPT
    device: str = "auto"
    actors: int | None = None
    batch_size: int = 4
    collection: str | None = None
    date: str | None = None

    def params(self) -> dict:
        """What must match for a resumed run to stay consistent."""
        return {"sample_every_s": self.sample_every, "max_frames": self.max_frames,
                "raw_fps": self.raw_fps, "box_threshold": self.box_threshold, "tags": self.tags,
                "prompt": self.prompt,
                "collection": self.collection, "date": self.date,
                "models": {"clip": f"{CLIP_ARCH} {CLIP_REPO}@{CLIP_REVISION}",
                           "boxes": f"{DETR_REPO}@{DETR_REVISION}"}}


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]


def parse_clip_key(clip_key: str) -> tuple[str, str]:
    """capture/<collection>/<date>/<file> -> (collection, date)."""
    parts = clip_key.split("/")
    if len(parts) < 4 or parts[0] != "capture":
        raise ValueError(f"not under capture/<collection>/<date>/: {clip_key}")
    return parts[1], parts[2]


def list_clips(src: Bucket, prefix: str, collection: str | None, date: str | None) -> list[dict]:
    base = prefix + "capture/" + (f"{collection}/" if collection else "") + \
        (f"{date}/" if collection and date else "")
    clips = []
    for obj in src.list(base):
        rel = obj["Key"][len(prefix):]
        if not is_video_key(rel):
            continue
        try:
            c, d = parse_clip_key(rel)
        except ValueError:
            continue
        if date and d != date:
            continue
        clips.append({"key": rel, "size": int(obj["Size"])})
    return sorted(clips, key=lambda c: c["key"])


# ---- Ray stages ---------------------------------------------------------------------------------

def decode_batch(batch: dict, prefix_path: str, sample_every: float, max_frames: int,
                 raw_fps: float) -> dict:
    """map_batches stage 1 (CPU): bytes -> sampled RGB frames, with the clip's checksum."""
    out: dict[str, list] = {k: [] for k in (
        "clip_key", "collection", "date", "clip_bytes", "clip_sha256", "codec", "width", "height",
        "duration_s", "frames_decoded", "frame_indices", "frame_times", "frames", "frame_shape",
        "error")}
    for data, path in zip(batch["bytes"], batch["path"]):
        data = bytes(data)
        clip_key = path[len(prefix_path):]
        collection, date = parse_clip_key(clip_key)
        out["clip_key"].append(clip_key)
        out["collection"].append(collection)
        out["date"].append(date)
        out["clip_bytes"].append(len(data))
        out["clip_sha256"].append(sha256(data))
        try:
            clip = sample_frames(data, clip_key, sample_every, max_frames, raw_fps)
            out["codec"].append(clip.codec)
            out["width"].append(clip.width)
            out["height"].append(clip.height)
            out["duration_s"].append(clip.duration_s)
            out["frames_decoded"].append(clip.frame_count)
            out["frame_indices"].append(list(clip.frame_indices))
            out["frame_times"].append(list(clip.frame_times))
            out["frames"].append(np.stack(clip.frames).tobytes())
            out["frame_shape"].append([len(clip.frames), *clip.frames[0].shape])
            out["error"].append("")
        except Exception as exc:  # noqa: BLE001 - an undecodable clip is recorded, not fatal
            out["codec"].append("")
            for k in ("width", "height", "frames_decoded"):
                out[k].append(0)
            out["duration_s"].append(0.0)
            out["frame_indices"].append([])
            out["frame_times"].append([])
            out["frames"].append(b"")
            out["frame_shape"].append([0, 0, 0, 0])
            out["error"].append(f"decode failed: {type(exc).__name__}: {str(exc)[:200]}")
    return pa.Table.from_pydict(out, schema=DECODED_SCHEMA)


# Between the stages: one row per clip with its sampled frames as raw RGB bytes. An explicit
# schema keeps blocks with and without frames (undecodable clips) compatible.
DECODED_SCHEMA = pa.schema([
    ("clip_key", pa.string()), ("collection", pa.string()), ("date", pa.string()),
    ("clip_bytes", pa.int64()), ("clip_sha256", pa.string()), ("codec", pa.string()),
    ("width", pa.int32()), ("height", pa.int32()), ("duration_s", pa.float32()),
    ("frames_decoded", pa.int32()), ("frame_indices", pa.list_(pa.int32())),
    ("frame_times", pa.list_(pa.float32())), ("frames", pa.large_binary()),
    ("frame_shape", pa.list_(pa.int32())), ("error", pa.string()),
])


class GpuMonitor:
    """Samples this process's GPU utilization with NVML while the labeler is alive."""

    def __init__(self, interval: float = 0.5):
        self.samples: list[int] = []
        self.name = ""
        self.index = 0
        self._stop = threading.Event()
        try:
            import pynvml
            import ray

            pynvml.nvmlInit()
            ids = ray.get_gpu_ids()
            index = int(ids[0]) if ids else 0
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            self.index = index
            self.name = pynvml.nvmlDeviceGetName(self._handle)
            self._nvml = pynvml
        except Exception:  # noqa: BLE001 - no NVIDIA driver: no samples
            self._handle = None
            return
        threading.Thread(target=self._run, args=(interval,), daemon=True).start()

    def _run(self, interval: float) -> None:
        while not self._stop.wait(interval):
            try:
                self.samples.append(int(self._nvml.nvmlDeviceGetUtilizationRates(self._handle).gpu))
            except Exception:  # noqa: BLE001
                return

    def label(self, node: str) -> str:
        """Node, GPU index and model: GPUs of one model on one node stay apart in the report."""
        return f"{node}:gpu{self.index}:{self.name}"

    def drain(self) -> list[int]:
        out, self.samples = self.samples, []
        return out


class Labeler:
    """map_batches stage 2 (GPU or CPU actor): OpenCLIP tags per clip, RT-DETR boxes per keyframe."""

    def __init__(self, run_id: str, device: str, tags: dict, box_threshold: float, metrics=None,
                 labeler_factory=ModelLabeler, prompt: str = PROMPT):
        logging.getLogger("open_clip").setLevel(logging.ERROR)
        self.run_id = run_id
        self.metrics = metrics
        self.model = labeler_factory(device=device, tags=tags, box_threshold=box_threshold, prompt=prompt)
        self.gpu = GpuMonitor() if getattr(self.model, "device", "cpu") == "cuda" else None
        if self.gpu and self.metrics is not None:
            import ray

            self.node = ray.get_runtime_context().get_node_id()[:8]

    def __call__(self, batch: pa.Table) -> pa.Table:
        """A model error (out of memory, a device fault) fails the job on purpose: the clips in this
        batch are not written, so resuming the run labels them again."""
        rows = []
        for clip in batch.to_pylist():
            frames_bytes = clip.pop("frames")
            shape = tuple(clip.pop("frame_shape"))
            indices, times = clip.pop("frame_indices"), clip.pop("frame_times")
            error = clip.pop("error")
            row = {**clip, "run_id": self.run_id, "labeled_at": now(), "tags": [], "keyframes": []}
            if not error:
                frames = list(np.frombuffer(frames_bytes, dtype=np.uint8).reshape(shape))
                row["tags"] = self.model.tag(frames)
                boxes = self.model.boxes(frames)
                row["keyframes"] = [{"frame_index": fi, "time_s": ft, "boxes": b}
                                    for fi, ft, b in zip(indices, times, boxes)]
            row["status"] = "error" if error else "ok"
            row["error"] = error or None
            rows.append(row)
        if self.gpu and self.metrics is not None:
            self.metrics.record.remote(self.gpu.label(self.node), self.gpu.drain())
        return pa.Table.from_pylist(rows, schema=LABEL_SCHEMA)


def _metrics_actor():
    import ray

    @ray.remote(num_cpus=0)
    class Metrics:
        def __init__(self):
            self.samples: dict[str, list[int]] = {}

        def record(self, device: str, samples: list[int]) -> None:
            self.samples.setdefault(device, []).extend(samples)

        def get(self) -> dict:
            return self.samples

    return Metrics.remote()


# ---- driver -------------------------------------------------------------------------------------

@dataclass
class LabelResult:
    run_id: str
    clips_total: int
    clips_labeled_now: int
    clips_skipped: int
    report: dict


def labels_prefix(prefix: str, run_id: str) -> str:
    return f"{prefix}labels/{run_id}/"


def read_label_table(src: Bucket, prefix: str, run_id: str, columns: list[str] | None = None) -> pa.Table:
    """All label rows written so far for a run (empty table when none)."""
    base = labels_prefix(prefix, run_id)
    keys = [o["Key"] for o in src.list(base) if o["Key"].endswith(".parquet")]
    if not keys:
        return LABEL_SCHEMA.empty_table().select(columns or LABEL_SCHEMA.names)
    fs = arrow_filesystem(src.creds)
    tables = []
    for key in sorted(keys):
        try:
            t = pq.read_table(arrow_path(src.name, key), filesystem=fs,
                              columns=[c for c in (columns or FILE_COLUMNS) if c in FILE_COLUMNS])
        except Exception as exc:  # noqa: BLE001
            raise translate(exc, base) from None
        rel = key[len(base):]
        parts = dict(p.split("=", 1) for p in rel.split("/")[:-1] if "=" in p)
        n = t.num_rows
        if columns is None or "collection" in columns:
            t = t.append_column("collection", pa.array([parts.get("collection", "")] * n, pa.string()))
        if columns is None or "date" in columns:
            t = t.append_column("date", pa.array([parts.get("date", "")] * n, pa.string()))
        t = t.append_column("_file", pa.array([rel] * n, pa.string()))
        tables.append(t)
    return pa.concat_tables(tables, promote_options="default")


def load_run(src: Bucket, prefix: str, run_id: str) -> dict | None:
    key = labels_prefix(prefix, run_id) + "_run.json"
    if src.head(key) is None:
        return None
    return json.loads(src.get(key))


def run_labeling(src: Bucket, prefix: str, run_id: str | None, opts: LabelOptions,
                 ray_address: str | None = None, labeler_factory=ModelLabeler) -> LabelResult:
    import ray

    started = time.time()
    resuming = run_id is not None
    run_id = run_id or new_run_id()
    base = labels_prefix(prefix, run_id)

    run = load_run(src, prefix, run_id)
    if resuming and run is None:
        raise PrerequisiteError(f"No labeling run '{run_id}' under {prefix}labels/: start a new run "
                                "without --run-id.")
    if run is not None:
        if run["params"] != opts.params():
            raise ConfigError(f"Run '{run_id}' was started with other options ({_diff(run['params'], opts.params())}). "
                              "Resume with the same options, or start a new run without --run-id.")
        clips = run["clips"]
    else:
        progress.say(f"Listing clips under {prefix}capture/ ...")
        clips = list_clips(src, prefix, opts.collection, opts.date)
        if not clips:
            raise PrerequisiteError(f"No video clips under {prefix}capture/<collection>/<date>/. Upload "
                                    "some first (b2-video-labels upload).")
        run = {"run_id": run_id, "created_at": now(), "params": opts.params(), "clips": clips}
        src.put(base + "_run.json", json.dumps(run, indent=2).encode(), "application/json")

    done = read_label_table(src, prefix, run_id, ["clip_key"])["clip_key"].to_pylist()
    duplicates = len(done) - len(set(done))
    if duplicates:
        raise IntegrityError(f"Run '{run_id}' already has {duplicates} duplicated clip rows.")
    done_set = set(done)
    todo = [c for c in clips if c["key"] not in done_set]
    total_bytes = sum(c["size"] for c in todo)
    progress.say(f"Run {run_id}: {len(clips)} clips, {len(done_set)} already labeled, "
                 f"{len(todo)} to label ({progress.human_bytes(total_bytes)}).")

    attempt = {"started_at": now(), "clips_planned": len(todo), "status": "running"}
    report = _load_report(src, base) or {"run_id": run_id, "attempts": []}

    if todo:
        started_ray = not ray.is_initialized()
        if started_ray:
            progress.say("Starting Ray" + (f" (cluster at {ray_address})" if ray_address else " locally") + " ...")
            ray.init(address=ray_address, runtime_env={"env_vars": ray_env_vars()},
                     include_dashboard=False, logging_level=logging.ERROR, log_to_driver=False,
                     configure_logging=True)
            signals.install()  # ray.init replaces the SIGTERM handler
        try:
            _quiet_ray_data()
            resources = ray.cluster_resources()
            device = opts.device
            gpus = _cuda_gpus(resources) if device in ("auto", "cuda") else 0
            if device == "cuda" and not gpus:
                raise ConfigError("--device cuda: Ray sees no NVIDIA GPU with CUDA on this cluster.")
            use_gpu = gpus > 0
            actors = opts.actors or (gpus if use_gpu else 1)
            nodes = len([n for n in ray.nodes() if n.get("Alive")])
            attempt.update(ray_version=ray.__version__, nodes=nodes, gpus=gpus if use_gpu else 0,
                           labeler_actors=actors, device="cuda" if use_gpu else ("cpu" if device == "auto" else device))
            progress.say(f"Labeling {len(todo)} clips on {nodes} node(s) with {actors} "
                         f"{'GPU' if use_gpu else attempt['device'].upper()} labeler(s); first use downloads "
                         "the two models (about 0.8 GB).")

            fs = arrow_filesystem(src.creds)
            prefix_path = arrow_path(src.name, prefix)
            metrics = _metrics_actor() if use_gpu else None
            ds = ray.data.read_binary_files([prefix_path + c["key"] for c in todo], filesystem=fs,
                                            include_paths=True, override_num_blocks=len(todo))
            ds = ds.map_batches(decode_batch, batch_size=1, batch_format="numpy", fn_kwargs={
                "prefix_path": prefix_path, "sample_every": opts.sample_every,
                "max_frames": opts.max_frames, "raw_fps": opts.raw_fps})
            cpu_per_actor = 1 if use_gpu else max(1, int(resources.get("CPU", 2)) // (2 * actors))
            with warnings.catch_warnings():
                # Ray 2.61 takes max_restarts only as a remote argument, which it marks deprecated
                # for 2.64; silence that one warning here. Review when upgrading Ray.
                warnings.filterwarnings("ignore", message="`ray_remote_args` is deprecated")
                ds = ds.map_batches(Labeler, batch_size=opts.batch_size, batch_format="pyarrow", concurrency=actors,
                                    num_gpus=1 if use_gpu else 0, num_cpus=cpu_per_actor,
                                    # No actor restarts or task retries: a labeler that dies fails the
                                    # job, and --run-id resumes it (this also keeps Ray from warning on
                                    # every run about restarting actors with constructor arguments).
                                    max_restarts=0, max_task_retries=0,
                                    fn_constructor_kwargs={
                                        "run_id": run_id, "device": "cuda" if use_gpu else attempt["device"],
                                        "tags": opts.tags, "box_threshold": opts.box_threshold,
                                        "prompt": opts.prompt, "metrics": metrics, "labeler_factory": labeler_factory})
            todo_keys = {c["key"] for c in todo}
            t0 = time.time()
            try:
                # try_create_dir=False: object storage has no directories, so no empty marker objects.
                ds.write_parquet(arrow_path(src.name, base), filesystem=fs,
                                 partition_cols=["collection", "date"], try_create_dir=False)
            except KeyboardInterrupt:
                # Stop Ray first, so uploads still in flight land (or not) before the count.
                attempt.update(status="interrupted", finished_at=now())
                gpu = _stop(metrics, started_ray)
                _finish_attempt(src, base, report, attempt, run_id, prefix, t0, gpu, todo_keys)
                n = attempt.get("clips_labeled", 0)
                raise Interrupted(f"Interrupted. {n} clip{'' if n == 1 else 's'} labeled in this attempt "
                                  "kept in B2. To resume, run the same command with "
                                  f"--run-id {run_id}") from None
            except Exception as exc:  # noqa: BLE001
                attempt.update(status="failed", finished_at=now(), error=type(exc).__name__)
                gpu = _stop(metrics, started_ray)
                _finish_attempt(src, base, report, attempt, run_id, prefix, t0, gpu, todo_keys)
                raise _job_error(exc, base, run_id, prefix) from None
            attempt.update(status="complete", finished_at=now())
            gpu = _stop(metrics, started_ray)
            _finish_attempt(src, base, report, attempt, run_id, prefix, t0, gpu, todo_keys)
        finally:
            if started_ray and ray.is_initialized():
                ray.shutdown()
    else:
        progress.say("Nothing left to label for this run.")

    table = read_label_table(src, prefix, run_id, ["clip_key", "status", "clip_bytes"])
    keys = table["clip_key"].to_pylist()
    missing = sorted({c["key"] for c in clips} - set(keys))
    dups = len(keys) - len(set(keys))
    if missing or dups:
        raise IntegrityError(f"Run '{run_id}': {len(missing)} clips missing, {dups} duplicated rows.")
    report = _load_report(src, base) or report
    report["totals"] = _totals(report, table)
    src.put(base + "_report.json", json.dumps(report, indent=2).encode(), "application/json")
    progress.say(f"Labeled run {run_id} in {time.time() - started:.1f} s.")
    return LabelResult(run_id, len(clips), len(todo), len(done_set), report)


def _job_error(exc: BaseException, base: str, run_id: str, prefix: str) -> Exception:
    """A storage error names the prefix; anything else gives the root cause and how to resume."""
    text = str(exc)
    if is_denied(exc) or "S3" in text or "AWS Error" in text:
        return translate(exc, base)
    cause = next((line.strip() for line in reversed(text.splitlines())
                  if "Error" in line and ":" in line and not line.strip().startswith("File ")),
                 type(exc).__name__)
    return LabelingError(f"Labeling failed: {cause[:300]}. Labels already written are kept in B2. "
                         f"After fixing it, run the same command with --run-id {run_id}")


def _cuda_gpus(resources: dict) -> int:
    """Ray's GPU count, if its GPUs are NVIDIA ones that torch can use (Ray also counts Apple GPUs)."""
    import ray

    gpus = int(resources.get("GPU", 0))
    if not gpus:
        return 0

    @ray.remote(num_gpus=1, num_cpus=0)
    def probe() -> bool:
        import torch

        return torch.cuda.is_available()

    try:
        return gpus if ray.get(probe.remote(), timeout=120) else 0
    except Exception:  # noqa: BLE001
        return 0


def _diff(a: dict, b: dict) -> str:
    return ", ".join(sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))) or "unknown"


def _quiet_ray_data() -> None:
    from ray.data import DataContext

    ctx = DataContext.get_current()
    ctx.enable_progress_bars = sys.stderr.isatty()
    ctx.print_on_execution_start = False
    ctx.enable_auto_log_stats = False
    for name in ("ray", "ray.data", "ray.data._internal"):
        logging.getLogger(name).setLevel(logging.ERROR)


def _load_report(src: Bucket, base: str) -> dict | None:
    if src.head(base + "_report.json") is None:
        return None
    return json.loads(src.get(base + "_report.json"))


def _finish_attempt(src, base, report, attempt, run_id, prefix, t0, gpu, todo_keys) -> None:
    """Record one attempt: clips and bytes labeled now (rows for this attempt's clips), speed, GPU."""
    elapsed = max(time.time() - t0, 1e-6)
    try:
        written = read_label_table(src, prefix, run_id, ["clip_key", "clip_bytes"]).to_pylist()
        mine = [r for r in written if r["clip_key"] in todo_keys]
        labeled, bytes_read = len(mine), sum(r["clip_bytes"] for r in mine)
    except Exception:  # noqa: BLE001 - the report must not hide the original error
        labeled, bytes_read = 0, 0
    attempt.update(elapsed_s=round(elapsed, 2), clips_labeled=labeled, bytes_read=bytes_read,
                   clips_per_second=round(labeled / elapsed, 3),
                   mb_per_second=round(bytes_read / elapsed / 1e6, 3))
    attempt["gpu_utilization"] = gpu
    if attempt.get("status") != "complete":
        # A Parquet file cut off mid-upload leaves an unfinished multipart upload: abort it.
        try:
            src.abort_multipart_uploads(base)
        except Exception:  # noqa: BLE001 - cleanup aborts any left over; keep the original error
            pass
    report["attempts"].append(attempt)
    try:
        src.put(base + "_report.json", json.dumps(report, indent=2).encode(), "application/json")
    except Exception:  # noqa: BLE001
        pass


def _stop(metrics, started_ray: bool) -> dict | None:
    """Collect GPU samples, then stop the Ray instance this job started."""
    import ray

    gpu = _gpu_summary(metrics)
    if started_ray and ray.is_initialized():
        ray.shutdown()
    return gpu


def _gpu_summary(metrics) -> dict | None:
    if metrics is None:
        return None
    import ray

    try:
        samples = ray.get(metrics.get.remote(), timeout=10)
    except Exception:  # noqa: BLE001
        return None
    return summarize_gpu_samples(samples)


def summarize_gpu_samples(samples: dict[str, list[int]]) -> dict | None:
    """Mean and peak utilization per GPU; None when no labeler sampled a GPU (CPU runs on GPU hosts too)."""
    per = {dev: {"mean_pct": round(float(np.mean(s)), 1), "max_pct": int(max(s)), "samples": len(s)}
           for dev, s in samples.items() if s}
    allv = [v for s in samples.values() for v in s]
    if not allv:
        return None
    return {"per_gpu": per, "mean_pct": round(float(np.mean(allv)), 1)}


def _totals(report: dict, table: pa.Table) -> dict:
    attempts = report["attempts"]
    status = table["status"].to_pylist()
    return {"clips": table.num_rows, "clips_ok": status.count("ok"), "clips_error": status.count("error"),
            "bytes_read": sum(a.get("bytes_read", 0) for a in attempts),
            "label_seconds": round(sum(a.get("elapsed_s", 0) for a in attempts), 2),
            "attempts": len(attempts)}


def clip_summaries(table: pa.Table, limit: int | None = None) -> list[dict]:
    """One record per clip, sorted by key: status, codec, duration, tags and box counts by label."""
    out = []
    for r in sorted(table.to_pylist(), key=lambda r: r["clip_key"])[:limit]:
        counts: dict[str, int] = {}
        for kf in r["keyframes"] or []:
            for b in kf["boxes"]:
                counts[b["label"]] = counts.get(b["label"], 0) + 1
        out.append({"clip_key": r["clip_key"], "status": r["status"], "error": r["error"],
                    "codec": r["codec"], "duration_s": r["duration_s"],
                    "keyframes": len(r["keyframes"] or []),
                    "tags": [{"group": t["group"], "label": t["label"], "score": t["score"]} for t in r["tags"] or []],
                    "boxes": dict(sorted(counts.items(), key=lambda x: -x[1]))})
    return out


def summarize(table: pa.Table, limit: int = 20) -> str:
    """A short, human-readable label summary."""
    lines = []
    for r in clip_summaries(table, limit):
        if r["status"] != "ok":
            lines.append(f"  {r['clip_key']}: ERROR {r['error']}")
            continue
        tags = ", ".join(f"{t['label']} ({t['score']:.2f})" for t in r["tags"])
        boxes = ", ".join(f"{n} {lbl}" for lbl, n in r["boxes"].items()) or "none"
        lines.append(f"  {r['clip_key']} [{r['codec']}, {r['duration_s']:.0f} s, {r['keyframes']} keyframes]\n"
                     f"    tags: {tags}\n    boxes: {boxes}")
    if table.num_rows > limit:
        lines.append(f"  ... {table.num_rows - limit} more clips")
    return "\n".join(lines)
