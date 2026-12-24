"""b2-video-labels: label video in Backblaze B2 with Ray Data and deliver verified releases."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from . import progress, signals
from .config import check_name, delivery_credentials, normalize_prefix, source_credentials
from .errors import ConfigError, Interrupted, PrerequisiteError, SampleError

PROG = "b2-video-labels"
DEFAULT_ROOT = "ray-data-b2-batch-inference"
UPLOAD_LEDGER = "_sample/uploads.json"


def _version() -> str:
    try:
        return metadata.version("ray-data-b2-batch-inference")
    except metadata.PackageNotFoundError:
        return "0+local"


def default_prefix() -> str:
    return f"{DEFAULT_ROOT}/{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}/"


def example_clips_dir() -> Path:
    bundled = Path(__file__).parent / "example_clips"
    return bundled if bundled.is_dir() else Path(__file__).resolve().parents[2] / "examples" / "capture"


def _date(value: str) -> str:
    try:
        datetime.strptime(value, "%Y-%m-%d")
    except ValueError:
        raise argparse.ArgumentTypeError("use YYYY-MM-DD") from None
    return value


def _positive(kind):
    def parse(value: str):
        try:
            v = kind(value)
        except ValueError:
            raise argparse.ArgumentTypeError(f"not a number: {value}") from None
        if v <= 0:
            raise argparse.ArgumentTypeError("must be greater than 0")
        return v
    return parse


def _threshold(value: str) -> float:
    v = float(value)
    if not 0 < v < 1:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return v


# ---- commands -----------------------------------------------------------------------------------

def cmd_upload(args) -> int:
    from .storage import Bucket
    from .video import is_video_key

    prefix = normalize_prefix(args.prefix)
    collection = check_name(args.collection, "--collection")
    files = []
    for p in args.paths:
        path = Path(p)
        if path.is_dir():
            files += sorted(f for f in path.iterdir() if f.is_file() and is_video_key(f.name))
        elif path.is_file() and is_video_key(path.name):
            files.append(path)
        else:
            raise PrerequisiteError(f"Not a video file or folder: {p}")
    if not files:
        raise PrerequisiteError("No video files to upload (.mp4, .mov, .mkv, .m4v, .webm, .hevc, .h265, .h264).")
    seen: dict[str, Path] = {}
    for f in files:
        if f.name in seen and seen[f.name].resolve() != f.resolve():
            raise ConfigError(f"Two files are named {f.name} ({seen[f.name]} and {f}): they would share one key "
                              f"under capture/{collection}/{args.date}/. Rename one, or upload them separately "
                              "with another --collection or --date. Nothing was uploaded.")
        seen[f.name] = f
    files = list(seen.values())
    src = Bucket(source_credentials())
    progress.say(f"Uploading {len(files)} clips "
                 f"({progress.human_bytes(sum(f.stat().st_size for f in files))}) to "
                 f"{prefix}capture/{collection}/{args.date}/ ...")
    ledger = {e["key"]: e for e in _load_ledger(src, prefix)}
    keys = {f: f"{prefix}capture/{collection}/{args.date}/{f.name}" for f in files}
    new = [f for f in files if src.head(keys[f]) is None]
    # Record each clip before it goes up, so cleanup finds it even if the upload is interrupted.
    for f in new:
        ledger.setdefault(keys[f], {"key": keys[f], "version_id": None})
    if new:
        _save_ledger(src, prefix, ledger)
    uploaded = []
    for i, f in enumerate(files, 1):
        if f not in new:
            progress.step(i, len(files), f"{f.name} already there, left unchanged")
            continue
        info = src.put(keys[f], f.read_bytes(), "video/mp4" if f.suffix.lower() in (".mp4", ".m4v") else "application/octet-stream")
        ledger[keys[f]]["version_id"] = info["version_id"]
        uploaded.append(info["key"][len(prefix):])
        progress.step(i, len(files), f.name)
    if new:
        _save_ledger(src, prefix, ledger)
    message = f"Uploaded {len(uploaded)} clip{'' if len(uploaded) == 1 else 's'} under {prefix}capture/{collection}/{args.date}/"
    if getattr(args, "quiet", False):
        progress.say(message)
    else:
        print(json.dumps({"prefix": prefix, "uploaded": uploaded}, indent=2) if args.json else message)
    return 0


def _load_ledger(src, prefix: str) -> list:
    if src.head(prefix + UPLOAD_LEDGER) is None:
        return []
    return json.loads(src.get(prefix + UPLOAD_LEDGER))


def _save_ledger(src, prefix: str, ledger: dict) -> None:
    src.put(prefix + UPLOAD_LEDGER, json.dumps(list(ledger.values()), indent=2).encode(), "application/json")


def _label_options(args):
    from .models import load_tag_vocabulary
    from .pipeline import LabelOptions

    return LabelOptions(sample_every=args.sample_every, max_frames=args.max_frames, raw_fps=args.raw_fps,
                        box_threshold=args.box_threshold, tags=load_tag_vocabulary(args.tags),
                        prompt=_prompt(args.prompt),
                        device=args.device, actors=args.actors, batch_size=args.batch_size,
                        collection=check_name(args.collection, "--collection") if args.collection else None,
                        date=args.date)


def _prompt(value: str | None) -> str:
    from .models import PROMPT, tag_prompts

    tag_prompts(value or PROMPT, ["check"])  # ConfigError unless {} appears exactly once
    return value or PROMPT


def cmd_label(args) -> int:
    from .pipeline import run_labeling
    from .storage import Bucket

    prefix = normalize_prefix(args.prefix)
    if args.run_id:
        check_name(args.run_id, "--run-id")
    src = Bucket(source_credentials())
    opts = _label_options(args)
    try:
        result = run_labeling(src, prefix, args.run_id, opts, ray_address=args.ray_address)
    except KeyboardInterrupt:
        raise Interrupted("Interrupted before labeling started; nothing was labeled. Run the same "
                          "command again (add --run-id if the run id was already printed).") from None
    if args.json:
        print(json.dumps({"prefix": prefix, "run_id": result.run_id, "report": result.report}, indent=2))
    else:
        print(f"Run id: {result.run_id}")
        print(format_report(result.report))
    return 0


def cmd_show(args) -> int:
    from .pipeline import clip_summaries, labels_prefix, read_label_table, summarize
    from .storage import Bucket

    prefix = normalize_prefix(args.prefix)
    src = Bucket(source_credentials())
    table = read_label_table(src, prefix, check_name(args.run_id, "--run-id"))
    if table.num_rows == 0:
        raise PrerequisiteError(f"No labels under {labels_prefix(prefix, args.run_id)}.")
    if args.json:
        print(json.dumps({"prefix": prefix, "run_id": args.run_id, "clips": table.num_rows,
                          "labels": clip_summaries(table, args.limit)}, indent=2))
        return 0
    print(f"Labels for run {args.run_id}: {table.num_rows} clips")
    print(summarize(table, args.limit))
    return 0


def cmd_release(args) -> int:
    from .release import create_release
    from .storage import Bucket

    prefix = normalize_prefix(args.prefix)
    src = Bucket(source_credentials())
    manifest = create_release(src, prefix, check_name(args.run_id, "--run-id"), check_name(args.name, "--name"))
    out = {k: manifest[k] for k in ("release", "version", "run_id", "counts")}
    print(json.dumps(out, indent=2) if args.json else
          f"Release {manifest['release']} v{manifest['version']}: {manifest['counts']['label_files']} label "
          f"files, {manifest['counts']['clips']} clips.")
    return 0


def cmd_deliver(args) -> int:
    from .release import deliver
    from .storage import Bucket

    prefix = normalize_prefix(args.prefix)
    src = Bucket(source_credentials())
    dst = Bucket(delivery_credentials(), role="delivery")
    receipt = deliver(src, dst, prefix, check_name(args.name, "--name"), args.version)
    print(json.dumps(receipt, indent=2) if args.json else format_receipt(receipt))
    return 0


def cmd_demo(args) -> int:
    from .pipeline import clip_summaries, read_label_table, run_labeling, summarize
    from .release import create_release, deliver
    from .storage import Bucket

    prefix = normalize_prefix(args.prefix or default_prefix())
    clips = Path(args.examples) if args.examples else example_clips_dir()
    if not clips.is_dir():
        raise PrerequisiteError(f"Example clips not found at {clips}: pass --examples <folder>.")
    src = Bucket(source_credentials())
    dst = Bucket(delivery_credentials(), role="delivery")
    progress.say(f"Demo under prefix {prefix} (step 1 of 4: upload)")
    date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    up = argparse.Namespace(prefix=prefix, collection="demo", date=date, paths=[str(clips)], json=False,
                            quiet=True)
    cmd_upload(up)
    progress.say("Step 2 of 4: label with Ray Data")
    opts = _label_options(argparse.Namespace(
        sample_every=2.0, max_frames=16, raw_fps=args.raw_fps, box_threshold=0.5, tags=None, prompt=None,
        device=args.device, actors=None, batch_size=4, collection="demo", date=date))
    result = run_labeling(src, prefix, None, opts, ray_address=args.ray_address)
    progress.say("Step 3 of 4: write the release")
    create_release(src, prefix, result.run_id, "demo")
    progress.say("Step 4 of 4: deliver to the recipient bucket")
    receipt = deliver(src, dst, prefix, "demo")
    table = read_label_table(src, prefix, result.run_id)
    if args.json:
        print(json.dumps({"prefix": prefix, "run_id": result.run_id, "labels": clip_summaries(table),
                          "receipt": receipt, "report": result.report}, indent=2))
        return 0
    print(f"Prefix: {prefix}\nRun id: {result.run_id}\n")
    print(f"Label summary ({table.num_rows} clips):")
    print(summarize(table))
    print()
    print(format_receipt(receipt))
    print()
    print(format_report(result.report))
    print(f"\nRemove everything this demo wrote: {PROG} cleanup --prefix {prefix}")
    return 0


def cmd_cleanup(args) -> int:
    from .storage import Bucket

    prefix = normalize_prefix(args.prefix)
    src = Bucket(source_credentials())
    deleted = 0
    ledger = _load_ledger(src, prefix)
    progress.say(f"Deleting what {PROG} wrote under {prefix}: {len(ledger)} uploaded clips, labels, "
                 "releases and receipts; deliveries in the recipient bucket.")
    for i, item in enumerate(ledger, 1):
        if item.get("version_id"):
            src.delete_version(item["key"], item["version_id"])
            deleted += 1
        else:  # recorded before an upload that was interrupted: whatever landed at that key
            deleted += src.delete_exact_key_versions(item["key"])
        progress.step(i, len(ledger), item["key"][len(prefix):])
    aborted = 0
    for sub in ("labels/", "releases/", "receipts/", "_sample/"):
        aborted += src.abort_multipart_uploads(prefix + sub)
        deleted += src.delete_versions(prefix + sub)
    # An empty "directory" marker at the root prefix, which Arrow can create; never anything else.
    root = src.head(prefix)
    if root is not None and int(root.get("ContentLength", 1)) == 0:
        deleted += src.delete_exact_key_versions(prefix)
    try:
        dst = Bucket(delivery_credentials(), role="delivery")
        aborted += dst.abort_multipart_uploads(prefix + "deliveries/")
        deleted += dst.delete_versions(prefix + "deliveries/")
    except ConfigError:
        progress.say("Delivery variables not set: deliveries in the recipient bucket were left alone.")
    if args.json:
        print(json.dumps({"prefix": prefix, "deleted_versions": deleted, "aborted_uploads": aborted}, indent=2))
        return 0
    extra = f" and aborted {aborted} unfinished upload{'' if aborted == 1 else 's'}" if aborted else ""
    print(f"Deleted {deleted} object versions{extra} under {prefix}. Other objects under capture/ were left untouched.")
    return 0


# ---- formatting ---------------------------------------------------------------------------------

def format_report(report: dict) -> str:
    lines = [f"Throughput report (run {report['run_id']}):"]
    for i, a in enumerate(report.get("attempts", []), 1):
        gpu = a.get("gpu_utilization") or {}
        gpu_text = (f"{gpu['mean_pct']}% mean" if gpu.get("mean_pct") is not None else
                    "n/a (Apple GPU: NVML measures NVIDIA GPUs only)" if a.get("device") == "mps" else "n/a (no GPU)")
        n = a.get("clips_labeled", 0)
        lines.append(f"  attempt {i}: {a.get('status')}, {n} clip{'' if n == 1 else 's'} in "
                     f"{a.get('elapsed_s', 0)} s = {a.get('clips_per_second', 0)} clips/s, "
                     f"{progress.human_bytes(a.get('bytes_read', 0))} read, GPU utilization {gpu_text}, "
                     f"{a.get('nodes', '?')} node(s), {a.get('labeler_actors', '?')} labeler(s) on "
                     f"{a.get('device', '?')}, Ray {a.get('ray_version', '?')}")
    t = report.get("totals")
    if t:
        lines.append(f"  total: {t['clips']} clips ({t['clips_ok']} ok, {t['clips_error']} errors), "
                     f"{progress.human_bytes(t['bytes_read'])} read in {t['attempts']} attempt(s)")
    return "\n".join(lines)


def format_receipt(r: dict) -> str:
    iso = r["key_isolation"]
    return (f"Delivery receipt: release {r['release']} v{r['version']} -> {r['destination_prefix']}\n"
            f"  {r['objects']} objects, {progress.human_bytes(r['bytes'])}, {r['files_verified']} files "
            f"read back with matching SHA-256, manifest written last (sha256 {r['manifest_sha256'][:12]}...)\n"
            f"  delivery key on the source bucket: list {iso['list_source']}, read {iso['read_source']}")


# ---- parser -------------------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=PROG, description=(
        "Label captured video in Backblaze B2 with Ray Data batch inference (OpenCLIP tags, RT-DETR "
        "boxes), write Parquet labels to B2, and deliver verified releases to a separate bucket. "
        "A sample, not part of the official B2 CLI."))
    p.add_argument("--version", action="version", version=f"{PROG} {_version()}")
    sub = p.add_subparsers(dest="command", metavar="COMMAND")

    def common(sp, prefix_required=True):
        sp.add_argument("--prefix", required=prefix_required,
                        help="root prefix in both buckets, for example ray-data-b2-batch-inference/my-first-run/")
        sp.add_argument("--json", action="store_true", help="print the result as JSON")

    def label_opts(sp):
        sp.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto",
                        help="auto uses NVIDIA GPUs when Ray sees them, else the CPU")
        sp.add_argument("--raw-fps", type=_positive(float), default=20.0,
                        help="frame rate assumed for raw .hevc/.h264 streams, which carry no timestamps (default 20)")
        sp.add_argument("--ray-address", help="connect to a running Ray cluster, for example auto")

    s = sub.add_parser("upload", help="upload clips to capture/<collection>/<date>/")
    common(s)
    s.add_argument("paths", nargs="+", help="video files or folders")
    s.add_argument("--collection", required=True, help="collection name, for example drive-2026")
    s.add_argument("--date", type=_date, required=True, help="capture date, YYYY-MM-DD")
    s.set_defaults(func=cmd_upload)

    s = sub.add_parser("label", help="label clips with Ray Data and write Parquet labels")
    common(s)
    label_opts(s)
    s.add_argument("--run-id", help="resume this run instead of starting a new one")
    s.add_argument("--collection", help="only this collection")
    s.add_argument("--date", type=_date, help="only this capture date")
    s.add_argument("--sample-every", type=_positive(float), default=2.0, help="seconds between keyframes (default 2)")
    s.add_argument("--max-frames", type=_positive(int), default=16, help="keyframes per clip at most (default 16)")
    s.add_argument("--box-threshold", type=_threshold, default=0.5, help="minimum RT-DETR box score (default 0.5)")
    s.add_argument("--tags", help="JSON file of tag groups and labels (default: road scene, weather, light)")
    s.add_argument("--prompt", help="text CLIP scores each tag with, {} marking the label "
                   "(default: 'a dashcam photo of {}.'); set it for footage that is not from a dashcam")
    s.add_argument("--actors", type=_positive(int), help="labeler actors (default: one per GPU, or 1)")
    s.add_argument("--batch-size", type=_positive(int), default=4, help="clips per labeler batch (default 4)")
    s.set_defaults(func=cmd_label)

    s = sub.add_parser("show", help="print a label summary for a run")
    common(s)
    s.add_argument("--run-id", required=True)
    s.add_argument("--limit", type=_positive(int), default=20, help="clips to print (default 20)")
    s.set_defaults(func=cmd_show)

    s = sub.add_parser("release", help="write a versioned release of a finished run, manifest last")
    common(s)
    s.add_argument("--run-id", required=True)
    s.add_argument("--name", required=True, help="release name, for example drive-labels")
    s.set_defaults(func=cmd_release)

    s = sub.add_parser("deliver", help="copy a release to the recipient bucket with the delivery key")
    common(s)
    s.add_argument("--name", required=True)
    s.add_argument("--version", type=_positive(int), help="release version (default: latest)")
    s.set_defaults(func=cmd_deliver)

    s = sub.add_parser("demo", help="upload the example clips, label, release and deliver them")
    common(s, prefix_required=False)
    label_opts(s)
    s.add_argument("--examples", help="folder of clips to use instead of the bundled examples")
    s.set_defaults(func=cmd_demo)

    s = sub.add_parser("cleanup", help="delete what this tool wrote under a prefix, in both buckets")
    common(s)
    s.set_defaults(func=cmd_cleanup)
    return p


def main(argv: list[str] | None = None) -> int:
    signals.install()
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 2
    try:
        return args.func(args)
    except Interrupted as exc:
        print(f"{PROG}: {exc}", file=sys.stderr)
        return exc.exit_code
    except SampleError as exc:
        print(f"{PROG}: error: {exc}", file=sys.stderr)
        return exc.exit_code
    except KeyboardInterrupt:
        print(f"{PROG}: interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
