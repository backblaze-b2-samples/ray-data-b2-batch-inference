"""Versioned label releases and their delivery into a separate recipient bucket.

Release (source bucket, source key):

    releases/<name>/v<n>/labels/<partition>/<file>.parquet   copies of the run's label files
    releases/<name>/v<n>/manifest.json                        written last

A version exists once its manifest exists. An interrupted release is finished by running the
command again for the same run: it reuses the unfinished version only when every file in it
belongs to that run, and otherwise takes the next version number.

Delivery (recipient bucket, delivery key):

    deliveries/<name>/v<n>/labels/...                         the release's label files
    deliveries/<name>/v<n>/manifest.json                      written last

Delivery starts only when the delivery key can neither list nor read the source bucket, and only
into a delivery prefix that holds nothing but this release's files. Every file is checked against
the manifest's SHA-256 before upload and read back through the delivery key after upload; the
manifest is read back and compared too, and the prefix must then hold exactly the release. The
receipt goes to receipts/<name>/v<n>.json in the source bucket.
"""

from __future__ import annotations

import json
import re

from . import progress
from .errors import AccessDenied, ConfigError, IntegrityError, PrerequisiteError
from .pipeline import labels_prefix, load_run, now, read_label_table
from .storage import Bucket, sha256

MANIFEST = "manifest.json"
_VERSION_RE = re.compile(r"^v(\d+)/")


def release_prefix(prefix: str, name: str, version: int) -> str:
    return f"{prefix}releases/{name}/v{version}/"


def delivery_prefix(prefix: str, name: str, version: int) -> str:
    return f"{prefix}deliveries/{name}/v{version}/"


def _versions(src: Bucket, prefix: str, name: str) -> tuple[set[int], dict[int, set[str]]]:
    """(versions with a manifest, files of every started version relative to its prefix)."""
    base = f"{prefix}releases/{name}/"
    complete: set[int] = set()
    started: dict[int, set[str]] = {}
    for obj in src.list(base):
        rest = obj["Key"][len(base):]
        m = _VERSION_RE.match(rest)
        if not m:
            continue
        v = int(m.group(1))
        started.setdefault(v, set()).add(rest[m.end():])
        if rest[m.end():] == MANIFEST:
            complete.add(v)
    return complete, started


def latest_version(src: Bucket, prefix: str, name: str) -> int:
    complete, _ = _versions(src, prefix, name)
    if not complete:
        raise PrerequisiteError(f"No release '{name}' under {prefix}releases/: run b2-video-labels release first.")
    return max(complete)


def create_release(src: Bucket, prefix: str, run_id: str, name: str) -> dict:
    run = load_run(src, prefix, run_id)
    if run is None:
        raise PrerequisiteError(f"No labeling run '{run_id}' under {prefix}labels/.")
    table = read_label_table(src, prefix, run_id)
    keys = table["clip_key"].to_pylist()
    expected = {c["key"] for c in run["clips"]}
    if set(keys) != expected or len(keys) != len(set(keys)):
        raise IntegrityError(f"Run '{run_id}' is incomplete ({len(set(keys))} of {len(expected)} clips): "
                             "finish it with b2-video-labels label --run-id first.")

    lbase = labels_prefix(prefix, run_id)
    files = sorted(o["Key"] for o in src.list(lbase) if o["Key"].endswith(".parquet"))
    mine = {"labels/" + key[len(lbase):] for key in files}
    complete, started = _versions(src, prefix, name)
    # Finish an interrupted release of this same run; never mix in another run's files.
    resumable = [v for v, rels in started.items() if v not in complete and rels <= mine]
    version = max(resumable) if resumable else max(set(started) | {0}) + 1
    dest = release_prefix(prefix, name, version)
    progress.say(f"Writing release {name} v{version}: {len(files)} label files ...")
    entries = []
    for i, key in enumerate(files, 1):
        body = src.get(key)
        rel = "labels/" + key[len(lbase):]
        src.put(dest + rel, body)
        entries.append({"path": rel, "size": len(body), "sha256": sha256(body)})
        progress.step(i, len(files), rel)

    rows = sorted(table.to_pylist(), key=lambda r: r["clip_key"])
    manifest = {
        "release": name, "version": version, "created_at": now(), "run_id": run_id,
        "models": run["params"]["models"],
        "label_files": entries,
        "clips": [{"key": r["clip_key"], "size": r["clip_bytes"], "sha256": r["clip_sha256"],
                   "status": r["status"]} for r in rows],
        "counts": {"label_files": len(entries), "clips": len(rows),
                   "clips_ok": sum(r["status"] == "ok" for r in rows)},
    }
    src.put(dest + MANIFEST, json.dumps(manifest, indent=2).encode(), "application/json")
    progress.say(f"Release {name} v{version} written under {dest} (manifest last).")
    return manifest


def check_isolation(dst: Bucket, src_bucket_name: str, prefix: str, probe_key: str) -> dict:
    """Prove the delivery key cannot list or read the source bucket."""
    result = {}
    probe = Bucket(dst.creds, role="delivery")
    try:
        probe.client.list_objects_v2(Bucket=src_bucket_name, Prefix=prefix, MaxKeys=1)
        result["list_source"] = "allowed"
    except Exception as exc:  # noqa: BLE001
        result["list_source"] = "denied" if _denied(exc) else f"error: {type(exc).__name__}"
    try:
        probe.client.get_object(Bucket=src_bucket_name, Key=probe_key)["Body"].read()
        result["read_source"] = "allowed"
    except Exception as exc:  # noqa: BLE001
        result["read_source"] = "denied" if _denied(exc) else f"error: {type(exc).__name__}"
    result["isolated"] = result["list_source"] == "denied" and result["read_source"] == "denied"
    return result


def _denied(exc: BaseException) -> bool:
    from .storage import is_denied

    return is_denied(exc)


def deliver(src: Bucket, dst: Bucket, prefix: str, name: str, version: int | None = None) -> dict:
    version = version or latest_version(src, prefix, name)
    rprefix = release_prefix(prefix, name, version)
    if src.head(rprefix + MANIFEST) is None:
        raise PrerequisiteError(f"Release {name} v{version} has no manifest: run b2-video-labels release again.")
    manifest_body = src.get(rprefix + MANIFEST)
    manifest = json.loads(manifest_body)
    dprefix = delivery_prefix(prefix, name, version)

    progress.say("Checking that the delivery key cannot list or read the source bucket ...")
    isolation = check_isolation(dst, src.name, prefix, rprefix + MANIFEST)
    if not isolation["isolated"]:
        raise ConfigError(
            f"The delivery key is not isolated from the source bucket (list {isolation['list_source']}, "
            f"read {isolation['read_source']}): nothing was delivered. Create it for the recipient bucket "
            "only, as docs/setup-b2.md says, and run deliver again.")

    files = manifest["label_files"]
    expected = {dprefix + f["path"] for f in files} | {dprefix + MANIFEST}
    extra = sorted({o["Key"] for o in dst.list(dprefix)} - expected)
    if extra:
        raise IntegrityError(
            f"{len(extra)} object{'' if len(extra) == 1 else 's'} under {dprefix} "
            f"{'is' if len(extra) == 1 else 'are'} not part of release {name} v{version} "
            f"(first: {extra[0][len(dprefix):]}): nothing was delivered. Remove them or deliver another version.")
    total = sum(f["size"] for f in files)
    progress.say(f"Delivering {name} v{version}: {len(files)} files, {progress.human_bytes(total)} ...")
    delivered = []
    for i, f in enumerate(files, 1):
        body = src.get(rprefix + f["path"])
        if sha256(body) != f["sha256"] or len(body) != f["size"]:
            raise IntegrityError(f"Release file {f['path']} does not match its manifest checksum.")
        try:
            dst.put(dprefix + f["path"], body)
            echoed = dst.get(dprefix + f["path"])
        except AccessDenied as exc:
            raise AccessDenied(dprefix, "delivery", invalid_key=exc.invalid_key) from None
        if sha256(echoed) != f["sha256"]:
            raise IntegrityError(f"Delivered file {f['path']} reads back with a different checksum.")
        delivered.append({"path": f["path"], "size": f["size"], "sha256": f["sha256"], "verified": True})
        progress.step(i, len(files), f["path"])

    try:
        dst.put(dprefix + MANIFEST, manifest_body, "application/json")
    except AccessDenied as exc:
        raise AccessDenied(dprefix, "delivery", invalid_key=exc.invalid_key) from None
    if sha256(dst.get(dprefix + MANIFEST)) != sha256(manifest_body):
        raise IntegrityError("The delivered manifest reads back with a different checksum.")
    landed = {o["Key"] for o in dst.list(dprefix)}
    if landed != expected:
        raise IntegrityError(f"{dprefix} does not hold exactly release {name} v{version} after delivery "
                             f"({len(landed)} objects, {len(expected)} expected).")

    receipt = {
        "release": name, "version": version, "delivered_at": now(),
        "destination_prefix": dprefix,
        "objects": len(delivered) + 1,
        "bytes": total + len(manifest_body),
        "manifest_sha256": sha256(manifest_body),
        "files_verified": len(delivered),
        "manifest_written_last": True,
        "key_isolation": isolation,
    }
    src.put(f"{prefix}receipts/{name}/v{version}.json", json.dumps(receipt, indent=2).encode(),
            "application/json")
    progress.say(f"Delivered {name} v{version}: {receipt['objects']} objects, all checksums verified.")
    return receipt
