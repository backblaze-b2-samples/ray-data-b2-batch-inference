"""Configuration from the B2_* environment variables, with gaps filled from ./.env."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from .errors import ConfigError

USER_AGENT = "b2ai-ray-data-batch-inference"

SOURCE_VARS = ("B2_APPLICATION_KEY_ID", "B2_APPLICATION_KEY", "B2_BUCKET_NAME", "B2_REGION")
DELIVERY_VARS = ("B2_APPLICATION_KEY_ID_2", "B2_APPLICATION_KEY_2", "B2_BUCKET_NAME_2")

_REGION_RE = re.compile(r"^[a-z]{2}-[a-z]+-\d{3}$")


def _read_dotenv(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        values[key] = value
    return values


def _lookup(names: tuple[str, ...], env: dict[str, str] | None) -> dict[str, str]:
    source = os.environ if env is None else env
    dotenv = _read_dotenv(Path.cwd() / ".env") if env is None else {}
    found = {n: (source.get(n) or dotenv.get(n) or "").strip() for n in names}
    missing = [n for n, v in found.items() if not v]
    if missing:
        raise ConfigError(
            "Missing " + ", ".join(missing) + ". Set them in the environment or in a .env in the "
            "current directory (copy .env.example); see docs/setup-b2.md."
        )
    return found


@dataclass(frozen=True)
class Credentials:
    key_id: str
    key: str
    bucket: str
    region: str

    @property
    def endpoint(self) -> str:
        return f"https://s3.{self.region}.backblazeb2.com"

    def __repr__(self) -> str:  # never print secrets or the bucket name
        return f"Credentials(region={self.region!r})"


def _check_region(region: str) -> str:
    if not _REGION_RE.match(region):
        raise ConfigError(
            "B2_REGION must be the region part of the bucket's S3 endpoint, the text between "
            "'s3.' and '.backblazeb2.com' (two letters, a word and three digits)."
        )
    return region


def source_credentials(env: dict[str, str] | None = None) -> Credentials:
    v = _lookup(SOURCE_VARS, env)
    return Credentials(v["B2_APPLICATION_KEY_ID"], v["B2_APPLICATION_KEY"], v["B2_BUCKET_NAME"],
                       _check_region(v["B2_REGION"]))


def delivery_credentials(env: dict[str, str] | None = None) -> Credentials:
    """The recipient bucket and its scoped key. Same region as the source bucket."""
    region = _check_region(_lookup(("B2_REGION",), env)["B2_REGION"])
    v = _lookup(DELIVERY_VARS, env)
    return Credentials(v["B2_APPLICATION_KEY_ID_2"], v["B2_APPLICATION_KEY_2"], v["B2_BUCKET_NAME_2"],
                       region)


_PREFIX_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]*/$")


def normalize_prefix(prefix: str) -> str:
    """A root prefix: no leading slash, ends with exactly one slash, no '..' segments."""
    p = prefix.strip().lstrip("/")
    if p and not p.endswith("/"):
        p += "/"
    if not p or not _PREFIX_RE.match(p) or "//" in p or any(s in ("..", ".") for s in p.split("/")):
        raise ConfigError(
            f"Invalid --prefix '{prefix}': use letters, digits, '.', '_', '-' and '/' segments, "
            "for example ray-data-b2-batch-inference/my-first-run/"
        )
    return p


_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def check_name(value: str, what: str) -> str:
    if not _NAME_RE.match(value):
        raise ConfigError(f"Invalid {what} '{value}': 1 to 64 letters, digits, '.', '_' or '-'.")
    return value
