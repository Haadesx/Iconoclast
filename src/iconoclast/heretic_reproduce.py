# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026 Varesh Patel + contributors

"""Bounded Heretic recipe loading and public Grimoire collection.

Recipe locators may be local paths, HTTP(S) URLs, or ``hf://owner/repo``
public Hub model references. Recipe loading delegates the full Grimoire v4
schema to the existing strict replay parser. Collection deliberately stores
raw manifest bytes so older public recipes remain byte-for-byte preserved.
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import urlopen

if TYPE_CHECKING:
    from .heretic_config import GrimoireRecipe

MANIFEST_PATH = "reproduce/reproduce.json"
MAX_RECIPE_BYTES = 1024 * 1024
DEFAULT_TIMEOUT = 30.0

_SAFE_COMPONENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}\Z")
_SAFE_REVISION = re.compile(r"[A-Za-z0-9._/-]{1,128}\Z")
_FULL_COMMIT = re.compile(r"[0-9a-fA-F]{7,64}\Z")


class RecipeError(ValueError):
    """Invalid locator, unsafe output name, or bounded-input violation."""


@dataclass(frozen=True)
class CollectionSummary:
    scanned: int = 0
    found: int = 0
    downloaded: int = 0
    already_stored: int = 0
    skipped: int = 0


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise RecipeError(f"{name} must be a positive integer")
    return value


def _timeout(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RecipeError("timeout must be a positive number")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise RecipeError("timeout must be a positive number")
    return number


def _bounded_bytes(data: bytes, max_bytes: int, source: str) -> bytes:
    if len(data) > max_bytes:
        raise RecipeError(
            f"{source} exceeds the {max_bytes}-byte recipe limit"
        )
    return data


def _read_bounded_path(path: Path, max_bytes: int) -> bytes:
    try:
        if path.stat().st_size > max_bytes:
            raise RecipeError(
                f"{path} exceeds the {max_bytes}-byte recipe limit"
            )
        with path.open("rb") as stream:
            data = stream.read(max_bytes + 1)
    except OSError as error:
        raise RecipeError(f"cannot read recipe {path}: {error}") from error
    return _bounded_bytes(data, max_bytes, str(path))


def _http_url(locator: str) -> str:
    url = locator.replace("/blob/", "/raw/").replace(
        "/src/branch/", "/raw/branch/"
    )
    try:
        parts = urlsplit(url)
    except ValueError as error:
        raise RecipeError(f"invalid recipe URL: {locator}") from error
    if parts.scheme.lower() not in ("http", "https") or not parts.netloc:
        raise RecipeError(f"unsupported recipe URL: {locator}")
    if parts.username is not None or parts.password is not None:
        raise RecipeError("recipe URLs must not contain credentials")
    return url


def _read_http(locator: str, max_bytes: int, timeout: float) -> bytes:
    url = _http_url(locator)
    try:
        with urlopen(url, timeout=timeout) as response:
            content_length = response.headers.get("Content-Length")
            if content_length is not None:
                try:
                    declared = int(content_length)
                except (TypeError, ValueError):
                    declared = 0
                if declared > max_bytes:
                    raise RecipeError(
                        f"{url} declares {declared} bytes, above the "
                        f"{max_bytes}-byte recipe limit"
                    )
            data = response.read(max_bytes + 1)
    except RecipeError:
        raise
    except (HTTPError, URLError, TimeoutError, OSError, ValueError) as error:
        raise RecipeError(f"cannot read recipe {url}: {error}") from error

    if not isinstance(data, bytes):
        raise RecipeError(f"recipe response from {url} was not bytes")
    return _bounded_bytes(data, max_bytes, url)


def _safe_component(value: Any, name: str) -> str:
    if (
        not isinstance(value, str)
        or not _SAFE_COMPONENT.fullmatch(value)
        or value in {".", ".."}
    ):
        raise RecipeError(f"unsafe {name}: {value!r}")
    return value


def _safe_revision(value: Any) -> str:
    if (
        not isinstance(value, str)
        or not _SAFE_REVISION.fullmatch(value)
        or value.startswith("/")
        or value.endswith("/")
        or ".." in value.split("/")
    ):
        raise RecipeError(f"unsafe Hub revision: {value!r}")
    return value


def _hub_locator(locator: str) -> tuple[str, str | None]:
    body = locator.split("://", 1)[1]
    if "@" in body:
        repository, revision = body.rsplit("@", 1)
        revision = _safe_revision(revision)
    else:
        repository, revision = body, None
    parts = repository.split("/")
    if len(parts) != 2:
        raise RecipeError(
            "Hub recipe locators must use hf://owner/repository[@revision]"
        )
    owner = _safe_component(parts[0], "Hub owner")
    name = _safe_component(parts[1], "Hub repository")
    return f"{owner}/{name}", revision


def _read_hub(
    locator: str,
    revision: str | None,
    timeout: float,
    max_bytes: int,
) -> bytes:
    repository, located_revision = _hub_locator(locator)
    if revision is not None:
        revision = _safe_revision(revision)
    elif located_revision is not None:
        revision = located_revision

    from huggingface_hub import hf_hub_url

    return _read_http(hf_hub_url(repository, MANIFEST_PATH, revision=revision), max_bytes, timeout)


def _materialize_download(value: Any, max_bytes: int, source: str) -> bytes:
    if isinstance(value, (str, os.PathLike)):
        return _read_bounded_path(Path(value), max_bytes)
    if isinstance(value, (bytes, bytearray)):
        return _bounded_bytes(bytes(value), max_bytes, source)
    raise RecipeError(f"unsupported download result for {source}")


def read_recipe_bytes(
    locator: str | Path,
    *,
    revision: str | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    max_bytes: int = MAX_RECIPE_BYTES,
) -> bytes:
    """Read a bounded recipe from a local path, URL, or ``hf://`` locator."""

    max_bytes = _positive_int(max_bytes, "max_bytes")
    timeout = _timeout(timeout)
    text = str(locator)
    lower = text.lower()

    if lower.startswith(("http://", "https://")):
        return _read_http(text, max_bytes, timeout)
    if lower.startswith(("hf://", "huggingface://")):
        return _read_hub(text, revision, timeout, max_bytes)

    path = Path(text).expanduser()
    if not path.is_file():
        raise RecipeError(f"recipe not found: {path}")
    return _read_bounded_path(path, max_bytes)


def _json_document(
    data: bytes | bytearray | str,
    source: str,
    max_bytes: int,
) -> dict[str, Any]:
    if isinstance(data, str):
        raw = data.encode("utf-8")
    elif isinstance(data, (bytes, bytearray)):
        raw = bytes(data)
    else:
        raise RecipeError(f"{source} is not text or bytes")
    raw = _bounded_bytes(raw, max_bytes, source)

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise RecipeError(f"{source} is not valid UTF-8") from error

    def reject_constant(value: str) -> None:
        raise RecipeError(f"{source} contains non-finite JSON value {value}")

    try:
        payload = json.loads(text, parse_constant=reject_constant)
    except RecipeError:
        raise
    except json.JSONDecodeError as error:
        raise RecipeError(f"{source} is not valid JSON: {error}") from error
    if not isinstance(payload, Mapping):
        raise RecipeError(f"{source} must contain a JSON object")
    return dict(payload)


def load_reproduction_information(
    locator: str | Path,
    *,
    revision: str | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    max_bytes: int = MAX_RECIPE_BYTES,
) -> dict[str, Any]:
    """Read a raw reproduction document without requiring a v4 schema.

    This is the environment-preflight counterpart to :func:`load_recipe`: it
    keeps optional timestamp/system/environment fields available to callers
    while still bounding the input.
    """

    max_bytes = _positive_int(max_bytes, "max_bytes")
    timeout = _timeout(timeout)
    data = read_recipe_bytes(
        locator,
        revision=revision,
        timeout=timeout,
        max_bytes=max_bytes,
    )
    return _json_document(data, str(locator), max_bytes)


def parse_recipe_bytes(
    data: bytes | bytearray | str,
    *,
    export_format: str | None = None,
    source: str = "<recipe>",
    max_bytes: int = MAX_RECIPE_BYTES,
) -> "GrimoireRecipe":
    """Parse recipe bytes with the existing strict Grimoire v4 parser."""

    max_bytes = _positive_int(max_bytes, "max_bytes")
    payload = _json_document(data, source, max_bytes)

    from .heretic_config import _parse_grimoire_recipe

    return _parse_grimoire_recipe(payload, export_format=export_format)


def load_recipe(
    locator: str | Path,
    *,
    revision: str | None = None,
    export_format: str | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    max_bytes: int = MAX_RECIPE_BYTES,
) -> "GrimoireRecipe":
    """Read and strictly validate a Grimoire v4 recipe for native replay."""

    data = read_recipe_bytes(
        locator,
        revision=revision,
        timeout=timeout,
        max_bytes=max_bytes,
    )
    return parse_recipe_bytes(
        data,
        export_format=export_format,
        source=str(locator),
        max_bytes=max_bytes,
    )


def _field(value: Any, name: str) -> Any:
    if isinstance(value, Mapping):
        return value.get(name)
    return getattr(value, name, None)


def _model_parts(model_id: Any) -> tuple[str, str]:
    if not isinstance(model_id, str):
        raise RecipeError(f"unsafe model id: {model_id!r}")
    parts = model_id.split("/")
    if len(parts) != 2:
        raise RecipeError(f"unsafe model id: {model_id!r}")
    return (
        _safe_component(parts[0], "model owner"),
        _safe_component(parts[1], "model repository"),
    )


def _atomic_write(path: Path, data: bytes) -> bool:
    """Publish a complete file only if the archive path is free."""

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    temporary_path = Path(temporary)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary_path, path)
        except FileExistsError:
            return False
        return True
    finally:
        with suppress(FileNotFoundError):
            temporary_path.unlink()


def _commit_oid(path_info: Any) -> str:
    last_commit = _field(path_info, "last_commit")
    oid = _field(last_commit, "oid")
    if not isinstance(oid, str) or not _FULL_COMMIT.fullmatch(oid):
        raise RecipeError(f"unsafe repository commit: {oid!r}")
    return oid


def collect_reproducibles(
    destination: str | Path,
    *,
    max_models: int | None = None,
    max_bytes: int = MAX_RECIPE_BYTES,
    timeout: float = DEFAULT_TIMEOUT,
    api: Any = None,
    download: Any = None,
) -> CollectionSummary:
    """Collect public Heretic reproducibility manifests without parsing them.

    The default scans every matching public listing, as upstream does. Callers
    may pass ``max_models`` to bound a test or a targeted run. Output uses the
    upstream ``huggingface.co/<owner>/<repo>-<commit7>.json`` layout. Manifests
    are written atomically and never overwritten, so older public recipes remain
    exactly as downloaded.
    """

    max_bytes = _positive_int(max_bytes, "max_bytes")
    timeout = _timeout(timeout)
    if max_models is not None:
        max_models = _positive_int(max_models, "max_models")

    root = Path(destination).expanduser()
    if root.exists() and not root.is_dir():
        raise RecipeError(f"collection destination is not a directory: {root}")
    root.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import HfApi, get_hf_file_metadata, hf_hub_download, hf_hub_url
    from huggingface_hub.utils import GatedRepoError, HfHubHTTPError, LocalTokenNotFoundError

    if api is None:
        api = HfApi()

    scanned = found = downloaded = already_stored = skipped = 0
    list_kwargs = {
        "filter": ["heretic", "reproducible"],
        "sort": "created_at",
        "expand": ["gated", "private", "tags"],
        "token": False,
    }
    if max_models is not None:
        list_kwargs["limit"] = max_models
    models = api.list_models(**list_kwargs)

    for model in models:
        if max_models is not None and scanned >= max_models:
            break
        scanned += 1

        if _field(model, "private"):
            skipped += 1
            continue

        model_id = _field(model, "id")
        tags = _field(model, "tags") or ()
        if "gguf" in tags:
            skipped += 1
            continue

        try:
            owner, repository = _model_parts(model_id)
        except RecipeError:
            skipped += 1
            continue

        gated = bool(_field(model, "gated"))
        try:
            if gated:
                api.auth_check(model_id, repo_type="model", token=True)
                if _field(api.model_info(model_id, token=False, timeout=timeout), "private"):
                    skipped += 1
                    continue
            paths = api.get_paths_info(model_id, MANIFEST_PATH, expand=True, token=gated)
            if not paths:
                skipped += 1
                continue
            oid = _commit_oid(paths[0])
        except (RecipeError, GatedRepoError, HfHubHTTPError, LocalTokenNotFoundError):
            skipped += 1
            continue

        found += 1
        target = (
            root / "huggingface.co" / owner / f"{repository}-{oid[:7].lower()}.json"
        )
        if target.exists():
            already_stored += 1
            continue

        try:
            url = hf_hub_url(model_id, MANIFEST_PATH, revision=oid)
            if download is None and not gated:
                data = _read_http(url, max_bytes, timeout)
            else:
                if gated and download is None:
                    size = get_hf_file_metadata(url, token=True, timeout=timeout).size
                    if size is None or size > max_bytes:
                        skipped += 1
                        continue
                result = (download or hf_hub_download)(
                    model_id, MANIFEST_PATH, revision=oid, repo_type="model",
                    token=gated, etag_timeout=timeout,
                )
                data = _materialize_download(result, max_bytes, model_id)
            if gated and _field(api.model_info(model_id, token=False, timeout=timeout), "private"):
                skipped += 1
                continue
        except (RecipeError, GatedRepoError, HfHubHTTPError, LocalTokenNotFoundError):
            skipped += 1
            continue
        if _atomic_write(target, data):
            downloaded += 1
        else:
            already_stored += 1

    return CollectionSummary(
        scanned=scanned,
        found=found,
        downloaded=downloaded,
        already_stored=already_stored,
        skipped=skipped,
    )
