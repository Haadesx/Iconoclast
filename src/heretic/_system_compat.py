# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
#
# Local support bridge for the stock Heretic 2.1 `heretic.utils` module.
# The upstream `heretic.system` helpers depend on `py-cpuinfo` and report
# `heretic-llm` installation metadata. Neither applies to this wheel, so this
# bridge keeps the stock return shapes while reading `iconoclast-llm` and
# using only already-declared dependencies.

from __future__ import annotations

import gc
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
from dataclasses import dataclass
from typing import Any

import torch

DISTRIBUTION_NAME = "iconoclast-llm"


@dataclass
class HereticVersionInfo:
    """Installation details in the shape expected by `heretic.utils`."""

    version: str
    origin: str | None
    is_standard_pypi: bool
    metadata: dict[str, Any]


def _distribution() -> importlib.metadata.Distribution | None:
    try:
        return importlib.metadata.distribution(DISTRIBUTION_NAME)
    except importlib.metadata.PackageNotFoundError:
        return None


def get_heretic_version_info() -> HereticVersionInfo:
    """Report the installed ICONOCLAST distribution and how it was installed."""

    distribution = _distribution()
    if distribution is None:
        # Source checkouts and test runs are not installed distributions.
        return HereticVersionInfo(
            version="unknown",
            origin="Local",
            is_standard_pypi=False,
            metadata={"type": "local", "reason": "distribution not installed"},
        )

    base_version = distribution.version.lstrip("v")

    try:
        direct_url_content = distribution.read_text("direct_url.json")
    except Exception:
        direct_url_content = None

    origin_metadata: dict[str, Any] = {"type": "unknown"}

    if not direct_url_content:
        origin_metadata["type"] = "pypi"
        return HereticVersionInfo(
            version=base_version,
            origin="PyPI",
            is_standard_pypi=True,
            metadata=origin_metadata,
        )

    try:
        data = json.loads(direct_url_content)
    except (TypeError, ValueError):
        data = {}

    vcs_info = data.get("vcs_info")
    if isinstance(vcs_info, dict) and vcs_info.get("vcs") == "git":
        commit_hash = vcs_info.get("commit_id", "unknown")
        repo_url = data.get("url", "unknown_repo")
        requested_revision = vcs_info.get("requested_revision")
        if requested_revision:
            origin = f"Git ({repo_url}@{requested_revision} - commit: {commit_hash})"
        else:
            origin = f"Git ({repo_url} @ {commit_hash})"
        origin_metadata.update(
            {
                "type": "git",
                "url": repo_url,
                "commit_hash": commit_hash,
                "requested_revision": requested_revision,
            }
        )
        return HereticVersionInfo(
            version=base_version,
            origin=origin,
            is_standard_pypi=False,
            metadata=origin_metadata,
        )

    url = data.get("url")
    if isinstance(url, str) and url.startswith("file://"):
        origin_metadata["type"] = "local"
        return HereticVersionInfo(
            version=base_version,
            origin="Local",
            is_standard_pypi=False,
            metadata=origin_metadata,
        )

    return HereticVersionInfo(
        version=base_version,
        origin=None,
        is_standard_pypi=False,
        metadata=origin_metadata,
    )


def get_package_version(name: str) -> str:
    """Installed package version without local build suffixes such as +cu128."""

    normalized_name = name.lower().replace("_", "-")
    version_str = importlib.metadata.version(normalized_name)
    return version_str.split("+")[0] if "+" in version_str else version_str


def get_requirements_dict() -> dict[str, str]:
    """Direct and transitive requirements of the package and core libraries."""

    packages_to_check = [DISTRIBUTION_NAME, "torch", "torchaudio", "torchvision"]
    visited: set[str] = set()
    required_packages: set[str] = set()

    while packages_to_check:
        package = packages_to_check.pop(0)
        normalized_package = package.lower().replace("_", "-")
        if normalized_package in visited:
            continue
        visited.add(normalized_package)

        try:
            distribution = importlib.metadata.distribution(normalized_package)
        except importlib.metadata.PackageNotFoundError:
            continue

        required_packages.add(normalized_package)
        for requirement in distribution.requires or ():
            if ";" in requirement and "extra ==" in requirement:
                continue
            match = re.match(r"^([a-zA-Z0-9_\-]+)", requirement)
            if match:
                dependency = match.group(0).lower().replace("_", "-")
                if dependency not in visited:
                    packages_to_check.append(dependency)

    version_info = get_heretic_version_info()
    dependencies: dict[str, str] = {}
    for package in sorted(required_packages):
        if package == DISTRIBUTION_NAME and not version_info.is_standard_pypi:
            continue
        dependencies[package] = get_package_version(package)
    return dependencies


def is_xpu_available() -> bool:
    xpu = getattr(torch, "xpu", None)
    try:
        return bool(xpu is not None and xpu.is_available())
    except (AttributeError, RuntimeError):
        return False


def _nvidia_driver_version() -> str | None:
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return output.strip().splitlines()[0]
    except (subprocess.CalledProcessError, FileNotFoundError, IndexError):
        return None


def _command_value(command: list[str], label: str) -> str | None:
    try:
        output = subprocess.check_output(
            command,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    for line in output.splitlines():
        if label in line:
            return line.split(":")[-1].strip()
    return None


def _mps_driver_version() -> str | None:
    try:
        return subprocess.check_output(
            ["sw_vers", "-productVersion"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def _backend(name: str) -> Any | None:
    backend = getattr(torch, name, None)
    if backend is None:
        return None
    try:
        return backend if backend.is_available() else None
    except (AttributeError, RuntimeError):
        return None


def empty_cache() -> None:
    """Clear the backend cache and collect garbage, as the upstream helper does."""

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif is_xpu_available():
        torch.xpu.empty_cache()
    else:
        for name in ("mlu", "sdaa", "musa"):
            backend = _backend(name)
            if backend is not None:
                backend.empty_cache()
                break
        else:
            mps = getattr(torch.backends, "mps", None)
            if mps is not None and mps.is_available():
                torch.mps.empty_cache()

    gc.collect()


def get_accelerator_info_dict() -> dict[str, Any]:
    """Accelerator details in the same shape as the upstream helper."""

    if torch.cuda.is_available():
        count = torch.cuda.device_count()
        is_rocm = getattr(torch.version, "hip", None) is not None
        info: dict[str, Any] = {
            "type": "ROCm" if is_rocm else "CUDA",
            "api_name": "HIP Version" if is_rocm else "CUDA Version",
            "api_version": torch.version.hip if is_rocm else torch.version.cuda,
            "driver_version": _command_value(["amd-smi", "version"], "Driver")
            if is_rocm
            else _nvidia_driver_version(),
            "devices": [],
        }
        for index in range(count):
            try:
                vram = torch.cuda.get_device_properties(index).total_memory / (1024**3)
                vram_gb = round(vram, 2)
            except (AttributeError, RuntimeError):
                vram_gb = None
            device: dict[str, Any] = {"name": torch.cuda.get_device_name(index)}
            if vram_gb is not None:
                device["vram_gb"] = vram_gb
            info["devices"].append(device)
        return info

    if is_xpu_available():
        backend = torch.xpu
        return {
            "type": "XPU",
            "api_name": None,
            "api_version": None,
            "driver_version": _command_value(["xpu-smi", "discovery"], "Driver Version"),
            "devices": [
                {"name": backend.get_device_name(index)}
                for index in range(backend.device_count())
            ],
        }

    for name, label in (("mlu", "MLU"), ("sdaa", "SDAA"), ("musa", "MUSA")):
        backend = _backend(name)
        if backend is not None:
            return {
                "type": label,
                "api_name": None,
                "api_version": None,
                "driver_version": None,
                "devices": [
                    {"name": backend.get_device_name(index)}
                    for index in range(backend.device_count())
                ],
            }

    npu = _backend("npu")
    if npu is not None:
        return {
            "type": "NPU",
            "api_name": "CANN Version",
            "api_version": getattr(torch.version, "cann", None),
            "driver_version": _command_value(
                ["npu-smi", "info", "-t", "board", "-i", "0"], "Software Version"
            ),
            "devices": [],
        }

    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return {
            "type": "MPS",
            "api_name": None,
            "api_version": None,
            "driver_version": _mps_driver_version(),
            "devices": [{"name": "Apple Metal"}],
        }

    return {"type": None}


def get_cpu_info_dict() -> dict[str, str | int | None]:
    """CPU identifiers without the optional `py-cpuinfo` dependency."""

    brand: str | None = None
    vendor: str | None = None
    family: str | None = None
    model: str | None = None
    stepping: str | None = None

    if platform.system() == "Linux":
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as info:
                for line in info:
                    label, _, value = line.partition(":")
                    label = label.strip()
                    value = value.strip()
                    if label == "model name" and brand is None:
                        brand = value
                    elif label == "vendor_id" and vendor is None:
                        vendor = value
                    elif label == "cpu family" and family is None:
                        family = value
                    elif label == "model" and model is None:
                        model = value
                    elif label == "stepping" and stepping is None:
                        stepping = value
        except OSError:
            pass

    def as_int(value: str | None) -> int | None:
        return int(value) if value is not None and value.isdigit() else None

    return {
        "brand": brand or platform.processor() or None,
        "vendor": vendor,
        "family": as_int(family),
        "model": as_int(model),
        "stepping": as_int(stepping),
    }


def get_python_env_info_dict() -> dict[str, str]:
    if "CONDA_PREFIX" in os.environ:
        environment = "Conda"
    elif hasattr(sys, "base_prefix") and sys.base_prefix != sys.prefix:
        environment = "Virtualenv/Venv"
    else:
        environment = "System"

    return {
        "version": platform.python_version(),
        "implementation": platform.python_implementation(),
        "compiler": platform.python_compiler(),
        "environment": environment,
    }
