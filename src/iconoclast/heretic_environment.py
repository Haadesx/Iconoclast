# SPDX-License-Identifier: AGPL-3.0-or-later

import platform
import subprocess
from collections.abc import Mapping
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def _section(document, name):
    section = document.get(name) if document else None
    return section if isinstance(section, Mapping) else {}


def _cpu_brand():
    if platform.system() == "Linux":
        try:
            with Path("/proc/cpuinfo").open(encoding="utf-8") as info:
                for line in info:
                    label, _, value = line.partition(":")
                    if label.strip() == "model name":
                        return value.strip()
        except OSError:
            pass
    return platform.processor() or None


def _nvidia_driver():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, check=True, timeout=3,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return next(iter(result.stdout.splitlines()), None)


def _accelerator():
    import torch

    if torch.cuda.is_available():
        hip = getattr(torch.version, "hip", None)
        return {
            "type": "ROCm" if hip else "CUDA",
            "api_name": "HIP Version" if hip else "CUDA Version",
            "api_version": hip or torch.version.cuda,
            "driver_version": None if hip else _nvidia_driver(),
            "devices": [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())],
        }
    for kind in ("xpu", "mlu", "sdaa", "musa", "npu"):
        backend = getattr(torch, kind, None)
        if backend is not None and backend.is_available():
            names = getattr(backend, "get_device_name", None)
            return {
                "type": kind.upper(),
                "devices": [names(index) for index in range(backend.device_count())] if names else [],
            }
    if torch.backends.mps.is_available():
        return {"type": "MPS", "devices": ["Apple Metal"]}
    return {"type": None}


def replay_environment_differences(environment, system) -> list[str]:
    differences = []

    def compare(label, expected, actual):
        if expected != actual:
            differences.append(f"{label} (recorded {expected!s}, current {actual!s})")

    if system:
        for section, field, name, actual in (
            ("python", "version", "Python", platform.python_version()),
            ("os", "platform", "Operating system", platform.platform()),
            ("cpu", "brand", "CPU", _cpu_brand()),
        ):
            expected = _section(system, section).get(field)
            if expected is not None and actual is not None:
                compare(name, expected, actual)
        recorded = _section(system, "accelerators")
        if "type" in recorded:
            actual = _accelerator()
            compare("Accelerator", recorded["type"], actual["type"])
            if recorded["type"] and recorded["type"] == actual["type"]:
                for field in ("api_name", "api_version", "driver_version"):
                    if recorded.get(field) is not None and actual.get(field) is not None:
                        compare(field.replace("_", " ").capitalize(), recorded[field], actual[field])
                devices = recorded.get("devices")
                if isinstance(devices, list):
                    names = [device.get("name") for device in devices if isinstance(device, Mapping)]
                    compare("Devices", names, actual["devices"])

    packages = dict(_section(environment, "requirements"))
    if environment and "pytorch_version" in environment:
        packages["torch"] = environment["pytorch_version"]
    heretic = _section(environment, "heretic")
    if "version" in heretic:
        packages["heretic-llm"] = heretic["version"]
    for package, expected in sorted(packages.items()):
        if not isinstance(expected, str):
            continue
        if package == "heretic-llm":
            actual = "2.1.0"
        elif package == "torch":
            import torch

            actual = str(torch.__version__)
        else:
            try:
                actual = version(package)
            except PackageNotFoundError:
                actual = "unavailable"
        compare(package, expected, actual)
    return differences
