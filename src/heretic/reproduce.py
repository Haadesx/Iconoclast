# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import platform
import random
from dataclasses import asdict
from enum import IntEnum
from typing import Any, cast

import questionary
import torch
from questionary import Choice, Style
from rich.table import Table

from iconoclast.heretic_reproduce import collect_reproducibles as _collect_reproducibles
from iconoclast.heretic_reproduce import (
    load_reproduction_information as _load_reproduction_information,
)

from .config import Settings
from .system import (
    get_accelerator_info_dict,
    get_cpu_info_dict,
    get_heretic_version_info,
    get_requirements_dict,
)
from .utils import ask_if_unset, print

__all__ = [
    "MismatchSeverity",
    "check_environment",
    "collect_reproducibles",
    "format_version_information",
    "get_package_mismatch_severity",
    "load_reproduction_information",
]


def collect_reproducibles(path: str) -> None:
    print(
        f"Collecting [bold]reproduce.json[/] files from Hugging Face and storing them in [bold]{path}[/]..."
    )
    result = _collect_reproducibles(path)
    print()
    print(f"Found: [bold]{result.found}[/] files")
    print(f"Downloaded: [bold]{result.downloaded}[/] files")
    print(f"Already stored: [bold]{result.already_stored}[/] files")


def load_reproduction_information(path: str) -> dict[str, Any]:
    return _load_reproduction_information(path)


class MismatchSeverity(IntEnum):
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4

    def __rich__(self) -> str:
        match self:
            case MismatchSeverity.LOW:
                return "[green]low[/]"
            case MismatchSeverity.MEDIUM:
                return "[yellow]medium[/]"
            case MismatchSeverity.HIGH:
                return "[red]high[/]"
            case MismatchSeverity.CRITICAL:
                return "[bold red]critical[/]"
            case _:
                raise ValueError(f"unknown MismatchSeverity value: {self}")


def get_package_mismatch_severity(package_name: str) -> MismatchSeverity:
    if package_name in [
        "heretic-llm",
    ]:
        return MismatchSeverity.CRITICAL
    elif package_name in [
        "torch",
        "transformers",
    ]:
        return MismatchSeverity.HIGH
    elif package_name in [
        "accelerate",
        "bitsandbytes",
        "kernels",
        "optuna",
        "peft",
        "tokenizers",
        "triton",
    ]:
        return MismatchSeverity.MEDIUM
    else:
        return MismatchSeverity.LOW


def format_version_information(version_information: dict[str, Any]) -> str:
    version = version_information["version"]
    metadata = version_information["metadata"]

    if "type" in metadata:
        match metadata["type"]:
            case "pypi":
                return version
            case "git":
                return f"{version}-git+{metadata['url']}@{metadata['commit_hash']}"
            case "local":
                # Append a random number to ensure that two local installations
                # are always considered to be different versions.
                return f"{version}-local-{random.randint(2**16, 2**17)}"
            case _:
                raise ValueError(
                    f"unknown metadata.type value in version information: {metadata['type']}"
                )
    else:
        return f"{version}-unknown-{random.randint(2**16, 2**17)}"


def check_environment(
    settings: Settings,
    reproduction_information: dict[str, Any],
) -> bool | None:
    mismatch_severity: MismatchSeverity | None = None

    system_mismatches = []
    package_mismatches = []

    def verify(
        mismatch_list: list[tuple[str, Any, Any, MismatchSeverity]],
        name: str,
        this: Any,
        original: Any,
        severity: MismatchSeverity,
    ):
        nonlocal mismatch_severity
        if this != original:
            mismatch_list.append((name, this, original, severity))
            if mismatch_severity is None:
                mismatch_severity = severity
            else:
                mismatch_severity = max(severity, mismatch_severity)

    if "system" in reproduction_information:
        system = reproduction_information["system"]

        verify(
            system_mismatches,
            "Python version",
            platform.python_version(),
            system["python"]["version"],
            MismatchSeverity.LOW,
        )

        verify(
            system_mismatches,
            "Operating system",
            platform.platform(),
            system["os"]["platform"],
            MismatchSeverity.LOW,
        )

        verify(
            system_mismatches,
            "CPU",
            get_cpu_info_dict()["brand"],
            system["cpu"]["brand"],
            MismatchSeverity.LOW,
        )

        accelerators = get_accelerator_info_dict()

        verify(
            system_mismatches,
            "Accelerator type",
            accelerators["type"],
            system["accelerators"]["type"],
            MismatchSeverity.HIGH,
        )

        if (
            accelerators["type"]
            and accelerators["type"] == system["accelerators"]["type"]
        ):
            verify(
                system_mismatches,
                accelerators["api_name"],
                accelerators["api_version"],
                system["accelerators"]["api_version"],
                MismatchSeverity.MEDIUM,
            )
            verify(
                system_mismatches,
                "Driver version",
                accelerators["driver_version"],
                system["accelerators"]["driver_version"],
                MismatchSeverity.MEDIUM,
            )
            verify(
                system_mismatches,
                "Devices",
                "\n".join([device["name"] for device in accelerators["devices"]]),
                "\n".join(
                    [device["name"] for device in system["accelerators"]["devices"]]
                ),
                MismatchSeverity.MEDIUM,
            )

    else:
        print(
            "[yellow]The provided JSON file does not contain system information. "
            "Some system parameters can affect reproducibility, but due to the lack of system information, "
            "Heretic is unable to verify that those parameters match the original environment. "
            "Reproduction may or may not produce a byte-for-byte identical model.[/]"
        )

    requirements = get_requirements_dict()
    requirements["heretic-llm"] = format_version_information(
        asdict(get_heretic_version_info())
    )
    requirements["torch"] = torch.__version__

    original_requirements = dict(reproduction_information["environment"]["requirements"])
    original_requirements["heretic-llm"] = format_version_information(
        reproduction_information["environment"]["heretic"]
    )
    original_requirements["torch"] = reproduction_information["environment"][
        "pytorch_version"
    ]

    package_names = sorted(requirements.keys() | original_requirements.keys())

    for package_name in package_names:
        verify(
            package_mismatches,
            package_name,
            requirements.get(package_name),
            original_requirements.get(package_name),
            get_package_mismatch_severity(package_name),
        )

    if system_mismatches or package_mismatches:
        print()
        print(
            "[yellow]Your local environment doesn't perfectly match the environment "
            "used to produce the original model. The following components differ:[/]"
        )

    if system_mismatches:
        table = Table()
        table.add_column("Component")
        table.add_column("This system", overflow="fold")
        table.add_column("Original system", overflow="fold")
        table.add_column("Severity", width=8)

        for component, this, original, severity in system_mismatches:
            table.add_row(f"[bold]{component}[/]", this, original, severity)

        print()
        print("[bold]System Mismatches[/]")
        print(table)

    if package_mismatches:
        table = Table()
        table.add_column("Package")
        table.add_column("This system", overflow="fold")
        table.add_column("Original system", overflow="fold")
        table.add_column("Severity", width=8)

        for package, this, original, severity in package_mismatches:
            table.add_row(f"[bold]{package}[/]", this, original, severity)

        print()
        print("[bold]Package Mismatches[/]")
        print(table)

    if system_mismatches or package_mismatches:
        print()
        print(
            f"There is a {cast(MismatchSeverity, mismatch_severity).__rich__()} chance "
            "that reproduction won't produce a byte-for-byte identical model. "
            "However, the resulting model will very likely still behave similarly "
            "to the original model."
        )

        if settings.ignore_mismatches is None:
            print()

        return ask_if_unset(
            settings.ignore_mismatches,
            questionary.select(
                "How would you like to proceed?",
                choices=[
                    Choice(
                        title="Attempt to reproduce the model anyway",
                        value=True,
                    ),
                    Choice(
                        title="Exit program",
                        value=False,
                    ),
                ],
                style=Style([("highlighted", "reverse")]),
            ),
        )
    else:
        # There are no mismatches at all, so there is nothing to confirm.
        return True
