#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Verify package inventories and license metadata using only the standard library."""

import argparse
import hashlib
import tarfile
import zipfile
from email import policy
from email.parser import BytesParser
from pathlib import Path, PurePosixPath


ROOT = Path(__file__).resolve().parents[1]
LICENSE_FILES = ("LICENSE", "NOTICE.md")
SOURCE_FILES = (
    "__init__.py",
    "analyzer.py",
    "ara.py",
    "cli.py",
    "config.py",
    "direction.py",
    "evaluator.py",
    "heretic_actions.py",
    "heretic_cli.py",
    "heretic_config.py",
    "heretic_environment.py",
    "heretic_evaluate.py",
    "heretic_interactive.py",
    "heretic_local_plugins.py",
    "heretic_reproduce.py",
    "heretic_study.py",
    "heretic_upload.py",
    "main.py",
    "model.py",
    "modifiers.py",
    "replay.py",
    "scorers.py",
    "utils.py",
)
SDIST_ROOT_FILES = (*LICENSE_FILES, "README.md", "pyproject.toml")
WHEEL_METADATA_FILES = ("METADATA", "RECORD", "WHEEL", "entry_points.txt")
HERETIC_SOURCE_FILES = (
    "__init__.py",
    "_system_compat.py",
    "config.py",
    "evaluator.py",
    "main.py",
    "model.py",
    "modifier.py",
    "plugin.py",
    "progress.py",
    "reproduce.py",
    "scorer.py",
    "system.py",
    "utils.py",
    "modifiers/__init__.py",
    "modifiers/abliteration.py",
    "modifiers/ara.py",
    "scorers/__init__.py",
    "scorers/benchmark_score.py",
    "scorers/bert_classifier.py",
    "scorers/keyword_rate.py",
    "scorers/kl_divergence.py",
    "scorers/response_length.py",
)
PACKAGE_FILES = (
    *(f"iconoclast/{name}" for name in SOURCE_FILES),
    *(f"heretic/{name}" for name in HERETIC_SOURCE_FILES),
)


def unique(items, label):
    found = list(items)
    if len(found) != 1:
        raise ValueError(f"Expected exactly one {label}, got {len(found)}")
    return found[0]


def check_bytes(actual, source, member):
    expected = source.read_bytes()
    if actual != expected or (not expected and source.name != "__init__.py"):
        raise ValueError(f"{member} is empty or does not match {source.name}")


def check_metadata(data, member):
    metadata = BytesParser(policy=policy.default).parsebytes(data)
    if (
        metadata.get("License-Expression") != "AGPL-3.0-or-later"
        or sorted(metadata.get_all("License-File", [])) != sorted(LICENSE_FILES)
        or metadata.get("Name") != "iconoclast-llm"
    ):
        raise ValueError(f"{member} is missing or has unexpected package/license metadata")


def check_inventory(files, directories, expected, label):
    allowed_directories = {
        parent.as_posix()
        for name in expected
        for parent in PurePosixPath(name).parents
        if parent != PurePosixPath(".")
    }
    file_names = set(files)
    directory_names = set(directories)
    missing = expected - file_names
    unexpected = (file_names - expected) | (directory_names - allowed_directories)
    duplicates = len(files) != len(file_names) or len(directories) != len(directory_names)
    if missing or unexpected or duplicates:
        raise ValueError(
            f"Unexpected {label} inventory: "
            f"missing={sorted(missing)}, extra={sorted(unexpected)}, duplicates={duplicates}"
        )


def check_sdist(path):
    with tarfile.open(path, "r:gz") as archive:
        members = archive.getmembers()
        info = unique(
            (member for member in members
             if len(PurePosixPath(member.name).parts) == 2
             and PurePosixPath(member.name).name == "PKG-INFO"),
            "root-level sdist PKG-INFO",
        )
        root = str(PurePosixPath(info.name).parent)
        source = [f"src/{name}" for name in PACKAGE_FILES]
        check_inventory(
            [member.name for member in members if not member.isdir()],
            [member.name for member in members if member.isdir()],
            {f"{root}/{name}" for name in ("PKG-INFO", *SDIST_ROOT_FILES, *source)},
            "sdist",
        )

        def read(relative):
            name = f"{root}/{relative}"
            member = archive.getmember(name)
            if not member.isfile():
                raise ValueError(f"{name} must be a regular file")
            with archive.extractfile(member) as stream:
                return stream.read()

        check_metadata(read("PKG-INFO"), info.name)
        for name in (*SDIST_ROOT_FILES, *source):
            check_bytes(read(name), ROOT / name, name)


def check_wheel(path):
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        files = [member.filename for member in members if not member.is_dir()]
        info = unique(
            (name for name in files
             if len(PurePosixPath(name).parts) == 2
             and PurePosixPath(name).parent.name.endswith(".dist-info")
             and PurePosixPath(name).name == "METADATA"),
            "wheel dist-info METADATA",
        )
        dist_info = PurePosixPath(info).parent
        source = PACKAGE_FILES
        check_inventory(
            files,
            [member.filename.removesuffix("/") for member in members if member.is_dir()],
            set(source)
            | {str(dist_info / name) for name in WHEEL_METADATA_FILES}
            | {str(dist_info / "licenses" / name) for name in LICENSE_FILES},
            "wheel",
        )
        check_metadata(archive.read(info), info)
        for name in LICENSE_FILES:
            member = str(dist_info / "licenses" / name)
            check_bytes(archive.read(member), ROOT / name, member)
        for member in source:
            check_bytes(archive.read(member), ROOT / "src" / member, member)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dist", type=Path, help="Directory holding one wheel and one sdist")
    args = parser.parse_args()
    try:
        for extension, verify in (("*.tar.gz", check_sdist), ("*.whl", check_wheel)):
            path = unique(args.dist.glob(extension), extension)
            verify(path)
            print(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}")
    except (KeyError, OSError, ValueError, tarfile.TarError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"Distribution check failed: {exc}\n")


if __name__ == "__main__":
    main()
