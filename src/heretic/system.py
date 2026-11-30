# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
#
# Stock-compatible `heretic.system` bridge. The helpers live in
# `._system_compat` so the stock contract modules keep their upstream imports
# without depending on `py-cpuinfo` or a `heretic-llm` distribution.

"""System helpers used by the stock Heretic 2.1 built-in plugins."""

from ._system_compat import (
    empty_cache,
    get_accelerator_info_dict,
    get_cpu_info_dict,
    get_heretic_version_info,
    get_python_env_info_dict,
    get_requirements_dict,
    is_xpu_available,
)

__all__ = [
    "empty_cache",
    "get_accelerator_info_dict",
    "get_cpu_info_dict",
    "get_heretic_version_info",
    "get_python_env_info_dict",
    "get_requirements_dict",
    "is_xpu_available",
]
