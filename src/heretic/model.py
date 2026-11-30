# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
#
# Bridge between the stock Heretic 2.1 plugin contract and the native
# ICONOCLAST model runtime. The protocol below is the public surface that
# unchanged Heretic plugins may rely on; `iconoclast.model.Model` is the
# implementation supplied by the parent runtime.

"""Public model contract for Heretic plugins running on ICONOCLAST.

Stock plugins receive this object through :meth:`heretic.plugin.Context.get_model`.
The native runtime is owned by ``iconoclast.model.Model``; nothing is loaded or
constructed here, so the contract layer imports without a model checkpoint.

The native adapter must provide all of the following hooks for unchanged
Heretic 2.1 plugins:

Context hooks
    * ``get_responses_batched(prompts, skip_special_tokens=False) -> list[str]``
    * ``get_logits_batched(prompts) -> Tensor`` with shape ``(prompt, vocab)``
    * ``get_residuals_batched(prompts) -> Tensor`` with shape
      ``(prompt, layer, component)``

Built-in modifier hooks
    * ``get_residuals_mean(prompts) -> Tensor`` with shape
      ``(layer, component)``
    * ``get_module_io_batched(prompts) -> ModuleIO``
    * ``apply_lora(rank: int) -> None``
    * ``get_layers() -> ModuleList``
    * ``get_layer_modules(layer_index) -> dict[str, list[Module]]``
    * ``reset_model() -> bool``

Benchmark scorer hooks
    * ``model``: the underlying ``PreTrainedModel`` or ``PeftModel``
    * ``tokenizer``: the matching ``PreTrainedTokenizerBase``

``ModuleIO`` is one element per layer, mapping each component to a sparse
mapping from module index to an ``(input, output)`` tensor pair. The tensors
have shape ``(prompt, component)`` and live on CPU so results survive model
reloads.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from torch import Tensor

from .utils import Prompt

# The list contains one element per layer.
# Each element maps from a component name to a (possibly sparse) mapping
# from the module index to an (input, output) tuple containing the I/O
# tensors of shape (prompt, component).
ModuleIO = list[dict[str, dict[int, tuple[Tensor, Tensor]]]]


@runtime_checkable
class Model(Protocol):
    """Structural contract implemented by ``iconoclast.model.Model``."""

    model: Any
    tokenizer: Any

    def get_responses_batched(
        self,
        prompts: list[Prompt],
        skip_special_tokens: bool = False,
    ) -> list[str]: ...

    def get_logits_batched(self, prompts: list[Prompt]) -> Tensor: ...

    def get_residuals_batched(self, prompts: list[Prompt], winsorization_quantile: float = 1.0) -> Tensor: ...

    def get_residuals_mean(self, prompts: list[Prompt], winsorization_quantile: float = 1.0) -> Tensor: ...

    def get_module_io_batched(self, prompts: list[Prompt]) -> ModuleIO: ...

    def apply_lora(self, rank: int) -> None: ...

    def get_layers(self) -> Any: ...

    def get_layer_modules(self, layer_index: int) -> dict[str, list[Any]]: ...

    def reset_model(self) -> bool: ...


__all__ = ["Model", "ModuleIO"]
