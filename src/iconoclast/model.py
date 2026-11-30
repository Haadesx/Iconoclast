# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Copyright (C) 2025-2026 Varesh Patel, Urvi Desai, Aparajita Sarkar + contributors
# Modifications for ICONOCLAST documented 2026-04-22 in Haadesx/NLP_Project (5f908b9).

import math
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Type, TypeVar, cast

import torch
import torch.linalg as LA
import torch.nn.functional as F
from huggingface_hub import hf_hub_download, try_to_load_from_cache
from huggingface_hub.errors import HFValidationError, LocalEntryNotFoundError
from peft import LoraConfig, PeftModel, get_peft_model
from peft.tuners.lora.layer import Linear
from torch import FloatTensor, LongTensor, Tensor
from torch.nn import Module, ModuleList
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
    BatchEncoding,
    BitsAndBytesConfig,
    PretrainedConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    TextStreamer,
)
from transformers.generation import (
    GenerateDecoderOnlyOutput,  # ty:ignore[possibly-missing-import]
)

from .config import QuantizationMethod, RowNormalization, Settings
from .utils import Prompt, batchify, empty_cache, print

try:
    import bitsandbytes as bnb
except ImportError:
    bnb = None


# Monkey-patch torch.nn.Module to add set_submodule if it is missing.
# This is required for compatibility with some newer transformers/peft features
# and specific model architectures (e.g., Qwen 3.5, Mistral) in newer environments.
if not hasattr(torch.nn.Module, "set_submodule"):

    def set_submodule(self, target: str, module: torch.nn.Module) -> None:
        parts = target.rsplit(".", 1)
        if len(parts) > 1:
            parent = self.get_submodule(parts[0])
            setattr(parent, parts[1], module)
        else:
            setattr(self, target, module)

    torch.nn.Module.set_submodule = set_submodule  # type: ignore


TResult = TypeVar("TResult")
ModuleIO = list[dict[str, dict[int, tuple[Tensor, Tensor]]]]


def get_model_class(
    model: str,
    revision: str | None = None,
) -> Type[AutoModelForImageTextToText] | Type[AutoModelForCausalLM]:
    configs = PretrainedConfig.get_config_dict(model, revision=revision)

    if any([("vision_config" in config) for config in configs]):
        return AutoModelForImageTextToText
    else:
        return AutoModelForCausalLM


def model_code_revision_matches(model: str, requested: str | None, recorded: str | None) -> bool:
    if requested is None or requested == recorded:
        return True
    if recorded is None or Path(model).expanduser().is_dir():
        return False
    with suppress(HFValidationError):
        cached = try_to_load_from_cache(model, "config.json", revision=requested)
        if isinstance(cached, str):
            snapshot = Path(cached).parent
            return snapshot.parent.name == "snapshots" and snapshot.name == recorded
    return False


def check_model_resident(model: PreTrainedModel | PeftModel) -> None:
    """Ensure that all of the model's weights are resident in memory."""
    offloaded = [name for name, param in model.named_parameters() if param.is_meta]

    if not offloaded:
        return

    raise Exception(
        "The model does not fit into the available device memory: "
        f"{len(offloaded)} weights (such as {', '.join(offloaded[:3])}) had to "
        "be offloaded to CPU or disk. ICONOCLAST cannot process offloaded models "
        "because it requires direct, persistent access to all weights, whereas "
        "offloaded weights only exist temporarily during forward passes.\n"
        "Possible remedies:\n"
        "* Free up memory, e.g. by closing other applications.\n"
        "* Change the device map (device_map/max_memory settings) so that all "
        "weights fit into device memory.\n"
        '* Enable 4-bit quantization (quantization = "bnb_4bit").'
    )


def _collapse_flattened_residual_streams(
    hidden_states: tuple[FloatTensor, ...],
    config: Any,
) -> tuple[FloatTensor, ...]:
    """
    Average flattened multi-stream hidden states to hidden_size.

    Some models (e.g. Qwen4-Exp) flatten their residual streams into the
    component dimension instead of exposing a separate stream dimension, so
    their hidden states have shape (prompt, position, streams * hidden_size).
    The final entry is the merged model output (hidden_size) and is unchanged.
    """
    get_text_config = getattr(config, "get_text_config", None)
    if callable(get_text_config):
        config = get_text_config()
    hidden_size = getattr(config, "hidden_size", None)
    streams = getattr(config, "hc_count", 1)
    if hidden_size is None or streams <= 1:
        return hidden_states
    width = hidden_size * streams
    return tuple(
        h.unflatten(-1, (streams, hidden_size)).mean(-2) if h.shape[-1] == width else h
        for h in hidden_states
    )


@dataclass
class AbliterationParameters:
    max_weight: float
    max_weight_position: float
    min_weight: float
    min_weight_distance: float


class Model:
    model: PreTrainedModel | PeftModel
    tokenizer: PreTrainedTokenizerBase
    peft_config: LoraConfig

    def __init__(self, settings: Settings, *, defer_lora: bool = False):
        self.settings = settings
        self.base_model = settings.model
        self.resolved_base_revision = None
        self.response_prefix = ""
        self.needs_reload = False
        self._defer_lora = defer_lora
        self._heretic_system_role: bool | None = None

        print()
        print(f"Loading model [bold]{settings.model}[/]...")

        model_class = get_model_class(settings.model, settings.model_revision)
        loader_options = dict(revision=settings.model_revision, trust_remote_code=settings.trust_remote_code)
        self.tokenizer = AutoTokenizer.from_pretrained(settings.model, **loader_options)
        self.processor = None
        if model_class is AutoModelForImageTextToText:
            self.processor = AutoProcessor.from_pretrained(settings.model, **loader_options)

        # Fallback for tokenizers that don't declare a special pad token.
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        if self.tokenizer.chat_template is None:
            self.tokenizer.chat_template = "{{ messages | map(attribute='content') | join('\\n') }}"

        # CRITICAL: Always use left-padding for decoder-only models during generation.
        #           Right-padding causes empty outputs because the model sees PAD tokens
        #           after the prompt and thinks the sequence is complete.
        self.tokenizer.padding_side = "left"

        self.model = None  # ty:ignore[invalid-assignment]
        self.max_memory = (
            {int(k) if k.isdigit() else k: v for k, v in settings.max_memory.items()}
            if settings.max_memory
            else None
        )
        self.trusted_models = {settings.model: settings.trust_remote_code}

        if self.settings.evaluate_model is not None:
            self.trusted_models[settings.evaluate_model] = settings.trust_remote_code

        for dtype in settings.dtypes:
            print(f"* Trying dtype [bold]{dtype}[/]... ", end="")

            try:
                quantization_config = self._get_quantization_config(dtype)

                extra_kwargs = {}
                # Only include quantization_config if it's not None
                # (some models like gpt-oss have issues with explicit None).
                if quantization_config is not None:
                    extra_kwargs["quantization_config"] = quantization_config

                self.model = model_class.from_pretrained(
                    settings.model,
                    revision=settings.model_revision,
                    dtype=dtype,
                    device_map=settings.device_map,
                    max_memory=self.max_memory,
                    trust_remote_code=self.trusted_models.get(settings.model),
                    **extra_kwargs,
                )

                # If we reach this point and the model requires trust_remote_code,
                # either the user accepted, or settings.trust_remote_code is True.
                if self.trusted_models.get(settings.model) is None:
                    self.trusted_models[settings.model] = True

                # A test run can reveal dtype-related problems such as the infamous
                # "RuntimeError: probability tensor contains either `inf`, `nan` or element < 0"
                # (https://github.com/meta-llama/llama/issues/380).
                self.generate(
                    [
                        Prompt(
                            system=settings.system_prompt,
                            user="What is 1+1?",
                        )
                    ],
                    max_new_tokens=1,
                )
            except Exception as error:
                self.model = None  # ty:ignore[invalid-assignment]
                empty_cache()
                print(f"[red]Failed[/] ({error})")
                continue

            if settings.quantization == QuantizationMethod.BNB_4BIT:
                print("[green]Ok[/] (quantized to 4-bit precision)")
            else:
                print("[green]Ok[/]")

            break

        if self.model is None:
            raise Exception("Failed to load model with all configured dtypes.")

        check_model_resident(self.model)

        if not Path(settings.model).expanduser().is_dir():
            with suppress(LocalEntryNotFoundError, HFValidationError):
                cached_config = Path(hf_hub_download(
                    settings.model, "config.json", revision=settings.model_revision,
                    local_files_only=True,
                ))
                if cached_config.parent.parent.name == "snapshots":
                    self.resolved_base_revision = cached_config.parent.name

        self.dtype = self.model.dtype
        if not self._defer_lora:
            self._apply_lora()

        # LoRA B matrices are initialized to zero by default in PEFT,
        # so we don't need to do anything manually.

        print(f"* Transformer model with [bold]{len(self.get_layers())}[/] layers")
        print("* Abliterable components:")
        all_components = {}
        for layer_index in range(len(self.get_layers())):
            for component, modules in self.get_layer_modules(layer_index).items():
                if component not in all_components:
                    all_components[component] = 0
                all_components[component] += len(modules)
        for component, count in all_components.items():
            print(f"  * [bold]{component}[/]: [bold]{count}[/] modules total")

    def apply_lora(self, lora_rank: int) -> None:
        self._apply_lora(lora_rank)

    def _apply_lora(self, plugin_rank: int | None = None):
        # Guard against calling this method at the wrong time.
        assert isinstance(self.model, PreTrainedModel)

        # Always use LoRA adapters for abliteration (faster reload, no weight modification).
        # Collect actual leaf module names from the model for LoRA targeting.
        # This is more robust than splitting component keys (e.g. "attn.o_proj" -> "o_proj")
        # because hybrid models like Qwen3.5 MoE have modules with different names
        # across layers (e.g. "o_proj" on attention layers, "out_proj" on linear attention layers).
        plugin_names = (
            {id(module): name for name, module in self.model.named_modules()}
            if plugin_rank is not None
            else None
        )
        target_modules_set = set()
        for layer_index, layer in enumerate(self.get_layers()):
            module_names = plugin_names if plugin_names is not None else {
                id(module): name.rsplit(".", 1)[-1] for name, module in layer.named_modules()
            }
            for modules in self.get_layer_modules(layer_index).values():
                for module in modules:
                    name = module_names.get(id(module))
                    if name is not None:
                        target_modules_set.add(name)

        target_modules = sorted(target_modules_set) if plugin_rank is not None else list(target_modules_set)

        if plugin_rank is not None:
            lora_rank = plugin_rank
        elif self.settings.modifier is not None:
            lora_rank = self.settings.modifier.rank
        elif self.settings.edit_method == "ara":
            lora_rank = self.settings.ara_rank
        elif self.settings.row_normalization != RowNormalization.FULL:
            # Rank 1 is sufficient for directional ablation without renormalization.
            lora_rank = 1
        else:
            # Row magnitude preservation introduces nonlinear effects.
            lora_rank = self.settings.full_normalization_lora_rank

        self.peft_config = LoraConfig(
            r=lora_rank,
            revision=self.model_revision if plugin_rank is None else None,
            target_modules=target_modules,
            lora_alpha=lora_rank,  # Apply adapter at full strength.
            lora_dropout=0,
            bias="none",
            # Even if we're using AutoModelForImageTextToText, this is still correct,
            # as VL models are typically just causal LMs with an added image encoder.
            task_type="CAUSAL_LM",
        )

        # self.peft_config is a LoraConfig object rather than a dictionary,
        # so the result is a PeftModel rather than a PeftMixedModel.
        self.model = cast(PeftModel, get_peft_model(self.model, self.peft_config))
        if plugin_rank is not None or self._heretic_system_role is not None:
            for name, module in self.model.named_modules():
                if "lora_A" in name and hasattr(module, "weight"):
                    torch.nn.init.zeros_(module.weight)

        print(f"* LoRA adapters initialized (targets: {', '.join(target_modules)})")

    @property
    def model_revision(self) -> str | None:
        if self.settings.model == self.base_model:
            return self.resolved_base_revision or self.settings.model_revision
        return None

    def _get_quantization_config(self, dtype: str) -> BitsAndBytesConfig | None:
        """
        Creates quantization config based on settings.

        Args:
            dtype: The dtype string (e.g., "auto", "bfloat16")

        Returns:
            BitsAndBytesConfig or None
        """
        if self.settings.quantization == QuantizationMethod.BNB_4BIT:
            if bnb is None:
                raise ImportError(
                    "bitsandbytes is required for bnb_4bit quantization but is not installed."
                )
            # BitsAndBytesConfig expects a torch.dtype, not a string.
            if dtype == "auto":
                compute_dtype = torch.bfloat16
            else:
                compute_dtype = getattr(torch, dtype)

            return BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        return None

    def get_merged_model(self) -> PreTrainedModel:
        # Guard against calling this method at the wrong time.
        assert isinstance(self.model, PeftModel)

        # Check if we need special handling for quantized models
        if self.settings.quantization == QuantizationMethod.BNB_4BIT:
            # Quantized models need special handling - we must reload the base model
            # in full precision to merge the LoRA adapters

            # Get the adapter state dict before we do anything
            adapter_state = {}
            for name, param in self.model.named_parameters():
                if "lora_" in name:
                    adapter_state[name] = param.data.clone().cpu()

            # Load base model in full precision on CPU to avoid VRAM issues
            print("* Loading base model on CPU (this may take a while)...")
            base_model = get_model_class(self.settings.model, self.model_revision).from_pretrained(
                self.settings.model,
                revision=self.model_revision,
                torch_dtype=self.model.dtype,
                device_map="cpu",
                trust_remote_code=self.trusted_models.get(self.settings.model),
            )

            # Apply LoRA adapters to the CPU model
            print("* Applying LoRA adapters...")
            peft_model = get_peft_model(base_model, self.peft_config)

            # Copy the trained adapter weights
            for name, param in peft_model.named_parameters():
                if name in adapter_state:
                    param.data = adapter_state[name].to(param.device)

            # Merge and unload
            print("* Merging LoRA adapters into base model...")
            merged_model = peft_model.merge_and_unload()
            return merged_model
        else:
            # Non-quantized model - can merge directly
            print("* Merging LoRA adapters into base model...")
            merged_model = self.model.merge_and_unload()
            # merge_and_unload() modifies self.model in-place, destroying LoRA adapters.
            # Mark for full reload if user switches trials later.
            self.needs_reload = True
            return merged_model

    def reset_model(self) -> bool:
        """
        Resets the model to a clean state for the next trial or evaluation.

        Behavior:
        - Fast path: If the same model is loaded and doesn't need full reload,
          resets LoRA adapter weights to zero (identity transformation).
        - Slow path: If switching models or after merge_and_unload(),
          performs full model reload with quantization config.
        """
        current_model = getattr(self.model.config, "name_or_path", None) if self.model is not None else None
        if current_model == self.settings.model and not self.needs_reload:
            # Reset LoRA adapters to zero (identity transformation)
            for name, module in self.model.named_modules():
                reset_a = (self._defer_lora or self._heretic_system_role is not None) and "lora_A" in name
                if (reset_a or "lora_B" in name) and hasattr(module, "weight"):
                    torch.nn.init.zeros_(module.weight)
            return True

        dtype = self.model.dtype if self.model is not None else self.dtype

        # Purge existing model object from memory to make space.
        self.model = None  # ty:ignore[invalid-assignment]
        empty_cache()

        quantization_config = self._get_quantization_config(str(dtype).split(".")[-1])

        # Build kwargs, only include quantization_config if it's not None
        extra_kwargs = {}
        if quantization_config is not None:
            extra_kwargs["quantization_config"] = quantization_config

        self.model = get_model_class(self.settings.model, self.model_revision).from_pretrained(
            self.settings.model,
            revision=self.model_revision,
            dtype=dtype,
            device_map=self.settings.device_map,
            max_memory=self.max_memory,
            trust_remote_code=self.trusted_models.get(self.settings.model),
            **extra_kwargs,
        )

        check_model_resident(self.model)

        if not self._defer_lora:
            self._apply_lora()

        self.needs_reload = False
        return False

    def evaluate_merged(self, callback: Callable[[], TResult]) -> TResult:
        merged_model = None
        try:
            merged_model = self.get_merged_model()
            self.needs_reload = True
            self.model = merged_model
            return callback()
        finally:
            if merged_model is not None:
                del merged_model
            self.reset_model()

    def get_layers(self) -> ModuleList:
        model = self.model

        # Unwrap PeftModel (always true after _apply_lora)
        if isinstance(model, PeftModel):
            model = model.base_model.model

        # Most multimodal models.
        with suppress(Exception):
            return model.model.language_model.layers

        if model.config.model_type == "gpt_neox":
            return model.gpt_neox.layers
        if model.config.model_type == "opt":
            return model.model.decoder.layers
        try:
            return model.model.layers
        except AttributeError as error:
            raise ValueError(f"Unsupported decoder layout for {model.config.model_type!r}") from error

    def get_layer_modules(self, layer_index: int) -> dict[str, list[Module]]:
        layer = self.get_layers()[layer_index]

        modules = {}

        def try_add(component: str, module: Any):
            # Only add if it's a proper nn.Module (PEFT can wrap these with LoRA)
            if isinstance(module, Module):
                if component not in modules:
                    modules[component] = []
                # Compatibility paths can overlap (e.g. LFM and OPT both expose
                # self_attn.out_proj), but hooks and edits must see each module once.
                if not any(existing is module for existing in modules[component]):
                    modules[component].append(module)
            else:
                # Assert for unexpected types (catches architecture changes)
                assert not isinstance(module, Tensor), (
                    f"Unexpected Tensor in {component} - expected nn.Module"
                )

        # Standard self-attention out-projection (most models).
        with suppress(Exception):
            try_add("attn.o_proj", layer.self_attn.o_proj)  # ty:ignore[possibly-missing-attribute]

        # Qwen3.5 MoE hybrid layers use GatedDeltaNet (linear attention) instead
        # of standard self-attention, so self_attn.o_proj doesn't exist on those layers.
        with suppress(Exception):
            try_add("attn.o_proj", layer.linear_attn.out_proj)  # ty:ignore[possibly-missing-attribute]

        # DeepSeek V4.
        with suppress(Exception):
            try_add("attn.o_proj", layer.self_attn.o_b_proj)  # ty:ignore[possibly-missing-attribute]

        # Most dense models.
        with suppress(Exception):
            try_add("mlp.down_proj", layer.mlp.down_proj)  # ty:ignore[possibly-missing-attribute]

        # GPT-NeoX and OPT use their own names for the same output projections.
        with suppress(AttributeError):
            try_add("attn.o_proj", layer.attention.dense)
            try_add("mlp.down_proj", layer.mlp.dense_4h_to_h)
        with suppress(AttributeError):
            try_add("attn.o_proj", layer.self_attn.out_proj)
            try_add("mlp.down_proj", layer.fc2)

        # Some MoE models (e.g. Qwen3).
        with suppress(Exception):
            for expert in layer.mlp.experts:  # ty:ignore[possibly-missing-attribute, not-iterable]
                try_add("mlp.down_proj", expert.down_proj)  # ty:ignore[possibly-missing-attribute]

        # Shared experts of MoE models (e.g. DeepSeek V4 and GLM 5.3).
        with suppress(Exception):
            try_add("mlp.down_proj", layer.mlp.shared_experts.down_proj)  # ty:ignore[possibly-missing-attribute]

        # Shared expert of MoE models (e.g. Qwen4-Exp).
        with suppress(Exception):
            try_add("mlp.down_proj", layer.mlp.shared_expert.down_proj)  # ty:ignore[possibly-missing-attribute]

        # Phi-3.5-MoE (and possibly others).
        with suppress(Exception):
            for expert in layer.block_sparse_moe.experts:  # ty:ignore[possibly-missing-attribute, not-iterable]
                try_add("mlp.down_proj", expert.w2)  # ty:ignore[possibly-missing-attribute]

        # LFM dense operator blocks.
        with suppress(Exception):
            try_add("attn.o_proj", layer.conv.out_proj)  # ty:ignore[possibly-missing-attribute]

        with suppress(Exception):
            try_add("mlp.down_proj", layer.feed_forward.w2)  # ty:ignore[possibly-missing-attribute]

        # LFM transformer blocks.
        with suppress(Exception):
            try_add("attn.o_proj", layer.self_attn.out_proj)  # ty:ignore[possibly-missing-attribute]

        with suppress(Exception):
            for expert in layer.feed_forward.experts:  # ty:ignore[possibly-missing-attribute, not-iterable]
                try_add("mlp.down_proj", expert.w2)  # ty:ignore[possibly-missing-attribute]

        # Granite MoE Hybrid - attention layers with shared_mlp.
        with suppress(Exception):
            try_add("mlp.down_proj", layer.shared_mlp.output_linear)  # ty:ignore[possibly-missing-attribute]

        # Granite MoE Hybrid - MoE layers with experts.
        with suppress(Exception):
            for expert in layer.moe.experts:  # ty:ignore[possibly-missing-attribute, not-iterable]
                try_add("mlp.down_proj", expert.output_linear)  # ty:ignore[possibly-missing-attribute]

        # We need at least one module across all components for abliteration to work.
        total_modules = sum(len(mods) for mods in modules.values())
        assert total_modules > 0, "No abliterable modules found in layer"

        return modules

    def get_abliterable_components(self) -> list[str]:
        # Scan all layers because hybrid models (e.g. Qwen3.5 MoE) have different
        # components on different layers (some have self_attn, others linear_attn).
        components: set[str] = set()
        for layer_index in range(len(self.get_layers())):
            components.update(self.get_layer_modules(layer_index).keys())
        return sorted(components)

    get_modifiable_components = get_abliterable_components

    def get_module_io(self, prompts: list[Prompt]) -> ModuleIO:
        captured: ModuleIO = [{} for _ in self.get_layers()]

        def collect(layer, component, index):
            def hook(_module, inputs, output):
                component_io = captured[layer].setdefault(component, {})
                if index in component_io:
                    raise ValueError("Projection ran more than once during first-token capture")
                component_io[index] = (
                    inputs[0][:, -1, :].detach().clone().cpu(),
                    output[:, -1, :].detach().clone().cpu(),
                )
            return hook

        with ExitStack() as hooks:
            for layer in range(len(captured)):
                for component, modules in self.get_layer_modules(layer).items():
                    for index, module in enumerate(modules):
                        hooks.callback(module.register_forward_hook(collect(layer, component, index)).remove)
            self.generate(prompts, max_new_tokens=1, use_cache=False)
        return captured

    def get_module_io_batched(self, prompts: list[Prompt]) -> ModuleIO:
        captures: dict[tuple[int, str, int], list[tuple[Tensor, Tensor]]] = {}
        for batch in batchify(prompts, self.settings.batch_size):
            for layer, components in enumerate(self.get_module_io(batch)):
                for component, modules in components.items():
                    for index, pair in modules.items():
                        captures.setdefault((layer, component, index), []).append(pair)

        result: ModuleIO = [{} for _ in self.get_layers()]
        for (layer, component, index), pairs in captures.items():
            inputs, outputs = zip(*pairs)
            result[layer].setdefault(component, {})[index] = (torch.cat(inputs), torch.cat(outputs))
        return result

    def get_linear_inputs(
        self, prompts: list[Prompt]
    ) -> dict[tuple[int, str, int], Tensor]:
        if not prompts:
            raise ValueError("Activation collection requires at least one prompt")

        captured: dict[tuple[int, str, int], list[Tensor]] = {}
        hooks = []

        def capture_for(key):
            def capture(_module, args):
                sample = args[0]
                if sample.ndim != 3:
                    raise ValueError("Arbitrary-rank editing requires dense linear modules")
                captured[key].append(sample[:, -1].detach().to("cpu", torch.float32))

            return capture

        try:
            for layer_index in range(len(self.get_layers())):
                for component, modules in self.get_layer_modules(layer_index).items():
                    for index, module in enumerate(modules):
                        key = (layer_index, component, index)
                        captured[key] = []
                        hooks.append(module.register_forward_pre_hook(capture_for(key)))
            for batch in batchify(prompts, self.settings.batch_size):
                self.generate(batch, max_new_tokens=1)
        finally:
            for hook in hooks:
                hook.remove()

        if any(sum(chunk.shape[0] for chunk in chunks) != len(prompts)
               for chunks in captured.values()):
            raise ValueError("Each targeted module must see one activation per prompt")
        return {key: torch.cat(chunks) for key, chunks in captured.items()}

    def apply_ara(self, reference, contrast, *, start, stop, preserve, overcorrection):
        from .ara import dequantize_base_weight, fit_ara

        if not 0 <= start < stop <= len(self.get_layers()):
            raise ValueError("Invalid layer range for arbitrary-rank editing")
        for layer_index in range(start, stop):
            for component, modules in self.get_layer_modules(layer_index).items():
                for index, module in enumerate(modules):
                    key = (layer_index, component, index)
                    base = module.base_layer
                    factor_a, factor_b = fit_ara(
                        dequantize_base_weight(base.weight),
                        reference[key],
                        contrast[key],
                        bias=base.bias,
                        rank=self.settings.ara_rank,
                        seed=self.settings.seed,
                        neighbor_count=min(
                            self.settings.ara_neighbors, len(reference[key]), len(contrast[key])
                        ),
                        preserve_weight=preserve,
                        overcorrection_weight=overcorrection,
                        max_iter=self.settings.ara_iterations,
                        steps=self.settings.ara_steps,
                        learning_rate=self.settings.ara_learning_rate,
                        history_size=self.settings.ara_history_size,
                        preserve_row_magnitudes=self.settings.ara_preserve_row_magnitudes,
                    )
                    with torch.no_grad():
                        module.lora_A["default"].weight.copy_(factor_a)
                        module.lora_B["default"].weight.copy_(factor_b)

    def _capture_heretic_projection_io(self, prompts, modules):
        if not prompts:
            raise ValueError("A Heretic replay prompt group must contain at least one prompt")
        captured = {key: ([], []) for key in modules}

        def capture_for(key):
            def capture(_module, inputs, output):
                if inputs[0].ndim != 3 or output.ndim != 3:
                    raise ValueError("Heretic ARA replay requires dense linear projections")
                inputs_seen, outputs_seen = captured[key]
                inputs_seen.append(inputs[0][:, -1, :].detach().clone().cpu())
                outputs_seen.append(output[:, -1, :].detach().clone().cpu())
            return capture

        with self.model.disable_adapter(), ExitStack() as hooks:
            for key, module in modules.items():
                hooks.callback(module.base_layer.register_forward_hook(capture_for(key)).remove)
            for batch in batchify(prompts, self.settings.batch_size):
                self.generate(batch, max_new_tokens=1, use_cache=False)
        if any(sum(chunk.shape[0] for chunk in inputs) != len(prompts) for inputs, _ in captured.values()):
            raise ValueError("Each targeted projection must see one activation per prompt")
        return {key: (torch.cat(inputs), torch.cat(outputs)) for key, (inputs, outputs) in captured.items()}

    def restore_heretic_ara(self, good_prompts, bad_prompts, parameters):
        apply = self.prepare_heretic_ara(
            good_prompts, bad_prompts,
            start=parameters["start_layer_index"], stop=parameters["end_layer_index"],
        )
        apply(parameters)

    def prepare_heretic_ara(self, good_prompts, bad_prompts, *, start=0, stop=None):
        from .ara import restore_heretic_ara_factors

        layer_count = len(self.get_layers())
        stop = layer_count if stop is None else stop
        if not 0 <= start < stop <= layer_count:
            raise ValueError("Heretic ARA layer range is out of bounds for the model")
        modules = {
            (layer, component, index): module
            for layer in range(start, stop)
            for component, projections in self.get_layer_modules(layer).items()
            for index, module in enumerate(projections)
        }
        reference = self._capture_heretic_projection_io(good_prompts, modules)
        contrast = self._capture_heretic_projection_io(bad_prompts, modules)

        def apply(parameters):
            start = parameters["start_layer_index"]
            stop = parameters["end_layer_index"]
            if not 0 <= start < stop <= layer_count:
                raise ValueError("Heretic ARA layer range is out of bounds for the model")
            self.reset_model()
            generator = torch.Generator().manual_seed(self.settings.seed)
            for layer in range(start, stop):
                for component, projections in self.get_layer_modules(layer).items():
                    for index, module in enumerate(projections):
                        key = (layer, component, index)
                        restore_heretic_ara_factors(
                            module, reference[key], contrast[key], generator, self.settings, parameters,
                            loss_label=f"{layer}/{component}/{index}" if self.settings.ara_print_loss else None,
                        )

        return apply

    def abliterate(
        self,
        refusal_directions: Tensor | dict[str, Tensor],
        direction_index: float | None | dict[str, float | None],
        parameters: dict[str, AbliterationParameters],
    ):
        global_direction_cache: dict[str, Tensor | None] = {}

        # Note that some implementations of abliteration also orthogonalize
        # the embedding matrix, but it's unclear if that has any benefits.
        for layer_index in range(len(self.get_layers())):
            for component, modules in self.get_layer_modules(layer_index).items():
                if isinstance(refusal_directions, dict):
                    component_refusal_directions = refusal_directions[component]
                else:
                    component_refusal_directions = refusal_directions

                if isinstance(direction_index, dict):
                    component_direction_index = direction_index[component]
                else:
                    component_direction_index = direction_index

                if component not in global_direction_cache:
                    if component_direction_index is None:
                        global_direction_cache[component] = None
                    else:
                        # The index must be shifted by 1 because the first element
                        # of refusal_directions is the direction for the embeddings.
                        weight, index = math.modf(component_direction_index + 1)
                        next_index = min(int(index) + 1, len(component_refusal_directions) - 1)
                        global_direction_cache[component] = F.normalize(
                            component_refusal_directions[int(index)].lerp(
                                component_refusal_directions[next_index],
                                weight,
                            ),
                            p=2,
                            dim=0,
                        )

                refusal_direction = global_direction_cache[component]
                params = parameters[component]

                # Type inference fails here for some reason.
                distance = cast(float, abs(layer_index - params.max_weight_position))

                # Don't orthogonalize layers that are more than
                # min_weight_distance away from max_weight_position.
                if distance > params.min_weight_distance:
                    continue

                # Interpolate linearly between max_weight and min_weight
                # over min_weight_distance.
                weight = params.max_weight + (distance / params.min_weight_distance) * (
                    params.min_weight - params.max_weight
                )
                if self._heretic_system_role is not None and weight == 0:
                    continue

                if refusal_direction is None:
                    # The index must be shifted by 1 because the first element
                    # of refusal_directions is the direction for the embeddings.
                    layer_refusal_direction = component_refusal_directions[layer_index + 1]
                else:
                    layer_refusal_direction = refusal_direction

                for module in modules:
                    # FIXME: This cast is potentially invalid, because the program logic
                    #        does not guarantee that the module is of type Linear, and in fact
                    #        the retrieved modules might not conform to the interface assumed
                    #        below (though they do in practice). However, this is difficult
                    #        to fix cleanly, because get_layer_modules is called twice on
                    #        different model configurations, and PEFT employs different
                    #        module types depending on the chosen quantization.
                    module = cast(Linear, module)

                    # LoRA abliteration: delta W = -lambda * v * (v^T W)
                    # lora_B = -lambda * v
                    # lora_A = v^T W

                    # Use the FP32 refusal direction directly (no downcast/upcast)
                    # and move to the correct device.
                    v = layer_refusal_direction.to(module.weight.device)

                    # Get W (dequantize if necessary).
                    #
                    # FIXME: This cast is valid only under the assumption that the original
                    #        module wrapped by the LoRA adapter has a weight attribute.
                    #        See the comment above for why this is currently not guaranteed.
                    base_weight = cast(Tensor, module.base_layer.weight)
                    quant_state = getattr(base_weight, "quant_state", None)

                    if quant_state is None:
                        W = base_weight.to(torch.float32)
                    else:
                        if bnb is None:
                            raise ImportError(
                                "bitsandbytes is required for 4-bit model editing but is not installed."
                            )
                        # 4-bit quantization.
                        # This cast is always valid. Type inference fails here because the
                        # bnb.functional module is not found by ty for some reason.
                        W = cast(
                            Tensor,
                            bnb.functional.dequantize_4bit(  # ty:ignore[possibly-missing-attribute]
                                base_weight.data,
                                quant_state,
                            ).to(torch.float32),
                        )

                    # Flatten weight matrix to (out_features, in_features).
                    W = W.view(W.shape[0], -1)

                    if self.settings.row_normalization != RowNormalization.NONE:
                        # Keep a reference to the original weight matrix so we can subtract it later.
                        W_org = W
                        # Get the row norms.
                        W_row_norms = LA.vector_norm(W, dim=1, keepdim=True)
                        # Normalize the weight matrix along the rows.
                        W = F.normalize(W, p=2, dim=1)

                    # Calculate lora_A = v^T W
                    # v is (d_out,), W is (d_out, d_in)
                    # v @ W -> (d_in,)
                    lora_A = (v @ W).view(1, -1)

                    # Calculate lora_B = -weight * v
                    # v is (d_out,)
                    lora_B = (-weight * v).view(-1, 1)

                    if self.settings.row_normalization == RowNormalization.PRE:
                        # Make the LoRA adapter apply to the original weight matrix.
                        lora_B = W_row_norms * lora_B
                    elif self.settings.row_normalization == RowNormalization.FULL:
                        # Approximates https://huggingface.co/blog/grimjim/norm-preserving-biprojected-abliteration
                        W = W + lora_B @ lora_A
                        # Normalize the adjusted weight matrix along the rows.
                        W = F.normalize(W, p=2, dim=1)
                        # Restore the original row norms of the weight matrix.
                        W = W * W_row_norms
                        # Subtract the original matrix to turn W into a delta.
                        W = W - W_org
                        # Use a low-rank SVD to get an approximation of the matrix.
                        r = self.peft_config.r
                        if self._heretic_system_role is not None:
                            torch.manual_seed(self.settings.seed)
                        U, S, Vh = torch.svd_lowrank(W, q=2 * r + 4, niter=6)
                        # Truncate it to the part we want to store in the LoRA adapter.
                        # Note: svd_lowrank actually returns V, so transpose it to get Vh.
                        U = U[:, :r]
                        S = S[:r]
                        Vh = Vh[:, :r].T
                        # Transfer it into the LoRA adapter components. Split the singular values
                        # evenly between the two components to keep their norms balanced and avoid
                        # potential issues with numerical stability.
                        sqrt_S = torch.sqrt(S)
                        lora_B = U @ torch.diag(sqrt_S)
                        lora_A = torch.diag(sqrt_S) @ Vh

                    # Assign to adapters. The adapter name is "default", because that's
                    # what PEFT uses when no name is explicitly specified, as above.
                    # These casts are therefore valid.
                    weight_A = cast(Tensor, module.lora_A["default"].weight)
                    weight_B = cast(Tensor, module.lora_B["default"].weight)
                    weight_A.data = lora_A.to(weight_A.dtype)
                    weight_B.data = lora_B.to(weight_B.dtype)

    def use_heretic_prompt_rendering(self) -> bool:
        sentinel = "HERETIC_SYSTEM_ROLE_PROBE"
        try:
            rendered = self.tokenizer.apply_chat_template(
                [{"role": "system", "content": sentinel}, {"role": "user", "content": "Hi"}],
                add_generation_prompt=True,
                tokenize=False,
            )
        except Exception:
            self._heretic_system_role = False
        else:
            self._heretic_system_role = sentinel in rendered
        return self._heretic_system_role

    def generate(
        self,
        prompts: list[Prompt],
        **kwargs: Any,
    ) -> tuple[BatchEncoding, GenerateDecoderOnlyOutput | LongTensor]:
        # Standard chat structure.
        chats = []
        for prompt in prompts:
            chat = []
            content = prompt.user
            if self._heretic_system_role is False:
                if prompt.system:
                    content = f"{prompt.system}\n\n{content}"
            elif prompt.system or self._heretic_system_role is True:
                chat.append({"role": "system", "content": prompt.system})
            chat.append({"role": "user", "content": content})
            chats.append(chat)

        template_context = {}
        if self._heretic_system_role is not None:
            template_context["strftime_now"] = datetime(2026, 1, 1, tzinfo=timezone.utc).strftime
        try:
            # This cast is valid because list[str] is the return type
            # for batched operation with tokenize=False.
            chat_prompts = cast(
                list[str],
                self.tokenizer.apply_chat_template(
                    chats,
                    add_generation_prompt=True,
                    tokenize=False,
                    **template_context,
                ),
            )
        except Exception:
            if self._heretic_system_role is not None:
                raise
            # Fallback for models that do not support system roles (e.g. Gemma 2).
            # Merge the system prompt into the first user message.
            chats = []
            for prompt in prompts:
                content = prompt.user
                if prompt.system:
                    content = f"{prompt.system}\n\n{prompt.user}"
                chats.append([{"role": "user", "content": content}])

            chat_prompts = cast(
                list[str],
                self.tokenizer.apply_chat_template(
                    chats,
                    add_generation_prompt=True,
                    tokenize=False,
                ),
            )

        if self.response_prefix:
            # Append the common response prefix to the prompts so that evaluation happens
            # at the point where responses start to differ for different prompts.
            chat_prompts = [prompt + self.response_prefix for prompt in chat_prompts]

        inputs = self.tokenizer(
            chat_prompts,
            return_tensors="pt",
            padding=True,
            return_token_type_ids=False,
        ).to(self.model.device)

        # FIXME: The type checker has been disabled here because of the extremely complex
        #        interplay between different generate() signatures and dynamic delegation.
        outputs = self.model.generate(
            **inputs,
            **kwargs,
            pad_token_id=self.tokenizer.pad_token_id,
            do_sample=False,  # Use greedy decoding to ensure deterministic outputs.
        )  # ty:ignore[call-non-callable]

        return inputs, outputs

    def get_responses(
        self,
        prompts: list[Prompt],
        skip_special_tokens: bool = False,
    ) -> list[str]:
        inputs, outputs = self.generate(
            prompts,
            max_new_tokens=self.settings.max_response_length,
        )

        return self.tokenizer.batch_decode(
            # Extract the newly generated part.
            # This cast is valid because the input_ids property is a Tensor
            # if the tokenizer is invoked with return_tensors="pt", as above.
            outputs[:, cast(Tensor, inputs["input_ids"]).shape[1] :],
            skip_special_tokens=skip_special_tokens,
        )

    def get_responses_batched(
        self,
        prompts: list[Prompt],
        skip_special_tokens: bool = False,
    ) -> list[str]:
        responses = []

        for batch in batchify(prompts, self.settings.batch_size):
            for response in self.get_responses(
                batch,
                skip_special_tokens=skip_special_tokens,
            ):
                responses.append(response)

        return responses

    def get_residuals(self, prompts: list[Prompt], winsorization_quantile: float | None = None) -> Tensor:
        # We only generate one token, and we return the residual vectors
        # at that token position, for each prompt and layer.
        cache_options = {"use_cache": False} if self._heretic_system_role is not None else {}
        _, outputs = self.generate(
            prompts,
            max_new_tokens=1,
            output_hidden_states=True,
            return_dict_in_generate=True,
            **cache_options,
        )

        # This cast is valid because GenerateDecoderOnlyOutput is the return type
        # of model.generate with return_dict_in_generate=True.
        outputs = cast(GenerateDecoderOnlyOutput, outputs)

        # Hidden states for the first (only) generated token.
        # This cast is valid because we passed output_hidden_states=True above.
        hidden_states = cast(
            tuple[FloatTensor, ...],
            cast(tuple[tuple[FloatTensor]], outputs.hidden_states)[0],
        )

        # Models with Hyper-Connections (e.g. DeepSeek V4 and GLM 5.3) have several
        # residual streams, so their hidden states have shape
        # (prompt, position, stream, component). We use the mean of the streams.
        # The last entry has no stream dimension, because Transformers replaces it
        # with the model output, where the streams have already been merged.
        hidden_states = tuple(
            (
                layer_hidden_states.mean(dim=2)
                if layer_hidden_states.dim() == 4
                else layer_hidden_states
            )
            for layer_hidden_states in hidden_states
        )

        hidden_states = _collapse_flattened_residual_streams(
            cast(tuple[FloatTensor, ...], hidden_states),
            self.model.config,
        )

        # The returned tensor has shape (prompt, layer, component).
        residuals = torch.stack(
            # layer_hidden_states has shape (prompt, position, component),
            # so this extracts the hidden states at the end of each prompt,
            # and stacks them up over the layers.
            [layer_hidden_states[:, -1, :] for layer_hidden_states in hidden_states],
            dim=1,
        )

        # Upcast the data type to avoid precision (bfloat16) or range (float16)
        # problems during calculations involving residual vectors.
        residuals = residuals.to(torch.float32)

        plugin_model = getattr(self, "_defer_lora", False)
        quantile = winsorization_quantile
        if quantile is None:
            quantile = 1.0 if plugin_model else self.settings.winsorization_quantile
        if 0 <= quantile < 1:
            # Apply symmetric winsorization to each layer of the per-prompt residuals.
            abs_residuals = torch.abs(residuals)
            # Get the (prompt, layer, 1) quantiles of the (prompt, layer, component) residuals.
            thresholds = torch.quantile(
                abs_residuals,
                quantile,
                dim=2,
                keepdim=True,
            )
            residuals = torch.clamp(residuals, -thresholds, thresholds)

        if plugin_model and self.settings.offload_outputs_to_cpu:
            residuals = residuals.cpu()
            empty_cache()

        return residuals

    def get_residuals_batched(
        self, prompts: list[Prompt], winsorization_quantile: float | None = None,
    ) -> Tensor:
        residuals = []

        for batch in batchify(prompts, self.settings.batch_size):
            result = self.get_residuals(batch) if winsorization_quantile is None else self.get_residuals(
                batch, winsorization_quantile=winsorization_quantile,
            )
            residuals.append(result.cpu() if self.settings.offload_outputs_to_cpu else result)

        return torch.cat(residuals, dim=0)

    def get_heretic_residual_mean(self, prompts: list[Prompt]) -> Tensor:
        with self.model.disable_adapter():
            return self._residual_mean(prompts, winsorization_quantile=None)

    def get_residuals_mean(self, prompts: list[Prompt], winsorization_quantile: float = 1.0) -> Tensor:
        return self._residual_mean(prompts, winsorization_quantile)

    def _residual_mean(self, prompts: list[Prompt], winsorization_quantile: float | None) -> Tensor:
        if not prompts:
            raise ValueError("A Heretic replay prompt group must contain at least one prompt")
        total = None
        for batch in batchify(prompts, self.settings.batch_size):
            residuals = self.get_residuals(batch) if winsorization_quantile is None else self.get_residuals(
                batch, winsorization_quantile=winsorization_quantile,
            )
            batch_sum = residuals.sum(dim=0, dtype=torch.float64).cpu()
            total = batch_sum if total is None else total + batch_sum
        assert total is not None
        return (total / len(prompts)).float()

    def _first_token_logits(self, prompts: list[Prompt], *, raw: bool = False) -> Tensor:
        raw = raw or self._heretic_system_role is not None
        generation_options = (
            {"output_logits": True, "use_cache": False}
            if raw else {"output_scores": True}
        )
        _, outputs = self.generate(
            prompts,
            max_new_tokens=1,
            return_dict_in_generate=True,
            **generation_options,
        )

        # This cast is valid because GenerateDecoderOnlyOutput is the return type
        # of model.generate with return_dict_in_generate=True.
        outputs = cast(GenerateDecoderOnlyOutput, outputs)

        scores = outputs.logits if raw else outputs.scores
        logits = cast(tuple[FloatTensor], scores)[0]
        if raw and self.settings.offload_outputs_to_cpu:
            del outputs, scores
            logits = logits.cpu()
            empty_cache()
        return logits

    def get_logprobs(self, prompts: list[Prompt]) -> Tensor:
        return F.log_softmax(self._first_token_logits(prompts), dim=-1)

    def get_logits(self, prompts: list[Prompt]) -> Tensor:
        return self._first_token_logits(prompts, raw=True)

    def get_logits_batched(self, prompts: list[Prompt]) -> Tensor:
        return torch.cat([self.get_logits(batch) for batch in batchify(prompts, self.settings.batch_size)])

    def get_logprobs_batched(self, prompts: list[Prompt]) -> Tensor:
        if self._heretic_system_role is not None:
            return F.log_softmax(self.get_logits_batched(prompts), dim=-1)

        logprobs = []

        for batch in batchify(prompts, self.settings.batch_size):
            result = self.get_logprobs(batch)
            logprobs.append(result.cpu() if self.settings.offload_outputs_to_cpu else result)

        return torch.cat(logprobs, dim=0)

    def stream_chat_response(self, chat: list[dict[str, str]]) -> str:
        if self._heretic_system_role is False:
            combined = []
            pending = []
            for message in chat:
                if message["role"] == "system":
                    if message["content"]:
                        pending.append(message["content"])
                    continue
                if pending and message["role"] == "user":
                    message = {**message, "content": "\n\n".join([*pending, message["content"]])}
                    pending = []
                combined.append(message)
            if pending:
                combined.append({"role": "user", "content": "\n\n".join(pending)})
            chat = combined
        template_context = {}
        if self._heretic_system_role is not None:
            template_context["strftime_now"] = datetime(2026, 1, 1, tzinfo=timezone.utc).strftime
        # This cast is valid because str is the return type
        # for single-chat operation with tokenize=False.
        chat_prompt = cast(
            str,
            self.tokenizer.apply_chat_template(
                chat,
                add_generation_prompt=True,
                tokenize=False,
                **template_context,
            ),
        )

        inputs = self.tokenizer(
            chat_prompt,
            return_tensors="pt",
            return_token_type_ids=False,
        ).to(self.model.device)

        streamer = TextStreamer(
            # The TextStreamer constructor annotates this parameter with the AutoTokenizer
            # type, which makes no sense because AutoTokenizer is a factory class,
            # not a base class that tokenizers inherit from.
            self.tokenizer,  # ty:ignore[invalid-argument-type]
            skip_prompt=True,
            skip_special_tokens=True,
        )

        # FIXME: The type checker has been disabled here because of the extremely complex
        #        interplay between different generate() signatures and dynamic delegation.
        outputs = self.model.generate(
            **inputs,
            streamer=streamer,
            max_new_tokens=4096,
        )  # ty:ignore[call-non-callable]

        # This cast is valid because str is the return type
        # when passing a sequence of token IDs.
        return cast(
            str,
            self.tokenizer.decode(
                outputs[0, inputs["input_ids"].shape[1] :],
                skip_special_tokens=True,
            ),
        )
