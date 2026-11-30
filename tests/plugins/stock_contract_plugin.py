# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Stock Heretic 2.1 plugin declarations used unchanged by the contract tests.
# This file intentionally imports only public `heretic.*` contract modules and
# declares plugins exactly as the upstream documentation shows, so it can be
# loaded both as `stock_contract_plugin.ResponseProbe` and as
# `path/to/stock_contract_plugin.py:ResponseProbe`.

from dataclasses import dataclass
from typing import Any

from optuna import Trial
from pydantic import BaseModel

from heretic.modifier import Modifier
from heretic.plugin import Context
from heretic.scorer import Score, Scorer
from heretic.utils import Prompt


class ProbeSettings(BaseModel):
    label: str = "probe"
    weight: float = 1.0


class ResponseProbe(Scorer):
    settings: ProbeSettings

    def get_score(self, ctx: Context) -> Score:
        responses = ctx.get_responses(
            [Prompt(system="contract", user=self.settings.label)]
        )
        value = self.settings.weight * len(responses[0])
        return Score(
            value=value,
            rich_display=f"{value:.1f}",
            md_display=f"{value:.1f}",
        )


@dataclass
class NoopParameters:
    offset: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {"offset": self.offset}

    def to_presentation_dict(self) -> dict[str, str]:
        return {"offset": str(self.offset)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NoopParameters":
        return cls(**data)


class ModifierProbe(Modifier[NoopParameters]):
    settings: ProbeSettings

    def suggest_parameters(self, ctx: Context, trial: Trial) -> NoopParameters:
        return NoopParameters(offset=trial.suggest_int("offset", 0, 10))

    def modify_model(self, ctx: Context, parameters: NoopParameters) -> None:
        model = ctx.get_model()
        model.modified_offsets = [
            *getattr(model, "modified_offsets", []),
            parameters.offset,
        ]

    def reset_model(self, ctx: Context) -> None:
        model = ctx.get_model()
        model.reset_count = getattr(model, "reset_count", 0) + 1
