"""Opt-in technique physics (drift states, gauge, momentum, instant boost, cutting, drag, link).

Every technique value is a GUESS from docs/TECH_PLAN.md, not the game's real value. Legacy
physics in kartbot.physics is untouched; this package is used only when explicitly selected.
"""

from kartbot.tech.keys import (
                               NEUTRAL,
                               KeyAction,
                               KeyState,
                               LegacyKeyAdapter,
                               Rollover,
                               rollover_step,
                               steer_of,
)
from kartbot.tech.params import DEFAULT_TECH_PARAMS, TechParams
from kartbot.tech.physics import (
                               CLS_FULL,
                               CLS_OPTIMISED,
                               CLS_SHORT,
                               DRIFT,
                               GRIP,
                               SLIDE,
                               TechEvent,
                               TechState,
                               step_control,
                               step_tech,
)

__all__ = [
                               "CLS_FULL",
                               "CLS_OPTIMISED",
                               "CLS_SHORT",
                               "DEFAULT_TECH_PARAMS",
                               "DRIFT",
                               "GRIP",
                               "NEUTRAL",
                               "SLIDE",
                               "KeyAction",
                               "KeyState",
                               "LegacyKeyAdapter",
                               "Rollover",
                               "TechEvent",
                               "TechParams",
                               "TechState",
                               "rollover_step",
                               "steer_of",
                               "step_control",
                               "step_tech",
]
