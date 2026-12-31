"""Config-driven Season & Tournament Registry loader."""

from __future__ import annotations

import json
import os
from typing import Any

DEFAULT_REGISTRY_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "config",
    "tournaments.json",
)


def load_tournament_registry(path: str = DEFAULT_REGISTRY_PATH) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def list_events(registry: dict[str, Any]) -> list[dict[str, Any]]:
    return list(registry.get("events", []))


def get_event_by_id(registry: dict[str, Any], event_id: str) -> dict[str, Any]:
    for ev in registry.get("events", []):
        if ev.get("id") == event_id:
            return ev
    events = registry.get("events", [])
    if not events:
        raise ValueError("Tournament registry contains no events.")
    return events[0]


def get_stage_config(event: dict[str, Any], stage_name: str) -> dict[str, Any]:
    stages = event.get("stages", {})
    if stage_name in stages:
        return stages[stage_name]
    if not stages:
        return {"type": "swiss", "seeds": [], "r1_pairings": []}
    return next(iter(stages.values()))
