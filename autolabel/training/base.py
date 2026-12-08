"""Trainer interface: every trainer consumes a frozen dataset manifest plus the generated train_config.yaml.

Both inputs are produced by the engine (datasets.build, training.config_gen), so the in-repo student and the
the external framework always train on exactly the same windows.
"""
from __future__ import annotations

import os
from pathlib import Path

import yaml


class Trainer:
    name: str = ""

    def train(self, ctx, manifest_path: str | os.PathLike, config_path: str | os.PathLike) -> dict:
        raise NotImplementedError

    @staticmethod
    def load_config(config_path: str | os.PathLike | None) -> dict:
        if not config_path:
            return {}
        with open(Path(config_path)) as f:
            return yaml.safe_load(f) or {}
