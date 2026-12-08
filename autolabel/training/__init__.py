"""Training: config + data export generated from the spec and a dataset manifest, and the trainers using it.

  student        in-repo logistic head on cached SigLIP features -> registry entry (model.yaml)
  temporal_head  in-repo MLP over neighbour-window context of the same features, class-balanced, look-alikes
                 weighted, early-stopped on seed channels -> the same kind of registry entry (head: temporal)
  external       the external training framework, called through training.external.command (dry run until it is set)
"""
from __future__ import annotations

from autolabel.training.base import Trainer
from autolabel.training.config_gen import generate_config
from autolabel.training.external import ExternalTrainer
from autolabel.training.student_trainer import StudentTrainer
from autolabel.training.temporal_trainer import TemporalHeadTrainer

TRAINERS: dict[str, type[Trainer]] = {"student": StudentTrainer, "temporal_head": TemporalHeadTrainer,
                                      "external": ExternalTrainer}


def get_trainer(name: str) -> Trainer:
    if name not in TRAINERS:
        raise KeyError(f"unknown trainer {name!r} (known: {', '.join(TRAINERS)})")
    return TRAINERS[name]()


def run_training(ctx, trainer: str = "student", manifest_path=None, out_dir=None) -> dict:
    """build config -> train in one call. Defaults: the concept's newest dataset, out_dir next to the models."""
    if manifest_path is None:
        ds = ctx.store.datasets(ctx.concept)
        if not ds:
            raise RuntimeError(f"no dataset for {ctx.concept}; run datasets.build.build_dataset first")
        manifest_path = ds[-1]["manifest"]
        dataset_id = ds[-1]["dataset_id"]
    else:
        from autolabel.datasets.build import load_manifest

        dataset_id = load_manifest(manifest_path)["dataset_id"]
    t = get_trainer(trainer)
    out_dir = out_dir or ctx.paths.models / ctx.concept / "runs" / f"{dataset_id}-{t.name}"
    config = generate_config(ctx, manifest_path, t, out_dir)
    return {"trainer": t.name, "config": str(config), **t.train(ctx, manifest_path, config)}


__all__ = ["Trainer", "StudentTrainer", "TemporalHeadTrainer", "ExternalTrainer", "TRAINERS", "get_trainer", "generate_config",
           "run_training"]
