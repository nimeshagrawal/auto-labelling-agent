"""Zero-shot benchmark of every window pipeline that fits on GPU1 on the hand_washing test split (scenario test)."""
import json
from autolabel.context import Ctx
from autolabel.orchestrator import agent
from autolabel.orchestrator.planner import enumerate_candidates
from autolabel.eval.benchmark import benchmark

ctx = Ctx.load("hand_washing")
skip = ("internvl3.5-8b", "qwen2.5vl-7b")   # ~33 GB each: do not fit beside another service on GPU1
pipes = [p for p in enumerate_candidates(ctx) if not any(m in skip for m in p.models())]
print("pipelines:", [p.id for p in pipes], flush=True)
before = agent.running_services(ctx)
try:
    with agent.loop_lock(ctx):
        rep = benchmark(ctx, pipes, split="test")
finally:
    agent.release_models(ctx, before)
print("report:", rep["paths"]["md"])
