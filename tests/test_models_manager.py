"""ModelManager: GPU1 memory planning, eviction of this project's idle services only, staged starts, waits.

docker compose, nvidia-smi and the health probe are simulated: a fake compose keeps the set of running
services, the fake GPU's used memory is the sum of their sizes plus other users' memory.
"""
from __future__ import annotations

import subprocess

import pytest

from autolabel.config import ROOT
from autolabel.models import manager as mm
from autolabel.models.manager import ModelManager, ModelStartError
from autolabel.resources import ResourceError

TOTAL_MB = 46068
SIZE_MB = {"siglip": 4096, "gdino": 3072, "clip": 3072, "qwen3vl": 26624, "internvl": 33792, "qwen25vl": 33792}


class FakeHost:
    def __init__(self, running=(), other_mb=0, loading=None, crash=(), sizes=None):
        self.running, self.other_mb = set(running), other_mb
        self.sizes = {**SIZE_MB, **(sizes or {})}  # real footprint (may differ from the registry estimate)
        self.loading = dict(loading or {})        # service -> health probes before it answers
        self.crash = set(crash)                   # services that exit right after `up`
        self.cmds, self.envs = [], []

    # subprocess.run replacement for `docker compose ...`
    def run(self, cmd, capture_output=True, text=True, env=None, timeout=None):
        assert cmd[:2] == ["docker", "compose"], cmd
        self.cmds.append(cmd)
        self.envs.append(env)
        args = cmd[cmd.index("--profile") + 2:]
        out = ""
        if args[0] == "ps":
            out = "\n".join(sorted(self.running))
        elif args[0] == "up":
            started = [a for a in args[1:] if a not in ("-d", "--pull", "never")]
            self.running |= set(started) - self.crash
        elif args[0] == "stop":
            self.running -= set(args[1:])
        elif args[0] == "down":
            self.running.clear()
        elif args[0] == "logs":
            out = "INFO loading weights\nERROR CUDA out of memory"
        return subprocess.CompletedProcess(cmd, 0, out, "")

    def gpu(self, index):
        used = self.other_mb + sum(self.sizes[s] for s in self.running)
        return {"index": index, "used_mb": used, "total_mb": TOTAL_MB, "free_mb": TOTAL_MB - used, "util": 0,
                "processes": []}

    def health(self, entry):
        s = entry.docker_service
        if s not in self.running:
            return False
        if self.loading.get(s, 0) > 0:
            self.loading[s] -= 1
            return False
        return True

    def compose(self, verb):
        """Argument lists (after the common prefix) of the compose calls with this verb."""
        return [c[c.index("--profile") + 2:] for c in self.cmds if c[c.index("--profile") + 2] == verb]


@pytest.fixture
def host(monkeypatch):
    def make(**kw) -> FakeHost:
        h = FakeHost(**kw)
        monkeypatch.setattr(mm.subprocess, "run", h.run)
        monkeypatch.setattr(mm, "gpu_status", h.gpu)
        monkeypatch.setattr(mm, "health", h.health)
        return h
    return make


def manager(ctx) -> ModelManager:
    # the eviction scenarios below are written for a 26 GB qwen3vl (the registry's measured size may differ)
    ctx.registry["qwen3vl-8b"].gpu_mem_gb = 26
    ctx.registry["internvl3.5-8b"].gpu_mem_gb = 33   # scenario sizes, independent of the registry's current values
    ctx.registry["qwen2.5vl-7b"].gpu_mem_gb = 33
    return ModelManager(ctx, poll_s=0, release_wait_s=0)


def test_compose_command_and_env(ctx, host):
    h = host()
    m = manager(ctx)
    assert m.compose_cmd("ps") == ["docker", "compose", "-f", str(ROOT / "docker" / "docker-compose.models.yml"),
                                   "-p", "autolabel", "--profile", "*", "ps"]
    m.status()
    env = h.envs[0]
    assert env["AUTOLABEL_DATA"] == str(ctx.paths.data)
    assert env["AUTOLABEL_RUNTIME"].endswith("configs/runtime.yaml")
    assert env["AUTOLABEL_GPU"] == str(ctx.cfg["resources"]["gpu"])   # containers go where the memory is planned


def test_autolabel_gpu_env_moves_engine_and_containers(ctx, host, monkeypatch):
    from autolabel.config import load_runtime

    monkeypatch.setenv("AUTOLABEL_GPU", "3")
    cfg = load_runtime()
    assert cfg["resources"]["gpu"] == 3
    monkeypatch.setattr(ctx, "cfg", cfg)
    h = host()
    m = manager(ctx)
    m.status()
    assert m.gpu == 3 and h.envs[0]["AUTOLABEL_GPU"] == "3"
    monkeypatch.setenv("AUTOLABEL_GPU", "")
    assert load_runtime()["resources"]["gpu"] == 1       # unset / empty: runtime.yaml decides


def test_up_trio_fits_and_starts_small_servers_before_vllm(ctx, host):
    h = host()
    started = manager(ctx).up(["qwen3vl-8b", "siglip-so400m", "gdino-base"])
    assert sorted(started) == ["gdino-base", "qwen3vl-8b", "siglip-so400m"]
    ups = h.compose("up")
    assert ups == [["up", "-d", "--pull", "never", "gdino", "siglip"], ["up", "-d", "--pull", "never", "qwen3vl"]]
    assert not h.compose("stop") and h.running == {"siglip", "gdino", "qwen3vl"}


def test_up_skips_healthy_and_inprocess_models(ctx, host):
    h = host(running={"siglip"})
    ctx.registry.entries["student-x"] = ctx.registry["siglip-so400m"].__class__(
        id="student-x", kind="inprocess", adapter="student", version="1", tasks=["classify_windows"],
        roles=["classifier"], label_types=["temporal_segment"])
    assert manager(ctx).up(["siglip-so400m", "student-x"]) == []
    assert not h.compose("up")


def test_need_mb_counts_reserve_and_shared_services_once(ctx):
    m = manager(ctx)
    q = ctx.registry["qwen3vl-8b"]
    assert m.need_mb([q]) == 26 * 1024 + 2048
    assert m.need_mb([q, q, ctx.registry["siglip-so400m"]]) == (26 + 4) * 1024 + 2048


def test_evicts_only_idle_project_services(ctx, host):
    h = host(running={"qwen3vl", "siglip"})                    # 30.7 GB used: internvl (33 GB + reserve) won't fit
    manager(ctx).up(["siglip-so400m", "internvl3.5-8b"])
    assert h.compose("stop") == [["stop", "qwen3vl"]]          # siglip was requested, so it stays
    assert h.compose("up") == [["up", "-d", "--pull", "never", "internvl"]]
    assert h.running == {"siglip", "internvl"}


def test_eviction_is_minimal_and_largest_first(ctx, host):
    h = host(running={"qwen3vl", "siglip", "gdino"})           # stopping qwen3vl alone frees enough for internvl
    manager(ctx).up(["internvl3.5-8b"])
    assert h.compose("stop") == [["stop", "qwen3vl"]] and h.running == {"siglip", "gdino", "internvl"}


def test_second_eviction_round_when_estimate_is_optimistic(ctx, host):
    # the plan says qwen3vl = 26 GB; here it really holds 20 GB, so stopping it frees less than planned
    h = host(running={"qwen3vl", "siglip", "gdino"}, other_mb=5000, sizes={"qwen3vl": 20000})
    manager(ctx).up(["internvl3.5-8b"])
    stops = h.compose("stop")
    assert stops[0] == ["stop", "qwen3vl"]                      # largest first, then the rest in a second round
    assert stops[1][0] == "stop" and set(stops[1][1:]) == {"siglip", "gdino"} and len(stops) == 2
    assert h.running == {"internvl"}


def test_eviction_does_not_wait_for_memory_that_never_comes(ctx, host):
    import time
    host(running={"qwen3vl", "siglip", "gdino"}, other_mb=5000, sizes={"qwen3vl": 20000})
    t = time.time()
    ModelManager(ctx, poll_s=0, release_wait_s=3600).up(["internvl3.5-8b"])   # release done once memory is stable
    assert time.time() - t < 5


def test_still_short_after_eviction_raises(ctx, host):
    h = host(running={"gdino"}, other_mb=15000)                # someone else holds 15 GB of GPU1
    with pytest.raises(ResourceError, match=r"MB free \(.*\), need 35840 MB"):
        manager(ctx).up(["internvl3.5-8b"])
    assert h.compose("stop") == [["stop", "gdino"]] and not h.compose("up")


def test_no_evict_raises_without_touching_containers(ctx, host):
    h = host(running={"qwen3vl"})
    with pytest.raises(ResourceError, match="evict=True"):
        manager(ctx).up(["qwen2.5vl-7b"], evict=False)
    assert not h.compose("stop") and not h.compose("up") and h.running == {"qwen3vl"}


def test_request_larger_than_gpu_fails_before_evicting(ctx, host):
    h = host(running={"siglip"})
    with pytest.raises(ResourceError, match="start fewer models"):
        manager(ctx).up(["qwen3vl-8b", "internvl3.5-8b"])
    assert not h.compose("stop") and not h.compose("up") and h.running == {"siglip"}


def test_loading_container_is_waited_for_not_restarted(ctx, host):
    h = host(running={"qwen3vl"}, loading={"qwen3vl": 3})     # started earlier, still loading weights
    started = manager(ctx).up(["qwen3vl-8b", "siglip-so400m"])
    assert sorted(started) == ["qwen3vl-8b", "siglip-so400m"]
    assert h.compose("up") == [["up", "-d", "--pull", "never", "siglip"]]
    assert h.loading["qwen3vl"] == 0


def test_health_timeout_reports_logs(ctx, host):
    host(loading={"siglip": 10 ** 6})
    ctx.cfg["docker"]["health_timeout_s"] = 0
    with pytest.raises(ModelStartError, match="not healthy") as e:
        manager(ctx).up(["siglip-so400m"])
    assert "ERROR CUDA out of memory" in str(e.value)


def test_crashed_container_fails_fast(ctx, host):
    host(crash={"gdino"})
    with pytest.raises(ModelStartError, match="exited") as e:
        manager(ctx).up(["gdino-base"])
    assert "CUDA out of memory" in str(e.value)


def test_down(ctx, host):
    h = host(running={"siglip", "qwen3vl"})
    m = manager(ctx)
    assert m.down(["siglip-so400m", "gdino-base"]) == ["gdino", "siglip"]
    assert h.compose("stop") == [["stop", "gdino", "siglip"]] and h.compose("rm") == [["rm", "-f", "gdino", "siglip"]]
    assert m.down() == ["qwen3vl"]
    assert h.compose("down") == [["down", "--remove-orphans"]] and not h.running


def test_ensure_is_up_with_eviction(ctx, host):
    h = host(running={"internvl"})
    manager(ctx).ensure(["qwen3vl-8b"])
    assert h.compose("stop") == [["stop", "internvl"]] and h.running == {"qwen3vl"}


def test_status(ctx, host):
    host(running={"siglip"}, other_mb=100)
    st = manager(ctx).status()
    assert st["gpu"]["free_mb"] == TOTAL_MB - 100 - 4096
    rows = {r["id"]: r for r in st["models"]}
    assert set(rows) == {"siglip-so400m", "clip-vit-l14", "gdino-base", "qwen3vl-8b", "internvl3.5-8b", "qwen2.5vl-7b",
                         "tarsier2-7b", "reviso-9b", "mmgdino-large", "owlv2-large", "owlv2-base", "sam3"}
    assert rows["siglip-so400m"] == {"id": "siglip-so400m", "kind": "http", "service": "siglip",
                                     "endpoint": "http://localhost:8101", "running": True, "healthy": True,
                                     "gpu_mem_gb": 4}
    assert rows["qwen3vl-8b"]["running"] is False and rows["qwen3vl-8b"]["healthy"] is False


def test_running_vllm_keeps_room_to_grow_into(ctx, host, monkeypatch):
    # 2026-10-15: qwen3vl held 20.4 GB idle beside a 17.5 GB tenant; siglip squeezed into the 8 GB left and
    # qwen3vl then ran out of memory encoding video. Its unused budget counts as taken, so siglip evicts it.
    h = host(running={"qwen3vl"}, other_mb=17500, sizes={"qwen3vl": 20400})
    monkeypatch.setattr(ModelManager, "_service_used_mb", lambda self, s, st: float(h.sizes[s]))
    manager(ctx).up(["siglip-so400m"])
    assert h.compose("stop") == [["stop", "qwen3vl"]] and h.running == {"siglip"}


def test_unmeasured_services_keep_the_old_free_memory_rule(ctx, host):
    h = host(running={"gdino"}, other_mb=17500)                # no GPU process listed: headroom unknown, not owed
    manager(ctx).up(["siglip-so400m"])
    assert not h.compose("stop") and h.running == {"gdino", "siglip"}
