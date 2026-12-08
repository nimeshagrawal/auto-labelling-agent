"""Offline: the one-command pipeline's config, model-container command, answer parsing, segments and download block."""
import math
import subprocess
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

import run_pipeline as rp
from pipeline import download, label


def choice(tops=None, text=""):
    lp = NS(content=[NS(top_logprobs=[NS(token=t, logprob=math.log(p)) for t, p in tops])]) if tops else None
    return NS(logprobs=lp, message=NS(content=text))


def test_p_yes_from_logprobs_then_text():
    assert math.isclose(label.p_yes(choice([("Yes", 0.6), (" no", 0.2), ("The", 0.2)])), 0.75)
    assert label.p_yes(choice([("The", 0.99), ("yes", 0.01)], text="no")) == 0.0   # too little yes/no mass: text
    assert label.p_yes(choice(text="Based on the clip")) is None


def test_segments_merge_neighbouring_positive_windows():
    wins = [[0, 8, 0.9], [8, 16, 0.6], [16, 24, 0.2], [24, 32, None], [32, 40, 0.95], [40, 43.5, 0.7]]
    assert label.segments(wins, 0.5) == [[0, 16, 0.9], [32, 43.5, 0.95]]
    assert label.segments(wins, 0.99) == []


def test_label_prompt_names_definition_and_hard_negatives():
    p = label.prompt_for({"definition": "A person squeezing dish soap onto a sponge.",
                          "hard_negatives": ["pressing a pump dispenser", "spraying"]}, 8)
    assert "8-second clip" in p and "does it show a person squeezing dish soap onto a sponge?" in p
    assert "These do NOT count: pressing a pump dispenser; spraying." in p
    assert "TV ad" in label.prompt_for({"definition": "TV ad", "hard_negatives": []}, 8)


def test_youtube_block_stops_the_other_downloads(tmp_path, monkeypatch):
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd[-1])
        return subprocess.CompletedProcess(cmd, 1, "", "ERROR: [youtube] x: Sign in to confirm you're not a bot.")

    monkeypatch.setattr(download.subprocess, "run", fake_run)
    (tmp_path / "videos").mkdir()
    (tmp_path / "videos" / "have.mp4").write_bytes(b"x")            # already downloaded: kept, not fetched again
    res, blocked = download.run(["have", "a", "b", "c"], tmp_path / "videos",
                                {"format": "b", "workers": 1, "max_gb": 1})
    assert "not a bot" in blocked and len(calls) == 1
    assert res["have"] == tmp_path / "videos" / "have.mp4"
    assert res["a"].startswith("ERROR blocked") and res["c"].startswith("ERROR skipped")


def test_yt_dlp_command_has_format_rate_cookies_proxy(tmp_path):
    cmd = download.yt_dlp_cmd({"format": "f360", "rate_limit": "1M", "proxy": "socks5://p:1"}, "vid", tmp_path,
                              cookies="/tmp/c.txt")
    assert cmd[cmd.index("-f") + 1] == "f360" and cmd[cmd.index("--limit-rate") + 1] == "1M"
    assert cmd[cmd.index("--cookies") + 1] == "/tmp/c.txt" and cmd[cmd.index("--proxy") + 1] == "socks5://p:1"
    assert cmd[-1] == "https://www.youtube.com/watch?v=vid"


def test_config_file_and_model_container_command(monkeypatch):
    cfg = rp.load_config(rp.ROOT / "pipeline.yaml")
    assert set(cfg["use"].values()) <= set(cfg["models"])
    assert "${USER}" not in cfg["docker"]["name_prefix"]
    eps = rp.endpoints(cfg)
    assert eps["labeller"]["url"] == f"http://127.0.0.1:{cfg['models'][cfg['use']['labeller']]['port']}/v1"
    # a Hugging Face snapshot links into ../../blobs: the whole repo dir is mounted
    assert rp.weights_mount("/hf/hub/models--a--b/snapshots/123") == "/hf/hub/models--a--b"
    assert rp.weights_mount("/models/plain") == "/models/plain"

    cmds = []
    monkeypatch.setattr(rp, "state", lambda c: "")
    monkeypatch.setattr(rp, "gpu_free", lambda g, u=0.85: (True, ""))
    monkeypatch.setattr(rp.Path, "exists", lambda self: True)
    monkeypatch.setattr(rp, "sh", lambda cmd, **kw: cmds.append(cmd) or subprocess.CompletedProcess(cmd, 0, "", ""))
    cfg["models"]["m"] = {"image": "img:1", "weights": "/hf/models--a--b/snapshots/1", "gpu": 7, "port": 9999,
                          "chat_template": "docker/reviso_nothink_chat_template.jinja", "args": ["--x", 1]}
    rp.start_model(cfg, "m")
    c = cmds[-1]
    assert c[c.index("--gpus") + 1] == "device=7" and "127.0.0.1:9999:8000" in c
    assert "/hf/models--a--b:/hf/models--a--b:ro" in c
    assert c[c.index("img:1") + 1:][:4] == ["--model", "/hf/models--a--b/snapshots/1", "--served-model-name", "m"]
    assert c[-2:] == ["--x", "1"] and "/templates/reviso_nothink_chat_template.jinja" in c


def test_hugging_face_repo_id_weights(tmp_path):
    cfg = {"hf_home": str(tmp_path)}
    assert rp.is_repo_id("Qwen/Qwen3-VL-8B-Instruct") and not rp.is_repo_id("not a/repo id")
    assert rp.resolve_weights(cfg, "org/model") == "org/model"     # not cached: vLLM downloads it into hf_home
    a = rp.weights_args(cfg, "org/model")
    assert f"{tmp_path}:/hf" in a and "HF_HOME=/hf" in a and "HF_HUB_OFFLINE=1" not in a and "--user" in a
    repo = tmp_path / "hub" / "models--org--model"
    (repo / "snapshots" / "abc").mkdir(parents=True)                # cached without refs/main (a copied cache)
    assert rp.resolve_weights(cfg, "org/model") == str(repo / "snapshots" / "abc")
    (repo / "snapshots" / "def").mkdir(); (repo / "refs").mkdir(); (repo / "refs" / "main").write_text("def\n")
    snap = rp.resolve_weights(cfg, "org/model")
    assert snap == str(repo / "snapshots" / "def")
    assert rp.weights_args(cfg, snap) == ["-v", f"{repo}:{repo}:ro", "-e", "HF_HUB_OFFLINE=1"]


def test_busy_gpu_is_refused(monkeypatch):
    cfg = rp.load_config(rp.ROOT / "pipeline.yaml")
    monkeypatch.setattr(rp, "state", lambda c: "")
    monkeypatch.setattr(rp, "gpu_free", lambda g, u=0.85: (False, "30000 of 40960 MiB in use"))
    monkeypatch.setattr(rp.Path, "exists", lambda self: True)
    with pytest.raises(SystemExit, match="GPU .* lacks memory"):
        rp.start_model(cfg, cfg["use"]["labeller"])


def test_run_folder_name_from_prompt():
    assert rp.slug("find 40 videos of dosing: a person squeezing soap") == "dosing_a_person_squeezing"
    assert rp.slug("") == "run"
