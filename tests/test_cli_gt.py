"""`autolabel gt import/export/stats`: a JSONL round trip through the CLI between two stores."""
from __future__ import annotations

import json

import pytest

from autolabel.cli import main
from autolabel.store import Store

gt = pytest.importorskip("autolabel.gt")
if not all(hasattr(gt, f) for f in ("import_gt_jsonl", "export_gt_jsonl", "gt_stats")):
    pytest.skip("autolabel.gt is not finished yet", allow_module_level=True)

C = "shaving_face"
SEGS = [{"t0": 4.0, "t1": 12.0, "label": "shaving_face"}, {"t0": 20.0, "t1": 28.0, "label": "applying_lather"}]


def _segments(store: Store) -> list[tuple]:
    return [(s["t0"], s["t1"], s["label"]) for s in store.gt_segments(C, "vid1", sources=("gt",))]


def test_gt_export_import_roundtrip(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("AUTOLABEL_CONCEPT", raising=False)
    a, b = tmp_path / "a", tmp_path / "b"
    monkeypatch.setenv("AUTOLABEL_DATA", str(a))
    src = Store(a / "store.sqlite")
    src.upsert_video("vid1", source="test", title="vid1", channel_id="ch1", duration=40.0)
    src.add_gt(C, "vid1", SEGS, "alice", "gt", [(0.0, 40.0)])
    out = tmp_path / "gt.jsonl"
    assert main(["gt", "export", str(out)]) == 0
    assert "exported shaving_face gt labels" in capsys.readouterr().out
    lines = [json.loads(x) for x in out.read_text().splitlines() if x.strip()]
    assert {x.get("video_id") for x in lines} == {"vid1"}

    monkeypatch.setenv("AUTOLABEL_DATA", str(b))   # a fresh store on "another machine"
    assert main(["gt", "import", str(out)]) == 0
    assert "1 videos, 2 segments" in capsys.readouterr().out
    dst = Store(b / "store.sqlite")
    assert _segments(dst) == [(4.0, 12.0, "shaving_face"), (20.0, 28.0, "applying_lather")]
    assert dst.get_video("vid1")["channel_id"] == "ch1"

    assert main(["gt", "import", str(out)]) == 0          # idempotent: already imported videos are skipped
    assert "pass --replace" in capsys.readouterr().out
    assert main(["gt", "import", str(out), "--replace"]) == 0
    assert len(_segments(dst)) == 2

    assert main(["gt", "stats"]) == 0
    assert "positive_windows" in capsys.readouterr().out


def test_gt_import_rejects_labels_outside_the_spec(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("AUTOLABEL_DATA", str(tmp_path / "data"))
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"kind": "video", "video_id": "v", "duration": 10.0}) + "\n"
                   + json.dumps({"kind": "segment", "video_id": "v", "t0": 0, "t1": 4, "label": "dancing"}) + "\n")
    with pytest.raises(SystemExit) as e:
        main(["gt", "import", str(bad)])
    assert e.value.code == 1
    err = capsys.readouterr().err
    assert err.startswith("error:") and "dancing" in err
    assert Store(tmp_path / "data" / "store.sqlite").gt_videos(C) == []
