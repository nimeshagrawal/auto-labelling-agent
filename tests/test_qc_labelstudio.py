"""Label Studio: export config + tasks for the review set, then import a synthetic Label Studio export."""
from __future__ import annotations

import copy
import json
import xml.etree.ElementTree as ET

import pytest

PIPE = {"id": "p-test", "label_type": "temporal_segment", "stages": [
    {"model": "qwen3vl-8b", "task": "classify_windows", "role": "classifier", "params": {}}]}
FR = 25


def _routed_run(ctx, media):
    from autolabel.qc.router import route

    media("vA", 6)
    media("vB", 4)
    ctx.spec.budgets.human_review_pct = 100
    ctx.spec.budgets.audit_pct = 0
    rows = [{"video_id": "vA", "t0": i * 4.0, "t1": (i + 1) * 4.0, "score": s, "label": lab}
            for i, (s, lab) in enumerate([(0.55, "shaving_face"), (0.4, "beard_trimmer"), (0.6, None), (None, None),
                                          (0.3, "other"), (0.7, "manikin")])]
    rows += [{"video_id": "vB", "t0": i * 4.0, "t1": (i + 1) * 4.0, "score": s, "label": None}
             for i, s in enumerate([0.45, 0.5, 0.65, 0.2])]
    run = ctx.store.new_run(ctx.concept, "label", PIPE)
    ctx.store.add_predictions(run, ctx.concept, rows)
    route(ctx, run)
    return run


def _region(start_s, end_s, label):
    return {"from_name": "videoLabels", "to_name": "video", "type": "timelinelabels",
            "value": {"ranges": [{"start": int(start_s * FR), "end": int(end_s * FR)}], "timelinelabels": [label]}}


def test_export_config_and_tasks(ctx, media, tmp_path):
    from autolabel.qc.labelstudio import export_tasks

    run = _routed_run(ctx, media)
    paths = export_tasks(ctx, run, tmp_path / "ls")
    root = ET.fromstring(paths["config"].read_text())
    assert root.tag == "View"
    video = root.find("Video")
    assert (video.get("name"), video.get("value"), video.get("frameRate")) == ("video", "$video", "25")
    tl = root.find("TimelineLabels")
    assert (tl.get("name"), tl.get("toName")) == ("videoLabels", "video")
    assert [lab.get("value") for lab in tl.findall("Label")] == ctx.spec.labels   # unsure included

    tasks = json.loads(paths["tasks"].read_text())
    assert [t["data"]["video_id"] for t in tasks] == ["vA", "vB"]
    t = tasks[0]
    assert t["data"]["video"].startswith("/data/local-files/?d=") and t["data"]["run_id"] == run
    preds = [p for p in ctx.store.predictions(run, qc_status="review") if p["video_id"] == "vA"]
    assert [w["id"] for w in t["data"]["windows"]] == [p["id"] for p in preds]
    assert t["data"]["windows"][1] == {"id": preds[1]["id"], "t0": 4.0, "t1": 8.0, "reason": "uncertain",
                                       "score": 0.4, "model_label": "beard_trimmer"}
    pred = t["predictions"][0]
    assert pred["model_version"] == "p-test"
    res = pred["result"]
    assert all((r["from_name"], r["to_name"], r["type"]) == ("videoLabels", "video", "timelinelabels") for r in res)
    assert [r["value"]["ranges"] for r in res] == [[{"start": i * 100, "end": (i + 1) * 100}] for i in range(6)]
    # model activity when it is a spec label, else positive/background by score, unsure without a score
    assert [r["value"]["timelinelabels"] for r in res] == [["shaving_face"], ["beard_trimmer"], ["shaving_face"],
                                                           ["unsure"], ["background"], ["manikin"]]
    assert [r["value"]["timelinelabels"] for r in tasks[1]["predictions"][0]["result"]] == [
        ["background"], ["shaving_face"], ["shaving_face"], ["background"]]


def test_round_trip_from_synthetic_export(ctx, media, tmp_path):
    from autolabel.qc.labelstudio import export_tasks, import_annotations

    run = _routed_run(ctx, media)
    tasks = json.loads(export_tasks(ctx, run, tmp_path / "ls")["tasks"].read_text())
    tA, tB = tasks

    # vA: accept, accept, relabel, resolve 'unsure', delete a range, shrink one to 40% of its window
    resA = copy.deepcopy(tA["predictions"][0]["result"])
    resA[2]["value"]["timelinelabels"] = ["applying_lather"]
    resA[3]["value"]["timelinelabels"] = ["Shaving Face"]
    resA[5]["value"]["ranges"] = [{"start": int(20 * FR), "end": int(21.6 * FR)}]
    del resA[4]
    # vB: nothing in window 0, 60% of window 1, 40% + another label's 40% of window 2, one range spanning 2-3
    resB = [_region(5.6, 8.0, "shaving_face"), _region(10.0, 11.6, "shaving_face"),
            _region(10.4, 16.0, "holding_razor")]
    export = [
        {"id": 1, "data": tA["data"], "predictions": tA["predictions"],
         "annotations": [{"completed_by": {"id": 7, "email": "rev@team.org"}, "result": resA, "was_cancelled": False}]},
        {"id": 2, "data": tB["data"],
         "annotations": [{"completed_by": 3, "result": resB},
                         {"completed_by": 4, "result": [_region(0, 16, "manikin")], "was_cancelled": True}]},
    ]
    path = tmp_path / "export.json"
    path.write_text(json.dumps(export))
    assert import_annotations(ctx, run, path) == 10

    got = {(r["video_id"], r["t0"]): (r["verdict"], r["reviewer"]) for r in ctx.store.reviews(run)}
    assert [got[("vA", i * 4.0)] for i in range(6)] == [(v, "rev@team.org") for v in (
        "shaving_face", "beard_trimmer", "applying_lather", "shaving_face", "background", "background")]
    assert [got[("vB", i * 4.0)] for i in range(4)] == [(v, "ls_user_3") for v in (
        "background", "shaving_face", "background", "holding_razor")]
    assert ctx.store.predictions(run, qc_status="review") == []


def test_import_rejects_unknown_labels_and_other_runs(ctx, media, tmp_path):
    from autolabel.qc.labelstudio import export_tasks, import_annotations

    run = _routed_run(ctx, media)
    tA = json.loads(export_tasks(ctx, run, tmp_path / "ls")["tasks"].read_text())[0]
    path = tmp_path / "export.json"
    path.write_text(json.dumps([{"data": tA["data"], "annotations": [
        {"completed_by": 1, "result": [_region(0, 4, "shaving_legs")]}]}]))
    with pytest.raises(ValueError, match="shaving_legs"):
        import_annotations(ctx, run, path)
    assert ctx.store.reviews(run) == []

    path.write_text(json.dumps([{"data": dict(tA["data"], run_id="label-other"), "annotations": [
        {"completed_by": 1, "result": []}]}]))
    with pytest.raises(ValueError, match="exported for run label-other"):
        import_annotations(ctx, run, path)


def test_video_urls(tmp_path, monkeypatch):
    from autolabel.qc.labelstudio import local_file_url, video_file

    for k in ("LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT", "LOCAL_FILES_DOCUMENT_ROOT"):
        monkeypatch.delenv(k, raising=False)
    assert local_file_url("/data/media/a b.mp4", "/data") == "/data/local-files/?d=media/a%20b.mp4"
    assert local_file_url("/data/media/a.mp4", "/elsewhere") == "/data/local-files/?d=/data/media/a.mp4"
    monkeypatch.setenv("LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT", "/data/media")
    assert local_file_url("/data/media/a.mp4") == "/data/local-files/?d=a.mp4"
    assert local_file_url(None) == ""
    d = tmp_path / "vid"
    d.mkdir()
    (d / "v.mp4").write_bytes(b"")
    assert video_file(str(d)) == str(d / "v.mp4") and video_file(str(d / "v.mp4")) == str(d / "v.mp4")
