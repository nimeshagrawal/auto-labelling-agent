"""GT JSONL interchange: validation, idempotent import, replace semantics, export round trip and stats."""
from __future__ import annotations

import json

import pytest

from autolabel.gt import GTFormatError, export_gt_jsonl, gt_stats, import_gt_jsonl, read_gt_jsonl

C = "shaving_face"


def write(path, rows):
    path.write_text("".join((r if isinstance(r, str) else json.dumps(r)) + "\n" for r in rows))
    return path


def video(vid, duration, **kw):
    return {"kind": "video", "video_id": vid, "duration": duration, **kw}


def segment(vid, t0, t1, label, **kw):
    return {"kind": "segment", "video_id": vid, "t0": t0, "t1": t1, "label": label, **kw}


ROWS = [
    video("v1", 16.0, channel_id="ch1", title="Shave one", annotator="alice"),
    segment("v1", 4.0, 12.0, "shaving_face"),
    segment("v1", 12.0, 16.0, "applying_lather"),
    "# comments and blank lines are ignored",
    "",
    video("v2", 8.0, channel_id="ch2"),                              # fully background, default annotator
    segment("v3", 0.0, 4.0, "unsure", annotator="bob"),               # a segment may precede its video line
    video("v3", 12.0, channel_id="ch1", annotator="carol"),
]


def other_engine(tmp_path, monkeypatch, name="other"):
    from autolabel.context import Ctx

    monkeypatch.setenv("AUTOLABEL_DATA", str(tmp_path / name))
    return Ctx.load(C)


def snapshot(st) -> tuple:
    segs = st.q("SELECT video_id, t0, t1, label, annotator, source FROM gt_segments ORDER BY video_id, t0, label")
    cov = st.q("SELECT video_id, t0, t1, annotator, source FROM gt_coverage ORDER BY video_id, t0")
    vids = {v: {k: st.get_video(v)[k] for k in ("title", "channel_id", "duration", "path", "uri")}
            for v in st.gt_videos(C)}
    return segs, cov, vids


# ---- import ---------------------------------------------------------------------------------------------
def test_import_writes_gt_coverage_videos_and_membership(ctx, tmp_path):
    counts = import_gt_jsonl(ctx, write(tmp_path / "gt.jsonl", ROWS))
    assert (counts["videos"], counts["segments"], counts["skipped"], counts["replaced"]) == (3, 3, 0, 0)
    assert counts["labels"] == {"applying_lather": 1, "shaving_face": 1, "unsure": 1}
    st = ctx.store
    assert st.gt_videos(C) == ["v1", "v2", "v3"]
    assert st.gt_window_labels(C, "v1", 4, 4.0) == ["background", "shaving_face", "shaving_face", "applying_lather"]
    assert st.gt_window_labels(C, "v2", 2, 4.0) == ["background", "background"]
    assert st.gt_window_labels(C, "v3", 3, 4.0) == ["unsure", "background", "background"]
    v1 = st.get_video("v1")
    assert (v1["channel_id"], v1["title"], v1["duration"], v1["path"]) == ("ch1", "Shave one", 16.0, None)
    members = {r["video_id"]: (r["origin"], r["status"]) for r in st.concept_videos(C)}
    assert members == {v: ("gt", "discovered") for v in ("v1", "v2", "v3")}
    assert {(r["video_id"], r["annotator"]) for r in st.q("SELECT video_id, annotator FROM gt_coverage")} == {
        ("v1", "alice"), ("v2", "unknown"), ("v3", "carol")}
    assert [s["annotator"] for s in st.gt_segments(C, "v1")] == ["alice", "alice"]       # inherited from the video
    assert [s["annotator"] for s in st.gt_segments(C, "v3")] == ["bob"]                  # its own annotator
    assert st.events(C, "gt_import")[-1]["payload"]["videos"] == 3


def test_import_only_updates_the_video_fields_given(ctx, tmp_path):
    ctx.store.upsert_video("v1", source="youtube", uri="https://y/v1", title="old", meta={"q": 1})
    import_gt_jsonl(ctx, write(tmp_path / "gt.jsonl", [video("v1", 8.0, title="new")]))
    v = ctx.store.get_video("v1")
    assert (v["source"], v["uri"], v["title"], v["duration"], v["meta"]) == ("youtube", "https://y/v1", "new", 8.0,
                                                                          {"q": 1})


def test_local_media_marks_videos_downloaded(ctx, tmp_path):
    media = tmp_path / "v1.mp4"
    media.write_bytes(b"\0")
    ctx.store.add_concept_video(C, "v2", origin="sourced", status="discovered")
    ctx.store.upsert_video("v2", path=str(media))
    rows = [video("v1", 8.0, path=str(media)), video("v2", 8.0), video("v3", 8.0, path=str(tmp_path / "gone.mp4"))]
    counts = import_gt_jsonl(ctx, write(tmp_path / "gt.jsonl", rows))
    members = {r["video_id"]: (r["origin"], r["status"]) for r in ctx.store.concept_videos(C)}
    assert members == {"v1": ("gt", "downloaded"), "v2": ("sourced", "downloaded"), "v3": ("gt", "discovered")}
    assert (counts["downloaded"], counts["kept_origin"]) == (2, 1)


@pytest.mark.parametrize("rows, msg", [
    ([video("v1", 8.0), segment("v1", 0, 4, "shaving")], "label 'shaving' is not one of"),
    ([video("v1", 8.0), segment("v1", 4, 12, "shaving_face")], "after the declared duration"),
    ([segment("v9", 0, 4, "shaving_face")], "no 'video' line"),
    ([video("v1", 8.0), video("v1", 8.0)], "declared twice"),
    ([video("v1", 0)], "duration must be a positive number"),
    ([video("v1", 8.0, chanel_id="typo")], "unknown key(s) on a video line: chanel_id"),
    ([video("v1", 8.0), segment("v1", 4, 4, "shaving_face")], "0 <= t0 < t1"),
    ([video("v1", 8.0), segment("v1", 0, "4", "shaving_face")], "0 <= t0 < t1"),
    ([{"kind": "clip", "video_id": "v1"}], "kind must be"),
    (["{not json"], "invalid JSON"),
    (["[1, 2]"], "expected a JSON object"),
    ([video("v1", 8.0, coverage=[[0, 9]])], "coverage must be"),
    ([video("v1", 8.0, title=7)], "title must be a string"),
])
def test_invalid_files_are_rejected_before_any_write(ctx, tmp_path, rows, msg):
    with pytest.raises(GTFormatError) as e:
        import_gt_jsonl(ctx, write(tmp_path / "bad.jsonl", rows))
    assert msg in str(e.value) and "bad.jsonl:" in str(e.value)
    assert ctx.store.gt_videos(C) == [] and ctx.store.get_video("v1") is None


def test_every_problem_is_reported_at_once(ctx, tmp_path):
    rows = [video("v1", 8.0), segment("v1", 0, 4, "nope"), segment("v1", 0, 40, "shaving_face"), "oops"]
    with pytest.raises(GTFormatError, match="3 problem") as e:
        read_gt_jsonl(write(tmp_path / "bad.jsonl", rows), ctx.spec.labels)
    assert "bad.jsonl:2:" in str(e.value) and "bad.jsonl:3:" in str(e.value) and "bad.jsonl:4:" in str(e.value)


def test_reimport_is_idempotent(ctx, tmp_path):
    f = write(tmp_path / "gt.jsonl", ROWS)
    import_gt_jsonl(ctx, f)
    before = snapshot(ctx.store)
    counts = import_gt_jsonl(ctx, f)
    assert (counts["videos"], counts["skipped"], counts["segments"]) == (0, 3, 0)
    assert snapshot(ctx.store) == before


def test_replace_swaps_the_gt_of_that_source_only(ctx, tmp_path):
    st = ctx.store
    import_gt_jsonl(ctx, write(tmp_path / "a.jsonl", ROWS))
    st.add_gt(C, "v1", [{"t0": 0.0, "t1": 4.0, "label": "holding_razor"}], "qc", "review", coverage=[(0.0, 4.0)])
    new = [video("v1", 16.0, annotator="dave"), segment("v1", 0.0, 16.0, "manikin")]
    counts = import_gt_jsonl(ctx, write(tmp_path / "b.jsonl", new), replace=True)
    assert (counts["videos"], counts["replaced"]) == (1, 1)
    assert st.gt_window_labels(C, "v1", 4, 4.0) == ["manikin"] * 4                      # old GT segments are gone
    assert st.q("SELECT annotator FROM gt_coverage WHERE video_id='v1' AND source='gt'") == [{"annotator": "dave"}]
    assert st.gt_window_labels(C, "v2", 2, 4.0) == ["background"] * 2                   # not in b.jsonl: untouched
    assert [s["label"] for s in st.gt_segments(C, "v1", sources=("review",))] == ["holding_razor"]   # reviews kept
    # without replace the same video is left alone
    assert import_gt_jsonl(ctx, write(tmp_path / "c.jsonl", [video("v1", 16.0)]))["skipped"] == 1
    assert st.gt_window_labels(C, "v1", 4, 4.0) == ["manikin"] * 4


def test_sources_are_independent(ctx, tmp_path):
    f = write(tmp_path / "gt.jsonl", ROWS)
    import_gt_jsonl(ctx, f)
    assert import_gt_jsonl(ctx, f, source="review")["videos"] == 3
    assert ctx.store.gt_videos(C, "review") == ["v1", "v2", "v3"]


# ---- export ---------------------------------------------------------------------------------------------
def test_export_round_trip(ctx, tmp_path, monkeypatch):
    import_gt_jsonl(ctx, write(tmp_path / "gt.jsonl", ROWS))
    ctx.store.upsert_video("v1", duration=17.5, uri="https://y/v1")   # media longer than the annotated part
    out = tmp_path / "export.jsonl"
    assert export_gt_jsonl(ctx, out) == 3
    first = json.loads(out.read_text().splitlines()[0])
    assert first == {"kind": "video", "video_id": "v1", "duration": 17.5, "channel_id": "ch1", "title": "Shave one",
                     "uri": "https://y/v1", "annotator": "alice", "coverage": [[0.0, 16.0]]}
    other = other_engine(tmp_path, monkeypatch)                        # a second engine imports the export
    assert import_gt_jsonl(other, out)["videos"] == 3
    assert snapshot(other.store) == snapshot(ctx.store)
    export_gt_jsonl(other, tmp_path / "again.jsonl")
    assert (tmp_path / "again.jsonl").read_text() == out.read_text()   # export is a fixpoint


def test_export_keeps_partial_coverage(ctx, tmp_path, monkeypatch):
    st = ctx.store
    st.upsert_video("p1", duration=40.0, channel_id="ch9")
    st.add_gt(C, "p1", [{"t0": 8.0, "t1": 12.0, "label": "shaving_face"}], "qc", "review",
              coverage=[(8.0, 12.0), (20.0, 24.0), (24.0, 28.0)])
    out = tmp_path / "review.jsonl"
    assert export_gt_jsonl(ctx, out, source="review") == 1
    first = json.loads(out.read_text().splitlines()[0])
    assert (first["duration"], first["coverage"], first["annotator"]) == (40.0, [[8.0, 12.0], [20.0, 28.0]], "qc")
    other = other_engine(tmp_path, monkeypatch)
    import_gt_jsonl(other, out, source="review")
    want = [None, None, "shaving_face", None, None, "background", "background", None, None, None]
    assert other.store.gt_window_labels(C, "p1", 10, 4.0, sources=("review",)) == want
    assert st.gt_window_labels(C, "p1", 10, 4.0, sources=("review",)) == want


def test_export_of_an_empty_store(ctx, tmp_path):
    out = tmp_path / "empty.jsonl"
    assert export_gt_jsonl(ctx, out) == 0 and out.read_text() == ""


# ---- stats ----------------------------------------------------------------------------------------------
def test_gt_stats(ctx, tmp_path, media):
    media("v1", 3)            # frames for 3 windows: frames win over the 16 s duration (4 windows)
    import_gt_jsonl(ctx, write(tmp_path / "gt.jsonl", ROWS))
    st = gt_stats(ctx)
    assert (st["videos"], st["channels"], st["videos_with_positive"], st["videos_without_channel"]) == (3, 2, 1, 0)
    assert (st["windows"], st["windows_from_frames"], st["windows_from_duration"]) == (3 + 2 + 3, 1, 2)
    wl = st["windows_by_label"]
    assert list(wl)[:len(ctx.spec.labels)] == ctx.spec.labels
    assert (wl["shaving_face"], wl["applying_lather"], wl["unsure"], wl["background"]) == (2, 0, 1, 5)
    assert st["positive_windows"] == 2 and st["positive_minutes"] == pytest.approx(8 / 60, abs=0.01)
    assert st["annotated_minutes"] == pytest.approx(36 / 60, abs=0.01)
    assert gt_stats(ctx, source="review")["videos"] == 0
