"""Offline: fake LLM + fake search, run to the review pause, resume, check the CSV."""
import csv

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from agents.yt_scraper import agent as yt


class FakeLLM:
    def with_structured_output(self, schema):
        self.schema = schema
        return self

    def invoke(self, prompt):
        if self.schema is yt.Plan:
            return yt.Plan(concept="shaving_face", definition="razor on face", hard_negatives=["beard trimmer"],
                           queries=["man shaving", "straight razor shave"], exclude_terms=["review"], target_count=4)
        if self.schema is yt.MoreQueries:
            return yt.MoreQueries(queries=["man shaving", "extra query"])  # one repeat: must be dropped
        ids = [line.split("id=")[1].split(" |")[0] for line in prompt.splitlines() if line.startswith("- id=")]
        return yt.Screen(verdicts=[yt.Verdict(video_id=i, relevant=not i.endswith("3"), confidence=0.9,
                                              reason="title says shaving") for i in ids])


def fake_search(q, limit):
    if q == "extra query":
        return []
    vids = ["v1", "v2", "v3"] if q == "man shaving" else ["v2", "v4"]  # v2 found by both queries
    return [{"video_id": v, "url": f"https://youtu.be/{v}", "title": f"{q} {v}", "description": "", "channel": "c",
             "channel_id": "c", "duration_s": 60, "view_count": 1, "query": q} for v in vids]


def test_scraper_review_flow(tmp_path, monkeypatch):
    monkeypatch.setattr(yt, "get_llm", FakeLLM)
    monkeypatch.setattr(yt.tools, "search_youtube", fake_search)
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path))
    app = yt.build(checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "t1"}}

    out = app.invoke({"messages": [{"role": "user", "content": "find 4 videos of men shaving"}]}, cfg)
    pause = out["__interrupt__"][0].value
    assert pause["review_configs"][0]["allowed_decisions"] == ["approve", "edit", "reject"]
    assert "Found **3** likely relevant of 4" in out["messages"][-1].content  # deduped, v3 screened out

    edit = {"type": "edit", "edited_action": {"name": "approve_csv", "args": {"remove_ids": "v4", "add_ids": "v3"}}}
    out = app.invoke(Command(resume={"decisions": [edit]}), cfg)
    rows = {r["video_id"]: r["review_status"] for r in csv.DictReader(open(out["csv_path"]))}
    assert rows == {"v1": "approved", "v2": "approved", "v4": "removed", "v3": "approved"}
    assert out["messages"][-1].content.startswith("Approved 3 videos")


def test_reject_restarts_with_feedback(tmp_path, monkeypatch):
    prompts = []

    class RecordingLLM(FakeLLM):
        def invoke(self, prompt):
            prompts.append(prompt)
            return super().invoke(prompt)

    monkeypatch.setattr(yt, "get_llm", RecordingLLM)
    monkeypatch.setattr(yt.tools, "search_youtube", fake_search)
    monkeypatch.setattr(yt, "MAX_ROUNDS", 2)
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path))
    app = yt.build(checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "t2"}}
    app.invoke({"messages": [{"role": "user", "content": "find 4 videos of men shaving"}]}, cfg)

    # round 1 rejected with feedback -> round 2 plans and screens with it, and never re-shows rejected videos
    out = app.invoke(Command(resume={"decisions": [{"type": "reject", "message": "no product reviews"}]}), cfg)
    assert out["__interrupt__"] and out["round"] == 2
    round2 = prompts[prompts.index(next(p for p in prompts if "REJECTED" in p)):]  # from round 2's plan on
    assert len(round2) == 3 and all("no product reviews" in p for p in round2)  # plan, screen, expand
    assert {r["video_id"] for r in out["candidates"]} == {"v3"}  # v1, v2, v4 were rejected; only v3 is new

    # round 2 rejected too -> MAX_ROUNDS reached, stop
    out = app.invoke(Command(resume={"decisions": [{"type": "reject", "message": "still bad"}]}), cfg)
    assert "__interrupt__" not in out
    assert out["messages"][-1].content.startswith("Rejected after 2 rounds")
    assert len(list(tmp_path.glob("*.csv"))) >= 1


def test_prefilter_rules():
    v = lambda i, title, dur=60: {"video_id": i, "title": title, "duration_s": dur, "hits": 1}
    state = {"plan": {"exclude_terms": ["review", "ad"]},
             "candidates": [v("a", "Morning shave routine"), v("b", "Gillette Fusion REVIEW"), v("c", "Shave in 10s", 10),
                            v("d", "Morning Shave Routine!"), v("e", "Shaving my head and beard"),  # 'ad' inside 'head': kept
                            v("f", "Shave ad 2024")]}
    out = {r["video_id"]: r.get("reason", "kept") for r in yt.prefilter(state)["candidates"]}
    assert out == {"a": "kept", "b": "filtered: title has 'review'", "c": "filtered: length 10 s outside 20-1200 s",
                   "d": "filtered: duplicate title", "e": "kept", "f": "filtered: title has 'ad'"}


def test_max_duration_from_request():
    assert yt.max_duration("find 3 short videos (under 3 minutes) of men shaving") == 180
    assert yt.max_duration("videos less than 90 seconds") == 90
    assert yt.max_duration("at most 2 min each") == 120
    assert yt.max_duration("find 20 videos of men shaving their face") == yt.MAX_DURATION_S
    assert yt.max_duration("under 5 s") == yt.MIN_DURATION_S and yt.max_duration("under 60 minutes") == yt.MAX_DURATION_S
    state = {"plan": {"exclude_terms": [], "max_duration_s": 180},
             "candidates": [{"video_id": "a", "title": "Shave one", "duration_s": 150, "hits": 1},
                            {"video_id": "b", "title": "Shave two", "duration_s": 600, "hits": 1}]}
    out = {r["video_id"]: r.get("reason", "kept") for r in yt.prefilter(state)["candidates"]}
    assert out == {"a": "kept", "b": "filtered: length 600 s outside 20-180 s"}


def test_brand_and_men_only_filters():
    from agents.yt_scraper import filters
    v = lambda channel, title, desc="": {"channel": channel, "title": title, "description": desc}
    assert filters.reject_reason(v("Gillette India", "How to shave")) == "brand channel 'Gillette'"
    assert filters.reject_reason(v("Cremo Company", "Straight razor shave")) == "brand channel 'Cremo'"
    assert filters.reject_reason(v("Acme Razor Company", "Shave")) == "brand channel 'Company'"
    assert filters.reject_reason(v("Sahil Barber", "Clean shave for men")) is None
    assert filters.reject_reason(v("alessya", "MY SHAVING ROUTINE | full body")) == "not men only: 'full body'"
    assert filters.reject_reason(v("x", "Shaving tips", "for women and men")) == "not men only: 'women'"
    assert filters.reject_reason(v("x", "Shaving my beard", "I show her how")) is None  # 'her' only counts in titles


def test_duplicates_across_passes_and_reject_with_no_rows():
    v = lambda i, title, **kw: {"video_id": i, "title": title, "duration_s": 60, "hits": 1, **kw}
    state = {"plan": {"exclude_terms": []},  # pass 1 already decided "a"; pass 2 found a re-upload of it
             "candidates": [v("a", "Morning shave", relevant=True, confidence=0.9, reason="x"), v("b", "Morning Shave!")]}
    assert yt.prefilter(state)["candidates"][1]["reason"] == "filtered: duplicate title"
    # a rejected round with an empty CSV still re-plans (there is no row to carry review_status)
    assert yt._after_review({"candidates": [], "feedback": ["more please"], "round": 1}) == "plan_queries"
    assert yt._after_review({"candidates": [], "round": 1}) == yt.END
