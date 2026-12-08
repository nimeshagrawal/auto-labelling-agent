"""YouTube scraper agent: request -> search plan -> YouTube search -> rule filter -> LLM text screen -> visual check
-> CSV -> review.

    plan_queries (LLM) -> search -> prefilter -> screen (LLM) -> visual_check (VLM) --enough?--> write_csv -> review
                            ^                                    |  too few: screen the rows skipped     (person)
                            +------ expand_queries (LLM) <-------+  earlier, else search with new queries
                                                                          reject -> plan_queries (with feedback)
visual_check (agents/yt_scraper/visual.py) drops text-relevant videos whose YouTube thumbnails show no hands-on frame
(talking heads, ads, product shots, animation, close-ups without hands); SCRAPER_VISUAL=0 turns it off.
"""
import csv
import math
import os
import re
from datetime import datetime
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt
from pydantic import BaseModel, Field, field_validator

from agents.yt_scraper import filters, tools, visual
from common.llm import get_llm
from common.messages import last_human_text, review_answer, review_request

NAME = "yt_scraper"
DESCRIPTION = ("Finds YouTube videos for a request (e.g. 'find 50 videos of men shaving their face'), screens them "
               "by title and description, then checks their YouTube thumbnails for hands-on footage, and has a person "
               "review the list. Returns the path of the reviewed CSV.")

SCREEN_BATCH = 10  # small enough for an 8k context on small local models
SCREEN_STOP = 1.5  # stop screening once relevant >= 1.5x target (the LLM screen is the slow step)
MAX_SEARCH_PASSES = 2  # too few relevant after screening -> one more search with new queries before review
REVIEW_PREVIEW = 30
MAX_ROUNDS = int(os.getenv("SCRAPER_MAX_ROUNDS", "3"))  # reject -> re-plan with feedback, at most this many rounds
# Fixed, not LLM-planned: a small model picked 600 s and dropped good 10-12 min tutorials.
MIN_DURATION_S, MAX_DURATION_S = 20, 1200
OVERSAMPLE = 2.5  # search ~2.5x the target: the trial saw ~59% of search hits relevant by title
# channel_id: the labelling engine groups videos by channel so one uploader never spans train and test.
COLUMNS = ["video_id", "url", "title", "channel", "channel_id", "duration_s", "view_count", "query", "hits",
           "relevant", "confidence", "reason", "visual_score", "visual_frames", "review_status", "description"]

PLAN_PROMPT = """You plan a YouTube search to collect videos for a computer-vision dataset.
The videos must SHOW the action on screen, clearly and for a good part of the video.

Request: {request}
{feedback}
Write the plan:
1. concept: short snake_case name.
2. definition: one sentence of what must be VISIBLE on screen (who, doing what, with what).
3. hard_negatives: 3-6 look-alike situations that do NOT count.
4. queries: 6-8 YouTube searches that real uploaders' titles would match. Mix these kinds:
   - plain action words people put in titles ("shaving my face", "full shave", "clean shave")
   - routine / tutorial / point-of-view wording ("morning shave routine", "how to shave", "shave with me")
   - tool- or setting-specific wording from the request (brand, razor type, barber shop)
   - 1-2 non-English searches if the action is common worldwide (e.g. Hindi, Spanish, Arabic)
   Keep each query 2-6 words. Do not put words like "review", "best", "top", "unboxing" in queries.
5. exclude_terms: 3-8 lowercase title words that can only mean the video is NOT real footage of the action
   (e.g. review, unboxing, haul, commercial, prank), plus anything the request or feedback rules out.
   Never generic words that good tutorials use too (best, how, guide, tips, vs, routine, shave).
6. target_count: number of videos wanted (50 if not stated)."""

SCREEN_PROMPT = """Decide for each video, from its text only, whether it most likely SHOWS the concept on screen.
Request: {request}
Concept: {concept}
Must be visible: {definition}
Not relevant (hard negatives): {hard_negatives}
Rules:
- relevant=true only if the title/description suggest the action is actually performed on camera
  (tutorial, routine, demonstration, real footage).
- relevant=false for: product reviews, unboxings, ads or brand commercials, comparisons, talk/podcasts,
  news, compilations of memes, reactions, and anything that breaks the request's conditions.
- Only MEN: relevant=false if the person shaving is likely a woman (female name in title or channel,
  women's grooming, legs / body shaving).
- relevant=false if the channel is a brand or company (razor or grooming brands, shops, sponsors).
- Affiliate or sponsor links and product names in a creator's description do NOT make it an ad;
  judge mainly by the title.
- confidence: 0 to 1, how sure you are. reason: under 15 words, name the deciding clue.
{feedback}
Return one verdict per id.
{listing}"""


class Plan(BaseModel):
    concept: str = Field(description="short snake_case name, e.g. shaving_face")
    definition: str = Field(description="one sentence: what must be visible on screen")
    hard_negatives: list[str] = Field(description="look-alike situations that do NOT count")
    queries: list[str] = Field(description="6 to 8 varied YouTube search queries, 2-6 words each")
    exclude_terms: list[str] = Field(default_factory=list, description="lowercase title words that mark unwanted videos")
    target_count: int = Field(default=50, description="number of relevant videos wanted")


class MoreQueries(BaseModel):
    queries: list[str] = Field(description="3 to 5 NEW YouTube search queries, different from the ones already used")


class Verdict(BaseModel):
    video_id: str
    relevant: bool = Field(description="likely shows the concept on screen")
    confidence: float = Field(description="0 to 1")
    reason: str = Field(description="under 15 words")

    @field_validator("confidence")
    @classmethod
    def _to_unit(cls, v: float) -> float:  # small models often answer 95 meaning 95%
        return min(max(v / 100 if v > 1 else v, 0.0), 1.0)


class Screen(BaseModel):
    verdicts: list[Verdict]


class State(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    plan: dict
    candidates: list[dict]
    csv_path: str
    feedback: list[str]      # reviewer's reject messages, oldest first; steers the next round
    exclude_ids: list[str]   # videos a reviewer already rejected; never shown again
    round: int               # review rounds (reject -> new round)
    search_pass: int         # search passes within this round
    used_queries: list[str]


def plan_queries(state: State):
    request = last_human_text(state["messages"])
    plan = get_llm().with_structured_output(Plan).invoke(PLAN_PROMPT.format(
        request=request,
        feedback=_feedback_block(state, "The reviewer REJECTED earlier results for these reasons. Change the "
                                        "definition, queries and exclude_terms so new results avoid them"),
    )).model_dump()
    plan["queries"] = _dedupe(plan["queries"])
    plan["exclude_terms"] = _dedupe([t.lower() for t in plan["exclude_terms"]])
    if n := re.search(r"\b(\d{1,4})\s+(?:\w+\s+){0,2}(?:videos?|clips?)\b", request):  # small models drop the count
        plan["target_count"] = int(n.group(1))
    if plan["target_count"] < 1:  # a model answering 0 would make screen() stop before screening anything
        plan["target_count"] = 50
    plan["max_duration_s"] = max_duration(request)
    rnd = state.get("round", 0) + 1
    head = f"Round {rnd}, using your feedback. " if rnd > 1 else ""
    return {"plan": plan, "round": rnd, "search_pass": 0, "used_queries": [], "candidates": [],
            "messages": [AIMessage(
                f"{head}Concept **{plan['concept']}**: {plan['definition']}\n\n"
                f"Searching: {'; '.join(plan['queries'])}\n\n"
                f"Skipping titles with: {', '.join(plan['exclude_terms']) or '-'}; "
                f"length {MIN_DURATION_S}-{plan['max_duration_s']} s")]}


def max_duration(request: str) -> int:
    """Longest video in seconds: "under 3 minutes", "less than 90 seconds", "at most 2 min" in the request, else
    MAX_DURATION_S (never above it). The model plans no length, so it is read from the request text."""
    m = re.search(r"\b(?:under|below|less than|shorter than|at most|max(?:imum)?|up to)\s+(\d+(?:\.\d+)?)\s*"
                  r"(min(?:ute)?s?|m|sec(?:ond)?s?|s)\b", request, re.IGNORECASE)
    if not m:
        return MAX_DURATION_S
    secs = float(m.group(1)) * (1 if m.group(2).lower().startswith("s") else 60)
    return int(min(MAX_DURATION_S, max(MIN_DURATION_S, secs)))


def _dedupe(items: list[str]) -> list[str]:
    seen, out = set(), []
    for x in (i.strip() for i in items):
        if x and x.lower() not in seen:
            seen.add(x.lower())
            out.append(x)
    return out


def _feedback_block(state: State, intro: str) -> str:
    fb = [f for f in state.get("feedback", []) if f]
    return f"{intro}:\n" + "\n".join(f"- {f}" for f in fb) + "\n" if fb else ""


def search(state: State):
    """Run this pass's queries; merge into the round's candidates. hits = how many queries found the video."""
    plan, used = state["plan"], state.get("used_queries", [])
    queries = [q for q in plan["queries"] if q.lower() not in {u.lower() for u in used}]
    per_query = min(50, max(10, math.ceil(plan["target_count"] * OVERSAMPLE / max(len(queries), 1))))
    rows = {r["video_id"]: r for r in state.get("candidates", [])}
    excluded = set(state.get("exclude_ids", []))
    for q in queries:
        for v in tools.search_youtube(q, per_query):
            if v["video_id"] in excluded:
                continue
            if v["video_id"] in rows:
                rows[v["video_id"]]["hits"] += 1
            else:
                rows[v["video_id"]] = {**v, "hits": 1}
    return {"candidates": list(rows.values()), "used_queries": used + queries,
            "search_pass": state.get("search_pass", 0) + 1}


def prefilter(state: State):
    """Cheap rules before the slow LLM screen: unwanted title words, length, duplicates, brand channels, men only."""
    plan, seen_titles, out = state["plan"], set(), []
    lo, hi = MIN_DURATION_S, plan.get("max_duration_s") or MAX_DURATION_S
    for r in state["candidates"]:
        title = r["title"].lower()
        norm = re.sub(r"[^a-z0-9]+", " ", title).strip()
        if "relevant" in r:  # already decided in an earlier pass; its title still counts for duplicates
            seen_titles.add(norm)
            out.append(r)
            continue
        term = next((t for t in plan.get("exclude_terms", []) if re.search(rf"(?<!\w){re.escape(t)}(?!\w)", title)), None)
        why = (f"title has '{term}'" if term
               else f"length {r['duration_s']} s outside {lo}-{hi} s" if r["duration_s"] and not lo <= r["duration_s"] <= hi
               else "duplicate title" if norm in seen_titles
               else filters.reject_reason(r))  # brand channels, not men only
        seen_titles.add(norm)
        out.append({**r, "relevant": False, "confidence": 0.0, "reason": f"filtered: {why}"} if why else r)
    return {"candidates": out}


def screen(state: State):
    """LLM text screen on undecided videos, most-found first; stops once there are enough relevant ones."""
    plan = state["plan"]
    decided = [r for r in state["candidates"] if "relevant" in r]
    todo = sorted((dict(r) for r in state["candidates"] if "relevant" not in r),
                  key=lambda r: (-r["hits"], -(r["view_count"] or 0)))
    llm = get_llm().with_structured_output(Screen)
    enough = math.ceil(plan["target_count"] * SCREEN_STOP)
    n_rel = sum(r["relevant"] for r in decided)
    for i in range(0, len(todo), SCREEN_BATCH):
        batch = todo[i:i + SCREEN_BATCH]
        if n_rel >= enough:
            for v in batch:
                v.update(relevant=False, confidence=0.0, reason="not screened: enough found")
            continue
        listing = "\n".join(
            f"- id={v['video_id']} | title={v['title']} | channel={v['channel']} | "
            f"duration_s={v['duration_s']} | description={v['description'][:300]}" for v in batch)
        result = llm.invoke(SCREEN_PROMPT.format(
            request=last_human_text(state["messages"]), concept=plan["concept"], definition=plan["definition"],
            hard_negatives=", ".join(plan["hard_negatives"]), listing=listing,
            feedback=_feedback_block(state, "Reviewer feedback on earlier results (follow it strictly)")))
        verdicts = {x.video_id: x for x in result.verdicts}
        for v in batch:
            x = verdicts.get(v["video_id"])
            v.update(relevant=bool(x and x.relevant), confidence=round(x.confidence, 2) if x else 0.0,
                     reason=x.reason if x else "not screened: model skipped it")
            n_rel += v["relevant"]
    rows = [{**r, "review_status": "pending"} for r in decided + todo]
    rows.sort(key=lambda r: (not r["relevant"], -r["confidence"], -r["hits"]))
    return {"candidates": rows}


def visual_check(state: State):
    """Visual check of the text-relevant videos (visual.py). When it leaves too few, the rows the text screen skipped
    once it had enough ("not screened: enough found") go back to undecided, so _enough sends them to screen."""
    if not visual.enabled():
        return {}
    rows, st = visual.screen([dict(r) for r in state["candidates"]], state["plan"]["definition"])
    if not (st["checked"] or st["unchecked"]):
        return {}
    if sum(bool(r["relevant"]) for r in rows) < state["plan"]["target_count"]:
        for r in rows:
            if r.get("reason") == "not screened: enough found":
                for k in ("relevant", "confidence", "reason", "review_status"):
                    r.pop(k, None)
    rows.sort(key=lambda r: (not r.get("relevant", False), -r.get("confidence", 0.0), -r["hits"]))
    msg = (f"Visual check: {st['dropped']} of {st['checked']} text-relevant videos show no hands-on frame in their "
           f"YouTube thumbnails (talking, ads, product shots, animation, close-ups) and were dropped")
    if st["unchecked"]:
        msg += (f"; {st['unchecked']} could not be checked ({st['error'] or 'the model answered no letter'}) and keep "
                "their text verdict")
    return {"candidates": rows, "messages": [AIMessage(msg + ".")]}


def _enough(state: State) -> str:
    rows = state["candidates"]
    if sum(bool(r.get("relevant")) for r in rows) >= state["plan"]["target_count"]:
        return "write_csv"
    if any("relevant" not in r for r in rows):   # skipped by the text screen before the visual check dropped some
        return "screen"
    return "expand_queries" if state["search_pass"] < MAX_SEARCH_PASSES else "write_csv"


def expand_queries(state: State):
    """Too few relevant videos: ask for new queries, learning from which ones worked."""
    plan, rows = state["plan"], state["candidates"]
    yield_by_q = {q: sum(r["relevant"] for r in rows if r["query"] == q) for q in state["used_queries"]}
    more = get_llm().with_structured_output(MoreQueries).invoke(
        f"We are collecting YouTube videos that show: {plan['definition']}\n"
        f"Request: {last_human_text(state['messages'])}\n"
        f"Found {sum(r['relevant'] for r in rows)} relevant so far, need {plan['target_count']}.\n"
        "Queries already used (relevant videos found):\n"
        + "\n".join(f"- {q} ({n})" for q, n in yield_by_q.items())
        + "\n" + _feedback_block(state, "Reviewer feedback (respect it)")
        + "Write 3-5 NEW queries, 2-6 words each, similar in style to the ones that found the most. "
          "No 'review', 'best', 'top' or 'unboxing'.")
    new = [q for q in _dedupe(more.queries) if q.lower() not in {u.lower() for u in state["used_queries"]}]
    return {"plan": {**plan, "queries": new}, "messages": [AIMessage(
        f"Only {sum(r['relevant'] for r in rows)} of {plan['target_count']} so far; searching more: {'; '.join(new)}")]}


def _write(path: str, rows: list[dict]):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def write_csv(state: State):
    out_dir = os.getenv("OUTPUT_DIR", "outputs")
    os.makedirs(out_dir, exist_ok=True)
    slug = re.sub(r"[^a-z0-9_]+", "_", state["plan"]["concept"].lower()).strip("_") or "concept"
    path = os.path.join(out_dir, f"{slug}_{datetime.now():%Y%m%d-%H%M%S}.csv")
    _write(path, state["candidates"])
    rel = [r for r in state["candidates"] if r["relevant"]]
    table = "\n".join(f"| `{r['video_id']}` | [{r['title'][:60]}]({r['url']}) | {r['confidence']:.2f} | "
                      f"{r.get('visual_score', '')} | {r['reason']} |" for r in rel[:30])
    return {"csv_path": path, "messages": [AIMessage(
        f"Found **{len(rel)}** likely relevant of {len(state['candidates'])} videos "
        f"(target {state['plan']['target_count']}). CSV: `{path}`\n\n"
        f"| id | title | conf | visual | reason |\n|---|---|---|---|---|\n{table}\n\n"
        "Review: approve, edit (remove_ids / add_ids, comma-separated) or reject.")]}


def _ids(v) -> set[str]:
    return {i for i in re.split(r"[\s,]+", v) if i} if isinstance(v, str) else set(v or [])


def review(state: State):
    rows = state["candidates"]
    rel = [r for r in rows if r["relevant"]]
    others = [r for r in rows if not r["relevant"]]
    line = lambda r: f"- `{r['video_id']}` [{r['title'][:70]}]({r['url']}) · {r['confidence']:.2f} · {r['reason']}"
    description = (  # the review card shows this, so the reviewer sees the list right where they decide
        f"**{len(rel)} likely relevant** (target {state['plan']['target_count']}). CSV: `{state['csv_path']}`\n\n"
        + "\n".join(line(r) for r in rel[:REVIEW_PREVIEW])
        + (f"\n\n**Screened out** (add back with add_ids):\n" + "\n".join(line(r) for r in others[:10]) if others else "")
        + "\n\nApprove keeps the relevant ones. Edit: remove_ids / add_ids, comma-separated. "
          "Reject with a message (e.g. 'no product reviews or ads') to search again using that feedback.")
    kind, args, message = review_answer(
        interrupt(review_request("approve_csv", description, {"remove_ids": "", "add_ids": ""})))
    remove, add = _ids(args.get("remove_ids")), _ids(args.get("add_ids"))
    for r in rows:
        if kind == "reject":
            r["review_status"] = "rejected"
        elif r["video_id"] in remove:
            r["review_status"] = "removed"
        elif r["relevant"] or r["video_id"] in add:
            r["review_status"] = "approved"
        else:
            r["review_status"] = "not_relevant"
    _write(state["csv_path"], rows)  # every round's CSV is kept as a record
    if kind == "reject":
        update = {"candidates": rows, "feedback": state.get("feedback", []) + [message],
                  "exclude_ids": state.get("exclude_ids", []) + [r["video_id"] for r in rel]}
        if state.get("round", 1) >= MAX_ROUNDS:
            return {**update, "messages": [AIMessage(
                f"Rejected after {MAX_ROUNDS} rounds; stopping. Last CSV: {state['csv_path']}")]}
        note = f' Feedback: "{message}".' if message else ""
        return {**update, "messages": [AIMessage(f"Rejected.{note} Searching again with that feedback.")]}
    approved = sum(r["review_status"] == "approved" for r in rows)
    return {"candidates": rows, "messages": [AIMessage(f"Approved {approved} videos. Reviewed CSV: {state['csv_path']}")]}


def _after_review(state: State) -> str:
    # One feedback entry per rejected round (also when the CSV was empty, so there is no row to read it from).
    rejected = len(state.get("feedback", [])) >= state.get("round", 1)
    return "plan_queries" if rejected and state.get("round", 1) < MAX_ROUNDS else END


def build(checkpointer=None):
    g = StateGraph(State)
    for node in (plan_queries, search, prefilter, screen, visual_check, expand_queries, write_csv, review):
        g.add_node(node)
    g.add_edge(START, "plan_queries")
    g.add_edge("plan_queries", "search")
    g.add_edge("search", "prefilter")
    g.add_edge("prefilter", "screen")
    g.add_edge("screen", "visual_check")
    g.add_conditional_edges("visual_check", _enough, ["screen", "expand_queries", "write_csv"])
    g.add_edge("expand_queries", "search")
    g.add_edge("write_csv", "review")
    g.add_conditional_edges("review", _after_review, ["plan_queries", END])
    return g.compile(checkpointer=checkpointer, name=NAME)


graph = build()  # for langgraph.json; the server adds persistence
