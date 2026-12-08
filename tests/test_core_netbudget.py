"""Bandwidth budget: refuse before downloading (per run and per day) and record every byte."""
from __future__ import annotations

import pytest

from autolabel.netbudget import BudgetExceeded, NetBudget

GB, MB = 2**30, 2**20


def test_estimate_and_plan(ctx):
    nb = NetBudget(ctx.store, "r", ctx.cfg)
    assert nb.estimate_video(60) == int(1.8 * MB)                 # measured 1.8 MB per minute of 360p
    assert nb.estimate_video(0) == nb.estimate_video(1) > 0       # never free
    plan = nb.plan([600, 1200])
    assert (plan["videos"], plan["cap_gb"], plan["fits"]) == (2, 2.0, True)
    assert plan["minutes"] == pytest.approx(30) and plan["est_gb"] == pytest.approx(30 * 1.8 / 1024, rel=1e-3)
    assert not nb.plan([3600] * 20)["fits"]                       # 20 h of video ~ 2.1 GB > 2 GB


def test_reserve_over_cap_raises_before_any_download(ctx):
    nb = NetBudget(ctx.store, "r", ctx.cfg)
    with pytest.raises(BudgetExceeded, match="--approve-gb"):
        nb.reserve(int(2.1 * GB), "big video")
    assert nb.reserved == 0 and ctx.store.net_bytes() == 0


def test_reservations_accumulate(ctx):
    nb = NetBudget(ctx.store, "r", ctx.cfg)
    nb.reserve(GB, "a")
    with pytest.raises(BudgetExceeded):
        nb.reserve(int(1.1 * GB), "b")                            # 1 + 1.1 GB > 2 GB, nothing downloaded yet
    nb.reserve(int(0.9 * GB), "c")
    assert nb.reserved == GB + int(0.9 * GB)


def test_record_releases_the_reservation_and_writes_the_ledger(ctx):
    nb = NetBudget(ctx.store, "r", ctx.cfg)
    nb.reserve(100 * MB, "v1")
    nb.record("v1", "video", 80 * MB, reserved=100 * MB)
    assert (nb.reserved, nb.used, ctx.store.net_bytes(run_id="r")) == (0, 80 * MB, 80 * MB)
    assert ctx.store.q("SELECT run_id, video_id, kind, bytes FROM net_ledger") == [
        {"run_id": "r", "video_id": "v1", "kind": "video", "bytes": 80 * MB}]


def test_bytes_already_used_count_against_the_run_cap(ctx):
    nb = NetBudget(ctx.store, "r", ctx.cfg)
    nb.record("v1", "video", int(1.5 * GB))
    with pytest.raises(BudgetExceeded, match="this run's cap"):
        nb.reserve(int(0.6 * GB), "v2")


def test_daily_cap_counts_other_runs(ctx):
    for i in range(5):    # five earlier runs today, 0.9 GB each: 4.5 of the 5 GB day are gone
        ctx.store.add_net(f"old{i}", None, "video", int(0.9 * GB))
    nb = NetBudget(ctx.store, "new", ctx.cfg)
    nb.reserve(int(0.4 * GB), "fits")
    with pytest.raises(BudgetExceeded, match="daily cap"):
        nb.reserve(int(0.2 * GB), "too much for today")


def test_bytes_older_than_a_day_do_not_count(ctx):
    ctx.store.add_net("old", None, "video", int(4.9 * GB))
    with ctx.store.tx() as db:
        db.execute("UPDATE net_ledger SET ts = ts - 25 * 3600")
    NetBudget(ctx.store, "new", ctx.cfg).reserve(int(1.5 * GB), "ok")


def test_approved_gb_raises_the_run_and_day_caps(ctx):
    nb = NetBudget(ctx.store, "r", ctx.cfg, approved_gb=8)
    assert (nb.cap, nb.day_cap) == (8 * GB, 8 * GB)
    nb.reserve(int(6 * GB), "explicitly approved")
    assert NetBudget(ctx.store, "r2", ctx.cfg, approved_gb=1).day_cap == 5 * GB   # approval never lowers the day cap
