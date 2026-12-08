"""Approved sample downloads stay bounded and accounted for on success, oversized responses and STOP."""
import io

import pytest

from autolabel.netbudget import BudgetExceeded, NetBudget
from autolabel.resources import Stopped, request_stop
from autolabel.sourcing import http_file


@pytest.fixture
def fetch(ctx, monkeypatch):
    rid = ctx.store.new_run(ctx.concept, "samples")
    budget = NetBudget(ctx.store, rid, ctx.cfg)
    ctx.cfg["network"]["rate_limit"] = "1G"

    def run(data=b"abcd", length=4, stop=False, limit=10):
        class Response(io.BytesIO):
            headers = {} if length is None else {"Content-Length": str(length)}

            def read(self, size):
                if stop:
                    request_stop(ctx.paths)
                return super().read(size)

        monkeypatch.setattr(http_file, "urlopen", lambda *a, **k: Response(data))
        path = ctx.paths.media / "sample.webm"
        return http_file.download_file(ctx, "https://example.test/sample", path, limit, budget)

    return run, budget


def test_download_atomic_and_ledger_recorded(ctx, fetch):
    run, budget = fetch
    assert run() == 4 and budget.used == 4 and budget.reserved == 0
    assert (ctx.paths.media / "sample.webm").read_bytes() == b"abcd"


@pytest.mark.parametrize("data,length", [(b"abc", 4), (b"", None), (b"a" * 15, 15), (b"a" * 15, None)])
def test_failed_download_never_becomes_a_file_and_partial_bytes_count(ctx, fetch, data, length):
    run, budget = fetch
    with pytest.raises(ValueError):
        run(data, length)
    assert not (ctx.paths.media / "sample.webm").exists()
    assert not (ctx.paths.media / "sample.webm.part").exists()
    assert budget.reserved == 0
    assert budget.used == (0 if length == 15 else min(len(data), 11))


def test_stop_interrupts_and_budget_rejects_before_connecting(ctx, fetch, monkeypatch):
    run, budget = fetch
    budget.cap = 1
    monkeypatch.setattr(http_file, "urlopen", lambda *a, **k: pytest.fail("must not connect"))
    with pytest.raises(BudgetExceeded):
        http_file.download_file(ctx, "https://example.test/file", ctx.paths.media / "x", 4, budget)
    budget.cap = 100
    with pytest.raises(Stopped):
        run(stop=True)
    assert budget.reserved == 0 and not (ctx.paths.media / "sample.webm").exists()
