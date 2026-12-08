import pytest


@pytest.fixture(autouse=True)
def _no_visual_check(monkeypatch):
    """Agent tests stay offline: the scraper's visual check (YouTube thumbnails + a VLM) is off unless a test turns
    it on with fakes (agents/yt_scraper/tests/test_visual.py)."""
    monkeypatch.setenv("SCRAPER_VISUAL", "0")
