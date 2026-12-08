"""The engine service: `python -m autolabel.service` serves autolabel.bridge over HTTP for the agents.

Contract: docs/ENGINE_API.md. app.create_app builds the FastAPI app, jobs.JobQueue runs long work one job at a time.
"""
from __future__ import annotations


def create_app(*args, **kwargs):
    from autolabel.service.app import create_app as _create

    return _create(*args, **kwargs)
