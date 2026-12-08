"""`python -m autolabel.service --host 0.0.0.0 --port 9001`: run the engine API (docs/ENGINE_API.md) with uvicorn.

The process is pinned to the configured GPU (resources.pin_process: GPU1) before anything can import torch, as
every engine entry point is; model containers run on GPU1 through the compose project as usual.
"""
from __future__ import annotations

import argparse
import logging
import os


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="autolabel.service", description="engine HTTP API for the agents")
    p.add_argument("--host", default=os.environ.get("AUTOLABEL_HOST", "0.0.0.0"))
    p.add_argument("--port", type=int, default=int(os.environ.get("AUTOLABEL_PORT", "9001")))
    p.add_argument("--log-level", default="info")
    args = p.parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    from autolabel.config import load_runtime
    from autolabel.resources import pin_process

    pin_process(load_runtime())

    import uvicorn

    from autolabel.service.app import create_app

    if not os.environ.get("AUTOLABEL_TOKEN") and args.host not in ("127.0.0.1", "localhost"):
        logging.getLogger(__name__).warning("AUTOLABEL_TOKEN is not set: the API on %s:%d needs no token",
                                            args.host, args.port)
    uvicorn.run(create_app(), host=args.host, port=args.port, log_level=args.log_level)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
