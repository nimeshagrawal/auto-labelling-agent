"""Run this agent on its own: python -m agents.main "request"   |   python -m agents.main --thread <id>"""
from agents.main import build
from common.cli import run

run(build)
