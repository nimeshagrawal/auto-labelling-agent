"""Run this agent on its own: python -m agents.labeling "label outputs/x.csv"   |   python -m agents.labeling --thread <id>"""
from agents.labeling import build
from common.cli import run

run(build)
