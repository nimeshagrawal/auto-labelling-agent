"""Run this agent on its own: python -m agents.yt_scraper "request"   |   python -m agents.yt_scraper --thread <id>"""
from agents.yt_scraper import build
from common.cli import run

run(build)
