#!/usr/bin/env python3
"""Build the offline Reviewer Dashboard: one self-contained HTML page from episode logs, a log folder, a replay
packet or benchmark results (any twin, including MCP / EDMORE / TEM-view logs).

    python scripts/build_review_dashboard.py <input...> -o review.html [--title T] [--resimulate] [--max-episodes N]

See ``mic_agent.review_dashboard`` for the inputs, the page and its hygiene rules. Exit 0 when the page was written,
2 for a missing input or a bad option.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from mic_agent.review_dashboard import main  # noqa: E402

if __name__ == '__main__':
    raise SystemExit(main())
