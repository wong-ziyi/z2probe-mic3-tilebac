"""Pre-run development check for a new adapter study (bench/g_preflight.md).

    python scripts/g_preflight.py check card.json        # exit 0 pass, 1 fail, 2 malformed or unsafe card
    python scripts/g_preflight.py check -                # card on stdin
    python scripts/g_preflight.py example positive|negative   # print an example card
    python scripts/g_preflight.py g-menu [--budget N]    # reachability of the actual Roadmap G menu

Only public or synthetic cards are accepted. The card is read as JSON text and validated strictly. Nothing it names
is opened, nothing is sent anywhere and no model is called.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from mic_agent import g_preflight as gp  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('check', help='check a card (a JSON file, or - for stdin)')
    c.add_argument('card')
    e = sub.add_parser('example', help='print an example card')
    e.add_argument('kind', choices=('positive', 'negative'))
    g = sub.add_parser('g-menu', help='reachability of the actual Roadmap G menu at its frozen order and budget')
    g.add_argument('--budget', type=int, default=None)
    a = ap.parse_args(argv)
    if a.cmd == 'example':
        print(json.dumps(gp.example_card(a.kind), indent=1))
        return 0
    if a.cmd == 'g-menu':
        se = gp.g_menu_search(budget=a.budget)
        try:
            rep = {s['name']: gp.reachability(s, se['menu'], se['budget'], se['families']) for s in se['strategies']}
        except gp.CardError as exc:
            print(json.dumps(dict(status='invalid', error=str(exc))))
            return 2
        for r in rep.values():
            r['never'] = sorted(set(se['menu']) - set(r['possible']))
        print(json.dumps(dict(budget=se['budget'], menu=se['menu'], reachability=rep), indent=1))
        return 0
    try:
        text = sys.stdin.read() if a.card == '-' else Path(a.card).read_text(encoding='utf-8')
        out = gp.check_card(gp.load_card(text))
    except (gp.CardError, OSError, UnicodeDecodeError) as exc:
        print(json.dumps(dict(status='invalid', error=str(exc))))
        return 2
    print(json.dumps(out, indent=1))
    return 0 if out['status'] == 'pass' else 1


if __name__ == '__main__':
    sys.exit(main())
