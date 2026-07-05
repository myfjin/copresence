"""copresence CLI — link, notice, discover, warm, demo over an events.jsonl.

Events file: one JSON object per line: {"timestamp": ISO-8601, "speaker": str,
"content": str}. Layers live under --root (default ./copresence_layers).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .core import Store, ref
from .recall import discover_deep, discover_regular, hash_embedder, warm


def _events(p: str) -> list[dict]:
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="copresence", description=__doc__)
    ap.add_argument("cmd", choices=["link", "notice", "discover", "warm", "demo"])
    ap.add_argument("--events", default="events.jsonl")
    ap.add_argument("--root", default="copresence_layers")
    ap.add_argument("--member", default="member")
    ap.add_argument("--note", default="")
    ap.add_argument("--ref", default="last")
    ap.add_argument("--gap", type=int, default=7)
    a = ap.parse_args(argv)

    if a.cmd == "demo":
        from .demo import run
        run()
        return
    store = Store(a.root)
    ev = _events(a.events)
    if a.cmd == "link":
        print(json.dumps(store.link(ev)))
    elif a.cmd == "notice":
        r = ref(ev[-1]) if a.ref == "last" else a.ref
        row = store.notice(r, a.member, a.note)
        print(f"noticed {row['from']} by {a.member} ({row['link_id']})")
    elif a.cmd == "discover":
        X = hash_embedder([e["content"] for e in ev])
        print("== regular roads (themes alive across days) ==")
        for r in discover_regular(ev, X):
            print(f"  {r['days_alive']}d alive · {r['n_events']} events · “{r['exemplar'][:70]}”")
        print(f"== deep candidates (kin across ≥{a.gap}d, never cross-referenced) ==")
        for d in discover_deep(ev, X, gap_days=a.gap):
            print(f"  sim {d['sim']} across {d['gap_days']}d")
            print(f"    THEN “{d['then']['excerpt'][:70]}”\n    NOW  “{d['now']['excerpt'][:70]}”")
        print("(candidates, not claims — whether one HITS is the member's call)")
    elif a.cmd == "warm":
        X = hash_embedder([e["content"] for e in ev])
        tail = " ".join(e["content"][:400] for e in ev[-3:])
        v = hash_embedder([tail])[0]
        for w in warm(ev, X, v):
            mark = " ⚡" if w["should_interrupt"] else ""
            print(f"  heat {w['heat']} · {w['age_days']}d dormant{mark} · “{w['excerpt'][:70]}”")


if __name__ == "__main__":
    main()
