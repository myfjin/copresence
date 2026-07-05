"""copresence.core — link moments by co-presence (what was THERE),
not just similarity (what it RESEMBLES).

Pure stdlib. The mechanics:

  EVENTS   a list of {"timestamp": ISO-8601, "speaker": str, "content": str}
  LAYERS   per-member link files under a root dir:
             <root>/<member>/links.jsonl        AUTHORED — appended, never rebuilt
             <root>/<member>/auto_links.jsonl   DERIVED — rebuilt by the linker
             <root>/_structural/                fact-derived co-presence (shared)
  LINKER   co-presence at three scales: adjacency (the scene), day-hubs ("that day"
           is itself a memory node), era-hubs (the week). Weights carry PRESENCE
           (gravity moments outweigh incidental co-occurrence) and DECAY at read
           time (dormancy, never death).
  CASCADE  spreading activation with RESURRECTION: touching a dormant link
           re-animates its whole scene, not just the node.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

# ── tunables (documented defaults; override via Store kwargs) ───────────────────
ADJ_MIN = 45           # minutes: adjacency = the scene
HALF_LIFE_D = 14       # days: effective link weight halves per half-life unused
DORMANT_FLOOR = 0.05   # links fade to dormancy, never to zero
RESURRECT_T = 0.15     # touching a link this weak re-animates its scene
CASCADE_HOPS = 2

# gravity: markers of moments that MATTER (generic defaults — pass your own)
GRAVITY = ("this matters", "important", "remember this", "decision",
           "never forget", "sealed", "i was wrong")


def _ts(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def _day(e: dict) -> str:
    return e["timestamp"][:10]


def ref(e: dict) -> str:
    """Stable reference for an event: ev:<timestamp>:<speaker>."""
    return f"ev:{e['timestamp']}:{e.get('speaker', '?')}"


class Store:
    """A copresence layer store rooted at a directory. Sovereignty by construction:
    every member's layer is a separate file; authored rows are never rebuilt."""

    def __init__(self, root: str | Path, adj_min: int = ADJ_MIN,
                 half_life_d: float = HALF_LIFE_D, gravity: tuple = GRAVITY,
                 registers: dict[str, tuple] | None = None):
        self.root = Path(root)
        self.adj_min = adj_min
        self.half_life_d = half_life_d
        self.gravity = tuple(g.lower() for g in gravity)
        # registers: OPTIONAL per-member mood heuristics {register: (markers,)}.
        # Experimental — off by default; mood links are openly subjective.
        self.registers = registers or {}

    # ── files ────────────────────────────────────────────────────────────────
    def layer_file(self, member: str, auto: bool = False) -> Path:
        d = self.root / member
        d.mkdir(parents=True, exist_ok=True)
        return d / ("auto_links.jsonl" if auto else "links.jsonl")

    @staticmethod
    def _load(p: Path) -> list[dict]:
        if not p.exists():
            return []
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

    def _mk(self, member, kind, fr, to, weight, texture="", authored="linker", note=""):
        return {"link_id": hashlib.sha1(f"{member}|{kind}|{fr}|{to}".encode()).hexdigest()[:12],
                "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "member": member, "kind": kind, "from": fr, "to": to,
                "weight": round(float(weight), 3), "texture": texture,
                "authored_by": authored, "note": note}

    # ── presence & decay ─────────────────────────────────────────────────────
    def _notice_refs(self) -> set:
        refs = set()
        if self.root.exists():
            for p in self.root.glob("*/links.jsonl"):
                for l in self._load(p):
                    if l.get("kind") == "notice":
                        refs.add(l["from"])
        return refs

    def presence(self, e: dict, notice_refs: set) -> float:
        """0.5 incidental · +0.3 gravity marker · +0.2 notice-marked · cap 1.0"""
        p, low = 0.5, e["content"].lower()
        if any(g in low for g in self.gravity):
            p += 0.3
        if ref(e) in notice_refs:
            p += 0.2
        return min(1.0, p)

    def decayed(self, w: float, r: str, now: datetime | None = None) -> float:
        """Read-time decay toward the dormant floor. Hubs (day:/era:) don't decay —
        they are places, not moments."""
        if not r.startswith("ev:"):
            return w
        try:
            age_d = ((now or datetime.now(timezone.utc))
                     - _ts(r.split(":", 1)[1].rsplit(":", 1)[0])).days
        except ValueError:
            return w
        return max(DORMANT_FLOOR, w * (0.5 ** (age_d / self.half_life_d)))

    # ── the linker (derived layers, rebuilt each run) ────────────────────────
    def link(self, events: list[dict]) -> dict:
        nrefs = self._notice_refs()
        srows = []
        for a, b in zip(events, events[1:]):
            gap_min = (_ts(b["timestamp"]) - _ts(a["timestamp"])).total_seconds() / 60
            if 0 <= gap_min <= self.adj_min:
                base = max(0.3, 1 - gap_min / self.adj_min)
                pres = (self.presence(a, nrefs) + self.presence(b, nrefs)) / 2
                srows.append(self._mk("_structural", "co-presence", ref(a), ref(b), base * pres))
        for e in events:
            srows.append(self._mk("_structural", "day", f"day:{_day(e)}", ref(e),
                                  0.4 * self.presence(e, nrefs)))
        for d in sorted({_day(e) for e in events}):
            y, w, _ = datetime.fromisoformat(d).isocalendar()
            srows.append(self._mk("_structural", "era", f"era:{y}-W{w:02d}", f"day:{d}", 0.3))
        self.layer_file("_structural", auto=True).write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in srows), encoding="utf-8")
        out = {"structural": len(srows)}
        # optional mood roads (experimental, per-member registers)
        for member, regs in self.registers.items():
            by = defaultdict(list)
            for e in events:
                best, hits = "", 0
                low = e["content"].lower()
                for k, sigs in regs.items():
                    h = sum(1 for s in sigs if s.lower() in low)
                    if h > hits:
                        best, hits = k, h
                if best:
                    by[best].append(e)
            arows = []
            for reg, evs in by.items():
                for a, b in zip(evs, evs[1:]):
                    if (_ts(b["timestamp"]) - _ts(a["timestamp"])).total_seconds() >= 12 * 3600:
                        arows.append(self._mk(member, "mood", ref(a), ref(b), 0.5, texture=reg))
            self.layer_file(member, auto=True).write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in arows), encoding="utf-8")
            out[f"{member}_mood"] = len(arows)
        return out

    # ── authored rows (never rebuilt) ────────────────────────────────────────
    def notice(self, r: str, member: str, note: str = "") -> dict:
        """'This moment should be noticed' — an authored mark, a fact whose content
        is subjective."""
        row = self._mk(member, "notice", r, r, 1.0, authored="notice", note=note)
        with self.layer_file(member).open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row

    def add_link(self, member, kind, fr, to, weight=1.0, texture="", note="") -> dict:
        row = self._mk(member, kind, fr, to, weight, texture=texture, authored="member", note=note)
        with self.layer_file(member).open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row

    # ── graph + cascade ──────────────────────────────────────────────────────
    def graph(self, member: str) -> dict:
        adj = defaultdict(list)
        for src in ("_structural", member):
            for auto in (False, True):
                for l in self._load(self.layer_file(src, auto=auto)):
                    adj[l["from"]].append((l["to"], l["weight"], l["kind"]))
                    adj[l["to"]].append((l["from"], l["weight"], l["kind"]))
        return adj

    def cascade(self, seeds: set, adj: dict, hops: int = CASCADE_HOPS) -> set:
        """Spreading activation, hop-bounded. RESURRECTION: reaching a moment
        through a dormant link re-animates its whole scene (its day-hub spokes)."""
        now = datetime.now(timezone.utc)
        seen, frontier = set(seeds), list(seeds)
        for _ in range(hops):
            nxt = []
            for r in frontier:
                for t, w, _k in adj.get(r, ()):
                    if t in seen:
                        continue
                    seen.add(t)
                    nxt.append(t)
                    if t.startswith("ev:") and self.decayed(w, t, now) <= RESURRECT_T:
                        for d in (x for x, _w2, k2 in adj.get(t, ()) if k2 == "day"):
                            for spoke, _w3, _k3 in adj.get(d, ()):
                                if spoke not in seen:
                                    seen.add(spoke)
                                    nxt.append(spoke)
            frontier = nxt
        return seen

    def resonance(self) -> dict:
        """Which moments live in which members' layers: all-three / two / private
        wealth. The field, not a verdict — private wealth is never forced shared."""
        members = [d.name for d in self.root.iterdir()
                   if d.is_dir() and d.name != "_structural"] if self.root.exists() else []
        holds = defaultdict(set)
        for m in members:
            for auto in (False, True):
                for l in self._load(self.layer_file(m, auto=auto)):
                    for r in (l["from"], l["to"]):
                        if not r.startswith(("day:", "era:")):
                            holds[r].add(m)
        field = {"members": members, "shared_by_all": [], "shared_by_two": [], "private_wealth": []}
        for r, ms in holds.items():
            key = ("shared_by_all" if len(ms) >= 3 else
                   "shared_by_two" if len(ms) == 2 else "private_wealth")
            field[key].append({"ref": r, "held_by": sorted(ms)})
        field["counts"] = {k: len(field[k]) for k in
                           ("shared_by_all", "shared_by_two", "private_wealth")}
        return field
