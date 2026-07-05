"""copresence.recall — the embedder-facing half: discover, warm, probe.

An EMBEDDER is any callable: list[str] -> sequence of same-length numeric vectors.
Pure-stdlib fallback included (a hashing bag-of-words — honest toy: fine for demos
and tests, replace with a real model for real corpora):

    from copresence.recall import hash_embedder            # zero deps
    from copresence.recall import st_embedder              # pip install copresence[embeddings]
"""
from __future__ import annotations

import hashlib
import math
import re
from datetime import datetime, timezone

from .core import Store, ref, _ts

DEEP_GAP_DAYS = 7
DEEP_SIM = 0.60
DEEP_SIM_CAP = 0.97    # above this = a repeat, not a chain
WARM_INTERRUPT = 0.50


def hash_embedder(texts: list[str], dim: int = 256) -> list[list[float]]:
    """Deterministic hashing bag-of-words. A TOY: no semantics beyond shared words.
    Exists so the package runs with zero dependencies; swap in a real model
    (st_embedder or your own) for anything beyond demos."""
    out = []
    for t in texts:
        v = [0.0] * dim
        for w in re.findall(r"[a-z0-9]+", t.lower()):
            v[int(hashlib.sha1(w.encode()).hexdigest(), 16) % dim] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        out.append([x / n for x in v])
    return out


def st_embedder(model: str = "sentence-transformers/all-MiniLM-L6-v2"):
    """Factory for a real embedder (requires the [embeddings] extra)."""
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(model)

    def embed(texts: list[str]):
        return m.encode(texts, normalize_embeddings=True)
    return embed


def _dot(a, b) -> float:
    return float(sum(x * y for x, y in zip(a, b)))


def discover_regular(events, X, top: int = 12) -> list[dict]:
    """Day-to-day roads: greedy centroid-free clustering by nearest-neighbor
    chaining (stdlib-friendly); themes alive across many distinct days."""
    n = len(events)
    assigned = [-1] * n
    clusters = []
    for i in range(n):
        if assigned[i] >= 0:
            continue
        members = [i]
        assigned[i] = len(clusters)
        for j in range(i + 1, n):
            if assigned[j] < 0 and _dot(X[i], X[j]) >= 0.5:
                assigned[j] = len(clusters)
                members.append(j)
        clusters.append(members)
    out = []
    for members in clusters:
        days = sorted({events[i]["timestamp"][:10] for i in members})
        if len(days) < 2:
            continue
        out.append({"days_alive": len(days), "first": days[0], "last": days[-1],
                    "n_events": len(members),
                    "exemplar": events[members[0]]["content"][:160]})
    out.sort(key=lambda r: -r["days_alive"])
    return out[:top]


def discover_deep(events, X, top: int = 10, gap_days: int = DEEP_GAP_DAYS) -> list[dict]:
    """Dormant chains: strong kinship across a long gap, never cross-referenced,
    below the identity cap. CANDIDATES — whether one HITS is the member's call.
    Same-speaker near-identity pairs are echo-shaped; the cap catches most, the
    member's judgment catches the rest."""
    ts = [_ts(e["timestamp"]) for e in events]
    cands = []
    for i in range(len(events)):
        for j in range(i + 1, len(events)):
            gap = (ts[j] - ts[i]).days
            if gap < gap_days:
                continue
            s = _dot(X[i], X[j])
            if s < DEEP_SIM or s > DEEP_SIM_CAP:
                continue
            if events[i]["timestamp"][:10] in events[j]["content"]:
                continue
            cands.append((s, gap, i, j))
    cands.sort(key=lambda c: -c[0])
    picked, used = [], set()
    for s, gap, i, j in cands:
        if i in used or j in used:
            continue
        used |= {i, j}
        picked.append({"sim": round(s, 3), "gap_days": gap,
                       "then": {"ts": events[i]["timestamp"], "excerpt": events[i]["content"][:200]},
                       "now": {"ts": events[j]["timestamp"], "excerpt": events[j]["content"][:200]}})
        if len(picked) >= top:
            break
    return picked


def warm(events, X, context_vec, half_life_d: float = 14.0, top: int = 6) -> list[dict]:
    """Which DORMANT moments are heating up under the current context? Heat =
    kinship-to-now × dormancy. `should_interrupt` is an attention boundary — the
    caller decides whether to speak. Context should be the record's TAIL, not a
    query: continuity anchors in time (a law we paid for)."""
    now = datetime.now(timezone.utc)
    out = []
    for i, e in enumerate(events):
        age_d = max(0, (now - _ts(e["timestamp"])).days)
        dormancy = 1 - (0.5 ** (age_d / half_life_d))
        heat = _dot(X[i], context_vec) * dormancy
        if heat > 0.15:
            out.append({"ref": ref(e), "heat": round(heat, 3), "age_days": age_d,
                        "should_interrupt": heat >= WARM_INTERRUPT,
                        "excerpt": e["content"][:120]})
    out.sort(key=lambda r: -r["heat"])
    return out[:top]


def probe(store: Store, events, X, embedder, query: str, target_ref: str,
          member: str = "member", hops: int = 2) -> dict:
    """THE run-gate: can a PERIPHERAL cue-bundle rebuild a context that content
    similarity missed? Direct recall ranks the target; the friend-mode takes the
    era's co-present LOW-similarity neighbors (the black t-shirts) and cascades
    from them only."""
    refs = [ref(e) for e in events]
    idx = {r: i for i, r in enumerate(refs)}
    v = embedder([query])[0]
    sims = [_dot(x, v) for x in X]
    order = sorted(range(len(events)), key=lambda i: -sims[i])
    rank = next((k for k, i in enumerate(order, 1) if refs[i] == target_ref), None)
    adj = store.graph(member)
    cues = []
    for i in order[:3]:
        for t, _w, _k in adj.get(refs[i], ()):
            j = idx.get(t)
            if j is not None and sims[j] < 0.30 and t != target_ref:
                cues.append(t)
    cues = list(dict.fromkeys(cues))[:8]
    activated = store.cascade(set(cues), adj, hops)
    return {"direct_rank": rank, "n_events": len(events), "cues": len(cues),
            "activated": len(activated), "hit": target_ref in activated}
