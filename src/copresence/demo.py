"""The reproducible demo: a small life, a cold recall, the black t-shirt law.

A synthetic three-day corpus where a peripheral detail (a red kettle) co-occurs
with real content (lighthouse work) in SEPARATE moments of the same scenes —
so similarity alone cannot bridge cue → content. Then the probe: direct recall
ranks the target poorly; six peripheral cues + a two-hop cascade rebuild it.

Run:  python -m copresence.cli demo     (or: copresence demo)
"""
from __future__ import annotations

import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .core import Store, ref
from .recall import hash_embedder, probe

T0 = datetime(2026, 1, 5, 10, 0, tzinfo=timezone.utc)

DAYS = [
    (1, [("keeper", "Today I'm building the lighthouse dataset - labeling foghorn audio clips."),
         ("helper", "Understood - foghorn clips, labeling pass one."),
         ("keeper", "Listen to that - my red kettle has been whistling this whole time."),
         ("helper", "I hear it. Back to the clips."),
         ("keeper", "Rule for the lighthouse work: keep only clips longer than four seconds.")]),
    (3, [("keeper", "Different job today: migrating the beehive logs to the new format."),
         ("helper", "Beehive logs, new format - on it."),
         ("keeper", "The neighbor's drill keeps buzzing through the wall."),
         ("helper", "Noted the drill. Migration continues."),
         ("keeper", "Beehive rule: hive identifiers stay stable across the migration.")]),
    (8, [("keeper", "Back to the lighthouse dataset. Decision: detection threshold is 0.42."),
         ("helper", "Threshold 0.42 recorded for the detector."),
         ("keeper", "The red kettle is whistling again - same as on the first day.")]),
    # filler days so the similarity slice can't cover the record by luck
    (4, [("keeper", t) for t in (
        "Repotted the tomato seedlings; the south bed drains badly.",
        "Invoice pile again; the printer jammed twice on the tax forms.",
        "Long walk at noon; the heron was back at the pond.",
        "Reorganized the pantry shelves; found expired jars of lentils.",
        "The gutter on the east side needs clearing before the storm.")]),
    (5, [("keeper", t) for t in (
        "Market day: tomatoes, rye bread, a bag of walnuts.",
        "Fixed the squeaky hinge on the workshop door.",
        "The neighbor's cat slept on the woodpile all afternoon.",
        "Drafted a letter and kept only the second half.",
        "Watched the storm roll in from the porch.")]),
]


def corpus() -> list[dict]:
    events = []
    for day, lines in sorted(DAYS):
        for m, (speaker, content) in enumerate(lines):
            ts = (T0 + timedelta(days=day - 1, minutes=m * 10)).isoformat(timespec="seconds")
            events.append({"timestamp": ts, "speaker": speaker, "content": content})
    return events


def run() -> dict:
    events = corpus()
    with tempfile.TemporaryDirectory() as td:
        store = Store(Path(td) / "layers")
        counts = store.link(events)
        # target: the day-1 lighthouse opener. cue: the red kettle (peripheral).
        target = ref(events[0])
        X = hash_embedder([e["content"] for e in events])
        r = probe(store, events, X, hash_embedder,
                  query="the red kettle whistling", target_ref=target)
        print(f"corpus: {len(events)} events across {len(DAYS)} days · links: {counts}")
        print(f"direct recall rank of target for the kettle-cue query: "
              f"{r['direct_rank']}/{r['n_events']}")
        print(f"cascade from {r['cues']} peripheral cues activated {r['activated']} moments"
              f" → target {'REBUILT ✓' if r['hit'] else 'NOT reached ✗'}")
        print("(the kettle never resembles the lighthouse — it was simply THERE)")
        return r


if __name__ == "__main__":
    run()
