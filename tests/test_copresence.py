"""Port of the organ's proven selftest checks (10/10 on the private twin,
2026-07-05) plus the demo run-gate."""
import json
from datetime import datetime, timezone

from copresence import Store, ref, hash_embedder, probe
from copresence.core import DORMANT_FLOOR
from copresence import demo

T0 = datetime(2026, 7, 1, 10, 0, tzinfo=timezone.utc)


def ev(day, minutes, speaker, content, month=7):
    return {"timestamp": T0.replace(month=month, day=day, hour=10 + minutes // 60,
                                    minute=minutes % 60).isoformat(timespec="seconds"),
            "speaker": speaker, "content": content * 12}


def make_events():
    a0 = ev(1, 0, "operator", "old spring moment about the shore signal ", month=4)
    a1 = ev(1, 10, "claude", "another old spring moment same scene ", month=4)
    return [a0, a1,
            ev(1, 0, "operator", "we made the decision tonight and sealed it "),   # gravity
            ev(1, 10, "claude", "black t-shirt detail: ring on the finger "),   # peripheral
            ev(1, 500, "steward", "same day much later scoreboard talk "),      # day-scale
            ev(3, 0, "claude", "different day building talk "),                 # other day
            ev(3, 10, "claude", "plain follow-up chatter about nothing ")]      # plain pair


def test_linker_scales_and_presence(tmp_path):
    events = make_events()
    store = Store(tmp_path / "layers")
    n = store.link(events)
    assert n["structural"] == 3 + 7 + 3          # adjacency + day-hubs + era-hubs
    rows = store._load(store.layer_file("_structural", auto=True))
    w = {(r["from"], r["to"]): r["weight"] for r in rows if r["kind"] == "co-presence"}
    gravity_pair = w[(ref(events[2]), ref(events[3]))]
    plain_pair = w[(ref(events[5]), ref(events[6]))]
    assert gravity_pair > plain_pair             # presence weighting


def test_decay_dormancy_never_death(tmp_path):
    store = Store(tmp_path / "layers")
    events = make_events()
    now = T0.replace(day=5)                      # fixed, so the test does not age
    assert store.decayed(1.0, ref(events[0]), now) == DORMANT_FLOOR   # old → floor
    assert store.decayed(1.0, ref(events[2]), now) > 0.5              # fresh → alive
    assert store.decayed(0.4, "day:2026-07-01", now) == 0.4           # hubs don't decay


def test_cascade_day_boundary_and_resurrection(tmp_path):
    events = make_events()
    store = Store(tmp_path / "layers")
    store.link(events)
    store.add_link("claude", "deep", ref(events[3]), ref(events[0]), 1.0)
    adj = store.graph("claude")
    reached = store.cascade({ref(events[3])}, adj, hops=2)
    assert ref(events[2]) in reached             # peripheral → target (the scene)
    assert ref(events[4]) in reached             # day-scale via the hub
    assert ref(events[5]) not in reached         # other DAY not pulled
    assert ref(events[0]) in reached and ref(events[1]) in reached  # RESURRECTION: whole scene


def test_notice_and_sovereign_layers(tmp_path):
    events = make_events()
    store = Store(tmp_path / "layers")
    store.link(events)
    row = store.notice(ref(events[2]), "claude", "test")
    assert row["link_id"]
    assert store.layer_file("claude").exists()
    assert store.layer_file("_structural", auto=True).exists()
    field = store.resonance()
    assert field["counts"]["private_wealth"] >= 1
    assert "discordance" not in field            # deliberately not computed


def test_demo_probe_rebuilds_missed_target(capsys):
    r = demo.run()
    assert r["hit"] is True                      # cascade rebuilds the target
    assert r["direct_rank"] > 5                  # …which similarity ranked poorly


def test_events_roundtrip_jsonl(tmp_path):
    events = make_events()
    p = tmp_path / "events.jsonl"
    p.write_text("".join(json.dumps(e) + "\n" for e in events))
    back = [json.loads(l) for l in p.read_text().splitlines()]
    assert back == events
