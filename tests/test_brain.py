from app.mind.brain import AgentEngine
from app.mind.llm import MockLLM
from app.mind.memory import LocalMemory
from app.world.adapter import WorldAdapter


def make_engine(tmp_path):
    return AgentEngine(LocalMemory(str(tmp_path / "s.db")), MockLLM(), WorldAdapter(None))


def test_first_tick_moves_agent(tmp_path):
    engine = make_engine(tmp_path)
    result = engine.tick()
    assert result["tick"] == 1
    # initial needs are healthy, so the agent should roam; RL engages on tick 1
    assert result["rl"]["n_updates"] >= 1


def test_agent_wanders_over_ticks(tmp_path):
    engine = make_engine(tmp_path)
    start = engine.state()["position"]
    moved = False
    for _ in range(20):
        r = engine.tick()
        if r["position"] != start:
            moved = True
            break
    assert moved


def test_eat_blocked_outside_farm_zone(tmp_path):
    engine = make_engine(tmp_path)
    core = engine._core()
    core["pos"] = [520.0, 480.0]
    core["hunger"] = 0.9
    outcomes = engine._execute_action(core, {"type": "eat"})
    assert outcomes == ["blocked"]
    assert core["hunger"] == 0.9


def test_eat_works_in_farm_zone_and_sates(tmp_path):
    engine = make_engine(tmp_path)
    core = engine._core()
    core["pos"] = [80.0, 500.0]
    core["hunger"] = 0.9
    core["latches"]["hungry"] = True
    outcomes = engine._execute_action(core, {"type": "eat"})
    assert "ate" in outcomes and "sated" in outcomes
    assert core["hunger"] < 0.35


def test_daytime_rest_recovers_partial_energy(tmp_path):
    engine = make_engine(tmp_path)
    core = engine._core()
    core["energy"] = 0.05
    outcomes = engine._execute_action(core, {"type": "rest"})
    assert outcomes == ["rested"]
    assert core["energy"] == 0.55


def test_night_sleep_fully_restores_energy(tmp_path):
    engine = make_engine(tmp_path)
    core = engine._core()
    core["clock_sec"] = 21 * 3600  # 21:00 → night
    core["clock_days"] = 0
    core["energy"] = 0.05
    outcomes = engine._execute_action(core, {"type": "sleep"})
    assert outcomes == ["slept"]
    assert core["energy"] == 1.0


def test_go_to_arrives_at_landmark(tmp_path):
    engine = make_engine(tmp_path)
    core = engine._core()
    core["pos"] = [460.0, 550.0]
    outcomes = engine._execute_action(core, {"type": "go_to", "target": "hospital"})
    assert outcomes == ["arrived_landmark"]


def test_chat_positive_sentiment_lifts_social(tmp_path):
    engine = make_engine(tmp_path)
    before = engine.state()["needs"]["social"]
    result = engine.chat("you are a good friend")
    assert result["sentiment_events"] == ["kind_words"]
    assert result["reply"]
    after = engine.state()["needs"]["social"]
    assert after > before


def test_memories_recorded_across_ticks(tmp_path):
    engine = make_engine(tmp_path)
    engine.tick()
    engine.tick()
    mems = engine.store.recent_events(10)
    assert len([m for m in mems if m.get("kind") == "episode"]) == 2


def test_reset_restores_defaults(tmp_path):
    engine = make_engine(tmp_path)
    engine.tick()
    engine.reset()
    state = engine.state()
    assert state["tick"] == 0
    assert engine.store.recent_events(10) == []
