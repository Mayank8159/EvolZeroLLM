from app.mind.rl import RLPanel, propose_candidates, state_key


def test_state_key_bins_needs():
    key = state_key(zone="civic core", needs={"hunger": 0.9, "energy": 0.9, "social": 0.9}, n_actions=0)
    assert "H:high" in key and "E:high" in key and "S:high" in key
    key2 = state_key(zone="residential sprawl", needs={"hunger": 0.1, "energy": 0.1, "social": 0.1}, n_actions=2)
    assert "H:low" in key2 and "E:low" in key2 and "S:low" in key2


def test_select_returns_a_valid_proposal():
    panel = RLPanel()
    decisions = [{"action": {"type": "go_to", "target": "market"}}, {"action": {"type": "eat"}}]
    chosen = panel.select(decisions, "civic_core|H:low|E:high|S:high|a:0")
    assert chosen["action"]["type"] in {"go_to", "eat", "explore"}


def test_propose_candidates_expands_move():
    decision = {"thought": "wander", "speech": "hi", "action": {"type": "move", "direction": "north"}}
    cands = propose_candidates(decision, None, {})
    kinds = {c["action"]["type"] for c in cands}
    assert kinds >= {"move", "explore", "idle"}
    assert all(c["thought"] == "wander" for c in cands)


def test_step_reward_and_update_learn():
    panel = RLPanel(alpha=0.5, gamma=0.0)
    k = "civic_core|H:high|E:high|S:high|a:0"
    before = panel._q_values(k)["eat"]
    panel.select([{"action": {"type": "eat"}}], k)
    panel.update(k, "eat", 1.5, k)
    after = panel._q_values(k)["eat"]
    assert after > before
    assert panel.n_updates == 1


def test_epsilon_decays():
    panel = RLPanel(epsilon_decay=0.5)
    e = panel.epsilon()
    panel.update("x|H:low|E:low|S:low|a:0", "idle", 0.0, "x|H:low|E:low|S:low|a:0")
    assert panel.epsilon() < e


def test_round_trip_serialization():
    panel = RLPanel()
    panel.select([{"action": {"type": "rest"}}], "k|H:low|E:low|S:low|a:0")
    panel.update("k|H:low|E:low|S:low|a:0", "rest", 0.8, "k|H:low|E:low|S:low|a:0")
    restored = RLPanel.from_dict(panel.to_dict())
    assert restored.n_updates == panel.n_updates
    assert restored.q == panel.q
