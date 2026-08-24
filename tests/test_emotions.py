from app.mind.emotions import BASELINE, Pad, appraise


def test_decay_pulls_toward_baseline():
    hot = Pad(0.9, 0.9, 0.9)
    cooled = hot.decay_toward(BASELINE)
    assert cooled.pleasure < hot.pleasure
    assert abs(cooled.arousal - BASELINE.arousal) < abs(hot.arousal - BASELINE.arousal)


def test_decay_many_ticks_converges_near_baseline():
    s = Pad(-1.0, 1.0, -1.0)
    for _ in range(200):
        s = s.decay_toward(BASELINE)
    assert abs(s.pleasure - BASELINE.pleasure) < 0.01
    assert abs(s.arousal - BASELINE.arousal) < 0.01


def test_impulse_clamped():
    s = Pad(0.95, 0.0, 0.0)
    s = s.add_impulse(0.5, 0.0, 0.0)
    assert s.pleasure == 1.0
    s = Pad(-0.95, 0.0, 0.0)
    s = s.add_impulse(-0.5, 0.0, 0.0)
    assert s.pleasure == -1.0


def test_mood_labels_quadrants():
    assert Pad(0.8, 0.8, 0.5).mood_label() == "elated"
    assert Pad(0.3, 0.3, -0.1).mood_label() == "thrilled but uneasy"
    assert Pad(0.4, -0.4, 0.0).mood_label() == "serene"
    assert Pad(-0.5, 0.5, 0.5).mood_label() == "angry"
    assert Pad(-0.5, 0.5, -0.1).mood_label() == "anxious"
    assert Pad(-0.4, -0.4, 0.0).mood_label() == "dejected"
    assert Pad(0.0, 0.5, 0.0).mood_label() == "alert"


def test_appraise_known_and_unknown_events():
    s = Pad.neutral()
    out = appraise(s, ["ate", "nonexistent_event"])
    assert out.pleasure > 0
    assert appraise(s, []).to_dict() == s.to_dict()
