from ninapro_cv_lab.protocol.collector import GuidedProtocol, ProtocolConfig


def test_quick_profile_ids(quick):
    assert {g.key: g.id for g in quick.gestures} == {
        "rest": 0, "open_hand": 5, "fist": 6, "wrist_flexion": 13, "wrist_extension": 14, "tip_pinch": 32}


def test_full_profile_sizes(library):
    sizes = {k: len(library.get(k).gestures) for k in library.keys()}
    assert sizes["exercise_a"] == 13 and sizes["exercise_b"] == 18 and sizes["exercise_c"] == 24
    assert sizes["db2_bc"] == 41 and sizes["db1_abc"] == 53
    assert [g.id for g in library.get("db1_abc").gestures] == list(range(53))


def test_protocol_labels_trim_transitions(quick):
    config = ProtocolConfig(repetitions=2, cue_s=1, hold_s=2, rest_s=2, countdown_s=1, trim_s=0.5)
    protocol = GuidedProtocol(quick, config)
    assert protocol.label_at(0.5).gesture_id == -1              # countdown
    assert protocol.label_at(2.2).gesture_id == -1              # hold onset
    assert protocol.label_at(3.0).gesture_id == quick.gestures[1].id
    assert protocol.label_at(5.0).gesture_id == 0               # rest
    assert protocol.label_at(protocol.total_s + 1).gesture_id == -1
    assert max(s.repetition for s in protocol.steps) == 2
