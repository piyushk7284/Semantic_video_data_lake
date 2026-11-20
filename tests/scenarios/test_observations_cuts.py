from vitasense.scenarios.observations import Det, split_at_cuts


def _d(t):
    return Det(t=t, cls="person", conf=0.9, box=[0.2, 0.1, 0.8, 1.0], tid=7)


def test_split_at_cuts_gives_unique_ids_per_shot():
    tr = {7: [_d(t) for t in (1.0, 2.0, 5.0, 6.0, 9.0)], 0: [_d(3.0)]}
    out = split_at_cuts(tr, [4.0, 8.0])
    assert sorted(out) == [0, 7, 100007, 200007]
    assert [d.t for d in out[7]] == [1.0, 2.0] and [d.t for d in out[100007]] == [5.0, 6.0] and [d.t for d in out[200007]] == [9.0]
    assert split_at_cuts(tr, []) is tr
