from ssvep_host.speller import SYMBOLS, Dwell, Speller, apply, chunks, next_symbol


def test_tree_reaches_every_symbol_in_three_choices():
    sp = Speller(4)
    assert sp.labels()[3] == "V W X Y Z space del"
    for sym in SYMBOLS:
        sp.stack = [sp.root]
        typed = [sp.choose(sp.option_for(sym)) for _ in range(3)]
        assert typed == [None, None, sym]


def test_back_and_delete_recover_from_mistakes():
    sp = Speller(4)
    sp.choose(0)                         # A-G, but we want Z
    assert sp.option_for("Z") == 3       # -> back
    sp.choose(3)
    assert sp.depth == 0
    text, phrase, n = "HX", "HI", 0      # a wrong letter: delete it first
    while (s := next_symbol(text, phrase)) is not None:
        text = apply(text, sp.choose(sp.option_for(s)))
        n += 1
    assert text == "HI" and n == 6       # del (3 choices) + I (3 choices)


def test_chunks_split_evenly_longest_first():
    assert [len(c) for c in chunks(list("ABCDEFG"), 3)] == [3, 2, 2]
    assert [len(c) for c in chunks(SYMBOLS, 4)] == [7, 7, 7, 7]


def test_dwell_needs_net_agreement():
    d = Dwell(4, 1.0, step=0.25)
    assert [d.update(c) for c in (0, 0, 1, 0, 0)] == [-1, -1, -1, -1, -1]
    assert d.update(0) == 0              # 0.25 * (5 hits - 1 miss) = 1.0 s
    assert all(d.update(c) == -1 for c in (0, 1, 0, 1, 0, 1, -1, 2, 3, 2, 3))
