"""Unit tests for sentences.py: terminators, splitting, hallucinations, and window commit."""

from livedub.dub.sentences import (
    RawSegment,
    Sentence,
    Word,
    compute_window_commit,
    filter_hallucinations,
    group_into_sentences,
    is_gibberish_text,
    is_sentence_terminator,
    reconcile_cross_window_boundary,
)


def test_terminator_detection():
    assert is_sentence_terminator("Hello.", "World") is True
    assert is_sentence_terminator("Done!", "Next") is True
    assert is_sentence_terminator("What?", "Yes") is True
    assert is_sentence_terminator("হ্যালো।", "কেমন") is True
    assert is_sentence_terminator("لماذا؟", "نعم") is True
    # Abbreviations should not terminate
    assert is_sentence_terminator("Mr.", "Smith") is False
    assert is_sentence_terminator("Dr.", "House") is False
    assert is_sentence_terminator("e.g.", "Python") is False
    assert is_sentence_terminator("U.S.", "Army") is False
    # Lowercase next word should not terminate on '.'
    assert is_sentence_terminator("end.", "and") is False
    # Decimal / number before digit
    assert is_sentence_terminator("3.", "5") is False
    # Ellipsis terminates
    assert is_sentence_terminator("Wait...", "next") is True


def test_long_sentences_never_split_at_commas_or_mid_sentence():
    # 16s sentence with a comma near the middle must stay ONE complete sentence up to the full stop
    words = [
        Word("This", 0.0, 1.0),
        Word("is", 1.1, 2.0),
        Word("the", 2.1, 3.0),
        Word("first", 3.1, 4.0),
        Word("part,", 4.1, 7.5),
        Word("and", 8.0, 9.0),
        Word("this", 9.1, 10.0),
        Word("is", 10.1, 11.0),
        Word("second", 11.1, 13.0),
        Word("part.", 13.1, 16.0),
    ]
    sents = group_into_sentences(words, max_sentence_seconds=12.0)
    assert len(sents) == 1
    assert sents[0].text == "This is the first part, and this is second part."
    assert sents[0].ends_with_terminator is True

    # 16s sentence with internal pause and NO period before end -> still kept intact, never chopped
    words_no_punct = [
        Word("You", 0.0, 0.5),
        Word("know", 2.0, 2.5),
        Word("we", 2.6, 3.0),
        Word("cover", 3.1, 3.6),
        Word("all", 3.7, 4.2),
        Word("these", 9.0, 10.0),
        Word("tools", 10.1, 11.5),
        Word("inside", 11.6, 13.0),
        Word("this", 13.1, 14.5),
        Word("course.", 14.6, 16.0),
    ]
    sents2 = group_into_sentences(words_no_punct, max_sentence_seconds=12.0)
    assert len(sents2) == 1
    assert sents2[0].ends_with_terminator is True


def test_hallucination_guards():
    segs = [
        RawSegment("Normal speech.", 0.0, 2.0, no_speech_prob=0.1, avg_logprob=-0.2, compression_ratio=1.1),
        # High no_speech_prob WITH confident avg_logprob (-0.32) must be KEPT (30s Whisper chunk quirk)
        RawSegment("Real speech in chunk.", 1.0, 2.0, no_speech_prob=0.67, avg_logprob=-0.32, compression_ratio=1.5),
        # High no_speech_prob WITH poor avg_logprob (-1.1) must be DROPPED
        RawSegment("Ghost", 2.0, 3.0, no_speech_prob=0.8, avg_logprob=-1.1),
        RawSegment("[Music]", 3.0, 4.0),
        RawSegment("♪♪", 4.0, 5.0),
        RawSegment("uh", 5.0, 5.5, avg_logprob=-1.5, words=[Word("uh", 5.0, 5.5)]),
        RawSegment("repetitive", 6.0, 7.0, compression_ratio=2.8),
        RawSegment("Echo.", 7.0, 8.0),
        RawSegment("Echo.", 8.0, 9.0),
        RawSegment("Echo.", 9.0, 10.0),
        RawSegment("Echo.", 10.0, 11.0),  # 4th repetition -> dropped
    ]
    kept = filter_hallucinations(segs)
    texts = [s.text for s in kept]
    assert texts == ["Normal speech.", "Real speech in chunk.", "Echo.", "Echo.", "Echo."]


def test_compute_window_commit():
    s1 = Sentence("First.", 0.0, 4.0, ends_with_terminator=True)
    s2 = Sentence("Second.", 4.5, 9.0, ends_with_terminator=True)
    s3 = Sentence("Trailing unfinished", 9.5, 19.0, ends_with_terminator=False)

    # Normal case: restarts at s2.end (9.0)
    commit, nxt, last = compute_window_commit([s1, s2, s3], start_t=0.0, end_t=20.0, duration=100.0)
    assert commit == [s1, s2]
    assert nxt == 9.0
    assert last is False

    # Strict default: no full stop at all -> commit nothing so caller extends audio window
    u1 = Sentence("Part one,", 0.0, 5.0, ends_with_terminator=False)
    u2 = Sentence("part two", 5.5, 19.0, ends_with_terminator=False)
    commit_strict, nxt_strict, _ = compute_window_commit([u1, u2], start_t=0.0, end_t=20.0, duration=100.0)
    assert commit_strict == []
    assert nxt_strict == 0.0

    # Extreme safety fallback when allow_incomplete=True
    commit_a, nxt_a, _ = compute_window_commit(
        [u1, u2], start_t=0.0, end_t=20.0, duration=100.0, allow_incomplete=True
    )
    assert commit_a == [u1]
    assert nxt_a == 5.5

    # Single unterminated sentence when allow_incomplete=True
    commit_b, nxt_b, _ = compute_window_commit(
        [u1], start_t=0.0, end_t=20.0, duration=100.0, allow_incomplete=True
    )
    assert commit_b == [u1]
    assert nxt_b == 20.0

    # Tiny terminated starter + unfinished speech -> do NOT skip unfinished speech
    tiny = Sentence("Hi.", 10.0, 10.4, ends_with_terminator=True)
    tiny2 = Sentence("More unfinished speech", 10.5, 19.0, ends_with_terminator=False)
    c_tiny, nxt_tiny, _ = compute_window_commit([tiny, tiny2], start_t=10.0, end_t=30.0, duration=100.0)
    assert c_tiny == [tiny]
    assert nxt_tiny == 10.4  # signal caller to extend instead of skipping tiny2!

    # Tiny sentence followed ONLY by silence -> safely advance to end_t
    _, nxt_sil_after, _ = compute_window_commit([tiny], start_t=10.0, end_t=30.0, duration=100.0)
    assert nxt_sil_after == 30.0

    # Silent window
    c_sil, nxt_sil, _ = compute_window_commit([], start_t=0.0, end_t=20.0, duration=100.0)
    assert c_sil == []
    assert nxt_sil == 20.0

    # Last window commits everything
    c_last, nxt_last, is_last = compute_window_commit([s1, s3], start_t=80.0, end_t=99.9, duration=100.0)
    assert c_last == [s1, s3]
    assert nxt_last == 100.0
    assert is_last is True


def test_coalesce_short_fragments_natural_breath():
    # Starter "So." + sentence -> merged; trailing "Right?" after sentence -> merged backward;
    # long pause (2.0s) is NOT merged.
    words = [
        Word("So.", 0.0, 0.4),
        Word("Look", 0.5, 0.8),
        Word("at", 0.85, 1.0),
        Word("this", 1.05, 1.3),
        Word("graph.", 1.35, 1.8),
        Word("Right?", 2.0, 2.3),
        Word("Next.", 4.5, 4.9),  # 2.2s gap -> stays separate from previous, merges into following
        Word("We", 5.0, 5.2),
        Word("train", 5.25, 5.6),
        Word("the", 5.65, 5.8),
        Word("model.", 5.85, 6.3),
    ]
    sents = group_into_sentences(words, max_sentence_seconds=12.0)
    assert len(sents) == 2
    assert sents[0].text == "So. Look at this graph. Right?"
    assert sents[1].text == "Next. We train the model."


def test_coalesce_dangling_ellipsis_and_cross_window_boundary():
    # 1. Dangling grammatical ellipsis ('as a...' + lowercase 'data scientist...') merges seamlessly
    words = [
        Word("Imagine", 0.0, 0.4),
        Word("working", 0.45, 0.8),
        Word("as", 0.85, 1.0),
        Word("a...", 1.05, 1.3),
        Word("data", 1.35, 1.6),
        Word("scientist.", 1.65, 2.2),
    ]
    merged = group_into_sentences(words, max_sentence_seconds=12.0)
    assert len(merged) == 1
    assert merged[0].text == "Imagine working as a data scientist."

    # 2. boundary_guard_s steps back from a cut edge so the trailing sentence keeps lookahead audio
    a = Sentence("First complete line.", 0.0, 12.0, ends_with_terminator=True)
    b = Sentence("Edge line.", 12.5, 19.8, ends_with_terminator=True)
    commit, nxt, is_last = compute_window_commit(
        [a, b], start_t=0.0, end_t=20.0, duration=100.0, boundary_guard_s=1.6
    )
    assert commit == [a]
    assert nxt == 12.0
    assert is_last is False

    # Dangling ellipsis at window tail is also held back when an earlier full-stop sentence exists
    dang = Sentence("Working as a...", 12.2, 15.0, ends_with_terminator=True)
    c2, n2, _ = compute_window_commit([a, dang], start_t=0.0, end_t=20.0, duration=100.0)
    assert c2 == [a]
    assert n2 == 12.0

    # 3. Cross-window echo drop ('website.' + 'site.')
    prev_web = Sentence("Open the Netflix website.", 10.0, 12.0, ends_with_terminator=True)
    echo_site = Sentence("site.", 12.0, 12.25, ends_with_terminator=True)
    next_clean = Sentence("Users click the API.", 13.5, 16.0, ends_with_terminator=True)
    res_echo = reconcile_cross_window_boundary(prev_web, [echo_site, next_clean])
    assert [s.text for s in res_echo] == ["Open the Netflix website.", "Users click the API."]
    assert res_echo[0].end == 12.25

    # 4. Cross-window lowercase and decimal continuation healing
    prev_see = Sentence("Now let's see.", 1.0, 2.0, ends_with_terminator=True)
    nxt_what = Sentence("what happens next.", 2.0, 4.0, ends_with_terminator=True)
    res_lower = reconcile_cross_window_boundary(prev_see, [nxt_what])
    assert [s.text for s in res_lower] == ["Now let's see what happens next."]

    prev_num = Sentence("Provide 10.", 5.0, 6.0, ends_with_terminator=True)
    nxt_num = Sentence("1, maybe 5, 2.", 6.0, 8.0, ends_with_terminator=True)
    res_dec = reconcile_cross_window_boundary(prev_num, [nxt_num])
    assert [s.text for s in res_dec] == ["Provide 10.1, maybe 5, 2."]

    # Independent capitalized sentences stay distinct
    distinct = Sentence("Completely new topic.", 2.6, 5.0, ends_with_terminator=True)
    res_sep = reconcile_cross_window_boundary(prev_see, [distinct])
    assert [s.text for s in res_sep] == ["Now let's see.", "Completely new topic."]


def test_is_gibberish_and_hallucination_guards_extended():
    assert is_gibberish_text("Normal English lecture sentence.", expected_lang="en") is False
    assert is_gibberish_text("এটা একটি পরিষ্কার বাংলা বাক্য।", expected_lang="bn") is False
    assert is_gibberish_text("Use MLOps with Docker.", expected_lang="en") is False
    assert is_gibberish_text("hello \ufffd\ufffd world", expected_lang="en") is True
    assert is_gibberish_text("ˋ ˋ ˋ ˋ ˇ ˋ 100 mb .", expected_lang="as") is True
    assert is_gibberish_text("তুষার মাটিতে পড়ে జర్ప్స్", expected_lang="bn") is True
    assert is_gibberish_text("చాకటు సి రంటిన మహడ", expected_lang="en") is True
    assert is_gibberish_text("ఈ లైన్ స్పష్టంగా లేదు", expected_lang="bn") is True

    segs = [
        RawSegment("Clean sentence here.", 0.0, 2.0, avg_logprob=-0.3),
        RawSegment("ˋ ˋ ˋ ˋ ˇ noise", 2.0, 5.0, avg_logprob=-0.4),
        RawSegment("bad \ufffd\ufffd byte loop", 5.0, 8.0, avg_logprob=-0.5),
        RawSegment(
            "many words low confidence gibberish output",
            8.0,
            12.0,
            avg_logprob=-1.55,
            words=[Word(w, 8.0 + i * 0.4, 8.3 + i * 0.4) for i, w in enumerate(["many", "words", "low", "confidence", "gibberish", "output"])],
        ),
    ]
    kept = filter_hallucinations(segs, expected_lang="en")
    assert [s.text for s in kept] == ["Clean sentence here."]


def test_group_into_sentences_splits_extreme_runon_monsters():
    # 55s / 80-word unpunctuated run-on should be split into bounded pieces
    words = [
        Word(f"word{i},", i * 0.68, i * 0.68 + 0.60) if i % 10 == 9 else Word(f"word{i}", i * 0.68, i * 0.68 + 0.60)
        for i in range(80)
    ]
    sents = group_into_sentences(words, max_sentence_seconds=12.0)
    assert len(sents) >= 2
    assert all(s.duration <= 30.0 for s in sents)
    assert " ".join(s.text for s in sents).count("word79") == 1
