"""Sentence grouping, terminator detection, hallucination filtering, and strict full-stop window commit logic."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Sentence terminators across Latin, Bengali/Devanagari, CJK, Arabic/Urdu
TERMINATORS = frozenset(".?!…।॥。！？؟۔")
CLAUSE_PUNCT = frozenset(",;:،、；：")

# Common abbreviations that end with '.' and should NOT end a sentence
ABBREVIATIONS = frozenset({
    "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.", "st.", "vs.", "etc.",
    "e.g.", "i.e.", "u.s.", "u.k.", "u.n.", "a.m.", "p.m.", "no.", "fig.",
    "inc.", "ltd.", "corp.", "jan.", "feb.", "mar.", "apr.", "aug.", "sept.",
    "oct.", "nov.", "dec.", "vol.", "ch.", "pp.", "approx.", "est.",
})

# Tokens that are purely non-speech markers (music, applause, emojis, etc.)
_NON_SPEECH_RE = re.compile(
    r"^[\s\[\]\(\)\{\}♪♫♬♩\W_]*(music|applause|laughter|sigh|silence|noise|inaudible)?[\s\[\]\(\)\{\}♪♫♬♩\W_]*$",
    re.IGNORECASE,
)
_HAS_LETTER_OR_DIGIT_RE = re.compile(r"[^\W_]", re.UNICODE)
_MODIFIER_NOISE_RE = re.compile(r"[\u02B9-\u02BA\u02BD-\u02DFˋˇˆ˘˜˚˛˝˙]")
_FOREIGN_NON_BN_INDIC_RE = re.compile(
    r"[\u0A00-\u0A7F\u0A80-\u0AFF\u0B00-\u0B7F\u0B80-\u0BFF\u0C00-\u0C7F\u0C80-\u0CFF\u0D00-\u0D7F]+"
)
_INDIC_OWN_BLOCK_BY_LANG = {
    "pa": (0x0A00, 0x0A7F),
    "gu": (0x0A80, 0x0AFF),
    "or": (0x0B00, 0x0B7F),
    "ta": (0x0B80, 0x0BFF),
    "te": (0x0C00, 0x0C7F),
    "kn": (0x0C80, 0x0CFF),
    "ml": (0x0D00, 0x0D7F),
}
_CJK_HANGUL_RE = re.compile(r"[\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF]+")
_BENGALI_OR_AS_RE = re.compile(r"[\u0980-\u09FF]")
_TRAILING_CLOSERS = "\"')]}»”’"


def is_gibberish_text(text: str | None, *, expected_lang: str | None = None) -> bool:
    """Detect corrupted Whisper/LLM text (replacement chars, diacritic loops, alien scripts).

    Conservative by design: legitimate English, Bengali, Hindi, Indic, Arabic, CJK, etc. pass untouched.
    """
    txt = (text or "").strip()
    if not txt:
        return False
    non_space = re.sub(r"\s+", "", txt)
    if not non_space:
        return False

    # 1. Unicode replacement characters emitted by broken byte-fallback token sequences
    repl_cnt = non_space.count("\ufffd")
    if repl_cnt >= 2 or (repl_cnt >= 1 and len(non_space) <= 24):
        return True

    # 2. Spacing-modifier diacritic spam (e.g. 'ˋ ˋ ˋ ˋ ˇ ˋ ˋ') from wrong-language decoding
    mod_cnt = len(_MODIFIER_NOISE_RE.findall(non_space))
    if mod_cnt >= 3 or (mod_cnt >= 2 and (mod_cnt / len(non_space)) >= 0.08):
        return True

    # 3. Alien-script salad: unexpected Indic/Hangul/CJK mixed with unrelated text
    base_lang = (expected_lang or "").split("-")[0].strip().lower()
    own_block = _INDIC_OWN_BLOCK_BY_LANG.get(base_lang)
    foreign_indic_cnt = 0
    for m in _FOREIGN_NON_BN_INDIC_RE.finditer(non_space):
        tok = m.group(0)
        if own_block is not None:
            lo, hi = own_block
            foreign_indic_cnt += sum(1 for ch in tok if not (lo <= ord(ch) <= hi))
        else:
            foreign_indic_cnt += len(tok)
    cjk_hangul_cnt = sum(len(m.group(0)) for m in _CJK_HANGUL_RE.finditer(non_space))
    bn_cnt = len(_BENGALI_OR_AS_RE.findall(non_space))
    latin_cnt = sum(1 for ch in non_space if "a" <= ch.lower() <= "z")

    if base_lang in ("en", "bn", "as", "hi", "ur", "es", "fr", "de", "pt", "it", "nl", "ru"):
        if foreign_indic_cnt >= 4 and (bn_cnt >= 2 or latin_cnt >= 4):
            return True
        if base_lang in ("en", "bn", "as") and foreign_indic_cnt >= 6 and (foreign_indic_cnt / len(non_space)) >= 0.25:
            return True
        if base_lang == "en":
            if cjk_hangul_cnt >= 4 and (cjk_hangul_cnt / len(non_space)) >= 0.25:
                return True
        elif cjk_hangul_cnt >= 2 and (bn_cnt >= 2 or latin_cnt >= 4 or foreign_indic_cnt >= 2):
            return True
    elif foreign_indic_cnt >= 3 and cjk_hangul_cnt >= 1:
        return True
    elif own_block is None and foreign_indic_cnt >= 4 and latin_cnt >= 4 and (latin_cnt / len(non_space)) >= 0.15:
        return True
    return False

_DANGLING_TAIL_WORDS = frozenset({
    "a", "an", "the", "as", "of", "to", "for", "with", "and", "or", "but",
    "in", "on", "at", "by", "from", "into", "their", "whole", "our", "your",
    "my", "his", "her", "this", "that", "these", "those", "which", "who",
    "whom", "whose", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "will", "would", "can", "could", "should", "may",
    "might", "must", "shall", "very", "more", "most", "some", "any", "no",
    "all", "both", "each", "every", "such", "than", "like", "about",
})


def _alpha_tokens(text: str) -> list[str]:
    """Extract lowercase word tokens while keeping Indic/Arabic combining marks intact."""
    import unicodedata

    tokens: list[str] = []
    buf: list[str] = []
    for ch in text.lower():
        if ch.isalnum() or unicodedata.category(ch).startswith("M"):
            buf.append(ch)
        elif buf:
            tokens.append("".join(buf))
            buf.clear()
    if buf:
        tokens.append("".join(buf))
    return tokens


def _ends_with_dangling_ellipsis(text: str) -> bool:
    stripped = _strip_trailing_closers(text.strip())
    if not stripped.endswith("..."):
        return False
    toks = _alpha_tokens(stripped[:-3])
    return bool(toks and toks[-1] in _DANGLING_TAIL_WORDS)


def _ends_with_digit_dot(text: str) -> bool:
    stripped = _strip_trailing_closers(text.strip())
    return len(stripped) >= 2 and stripped.endswith(".") and not stripped.endswith("...") and stripped[-2].isdigit()


def _starts_continuation(text: str, *, allow_digit: bool = False) -> bool:
    s = text.lstrip("\"'([{«“‘ ")
    if not s:
        return False
    if s[0].isalpha() and s[0].islower():
        return True
    if allow_digit and s[0].isdigit():
        return True
    return False


def _merge_split_sentences(left: Sentence, right: Sentence) -> Sentence:
    """Merge a falsely/boundary-split left sentence into right, healing '...' or '10.'+'1'."""
    left_txt = left.text.strip()
    right_txt = right.text.strip()
    digit_join = _ends_with_digit_dot(left_txt) and bool(right_txt[:1].isdigit())

    merged_words = list(left.words) + list(right.words)
    if left_txt.endswith("..."):
        base_left = left_txt[:-3].rstrip()
        text = f"{base_left} {right_txt}".strip() if base_left else right_txt
        if merged_words and left.words:
            lw = left.words[-1]
            clean_lw = lw.text.rstrip()
            if clean_lw.endswith("..."):
                merged_words[len(left.words) - 1] = Word(
                    clean_lw[:-3], lw.start, lw.end, lw.probability
                )
    elif digit_join:
        text = f"{left_txt}{right_txt}"
    elif (
        left_txt.endswith(".")
        and not left_txt.endswith("...")
        and _starts_continuation(right_txt, allow_digit=False)
    ):
        base_left = left_txt[:-1].rstrip()
        text = f"{base_left} {right_txt}".strip() if base_left else right_txt
        if merged_words and left.words:
            lw = left.words[-1]
            clean_lw = lw.text.rstrip()
            if clean_lw.endswith(".") and not clean_lw.endswith("..."):
                merged_words[len(left.words) - 1] = Word(
                    clean_lw[:-1], lw.start, lw.end, lw.probability
                )
    else:
        text = _join_words(merged_words) if merged_words else f"{left_txt} {right_txt}".strip()

    text = re.sub(r"\s+", " ", text).strip()
    return Sentence(
        text=text,
        start=left.start,
        end=max(left.end, right.end),
        words=merged_words,
        ends_with_terminator=right.ends_with_terminator,
    )


@dataclass
class Word:
    text: str
    start: float
    end: float
    probability: float = 1.0


@dataclass
class RawSegment:
    text: str
    start: float
    end: float
    words: list[Word] = field(default_factory=list)
    no_speech_prob: float = 0.0
    avg_logprob: float = 0.0
    compression_ratio: float = 1.0


@dataclass
class Sentence:
    text: str
    start: float
    end: float
    words: list[Word] = field(default_factory=list)
    ends_with_terminator: bool = False

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


def _strip_trailing_closers(token: str) -> str:
    return token.rstrip(_TRAILING_CLOSERS)


def is_sentence_terminator(word_text: str, next_word_text: str | None = None) -> bool:
    """
    Determine whether `word_text` ends a sentence.

    A '.' counts only if:
    - it is not a decimal (e.g. '3.5' or '3.')
    - it is not a common abbreviation (Mr., Dr., e.g., U.S., etc.)
    - the next word (if known) does not start with a lowercase letter.
    """
    cleaned = _strip_trailing_closers(word_text.strip())
    if not cleaned:
        return False
    last_char = cleaned[-1]
    if last_char not in TERMINATORS:
        return False

    if last_char != ".":
        return True

    # Ellipsis '...' is a terminator
    if cleaned.endswith("..."):
        return True

    # Decimal check: e.g. "3.5" doesn't end with '.', but "3." or "v2." before a digit might
    if len(cleaned) >= 2 and cleaned[-2].isdigit():
        if next_word_text and next_word_text.lstrip()[:1].isdigit():
            return False

    # Check if the token itself contains a decimal like "3.5."? No, "3.5" ends with '5'.
    # Check abbreviations (case-insensitive)
    lower = cleaned.lower()
    if lower in ABBREVIATIONS:
        return False

    # Single capital initial like "J." or "A." followed by another word
    if len(cleaned) == 2 and cleaned[0].isalpha() and cleaned[0].isupper():
        if next_word_text is not None:
            return False

    # Next word starts with lowercase letter -> not end of sentence
    if next_word_text:
        nxt = next_word_text.lstrip("\"'([{«“‘ ")
        if nxt and nxt[0].isalpha() and nxt[0].islower():
            return False

    return True


def filter_hallucinations(
    segments: list[RawSegment],
    *,
    expected_lang: str | None = None,
) -> list[RawSegment]:
    """Apply Whisper hallucination guards from §7.3 plus gibberish/logprob protection."""
    kept: list[RawSegment] = []
    last_norm = ""
    repeat_count = 0

    for seg in segments:
        txt = seg.text.strip()
        if not txt:
            continue
        word_count = len(seg.words) if seg.words else len(txt.split())
        # Whisper shares no_speech_prob across a 30s chunk; only drop when avg_logprob
        # is also poor (or extreme no_speech_prob on a tiny fragment).
        if seg.no_speech_prob > 0.6 and seg.avg_logprob < -0.8:
            continue
        if seg.no_speech_prob > 0.90 and word_count <= 4:
            continue
        if seg.compression_ratio > 2.4:
            continue
        # Only music / emoji / punctuation
        if not _HAS_LETTER_OR_DIGIT_RE.search(txt):
            continue
        if _NON_SPEECH_RE.match(txt) and len(txt) <= 20:
            continue
        if is_gibberish_text(txt, expected_lang=expected_lang):
            continue

        if seg.avg_logprob < -1.0 and word_count <= 3:
            continue
        if seg.avg_logprob < -1.35:
            continue

        norm = re.sub(r"\s+", " ", txt.lower()).strip()
        if norm == last_norm:
            repeat_count += 1
            if repeat_count > 3:
                continue
        else:
            last_norm = norm
            repeat_count = 1

        kept.append(seg)

    return kept


def _join_words(words: list[Word]) -> str:
    text = " ".join(w.text.strip() for w in words if w.text.strip())
    return re.sub(r"\s+", " ", text).strip()


def _split_long_sentence(sent: Sentence, max_seconds: float) -> list[Sentence]:
    """Split a sentence exceeding `max_seconds` at clause punctuation or largest word gap.

    Never splits off tiny orphan fragments (< 4 words on either side).
    """
    words = sent.words
    min_words = 4
    if sent.duration <= max_seconds or len(words) < min_words * 2:
        return [sent]

    mid_time = (sent.start + sent.end) / 2.0

    # 1. Try clause punctuation (, ; :) nearest the middle, keeping >= min_words on both sides
    best_punct_idx: int | None = None
    best_punct_dist = float("inf")
    for idx in range(min_words - 1, len(words) - min_words):
        tok = _strip_trailing_closers(words[idx].text.strip())
        if tok and tok[-1] in CLAUSE_PUNCT:
            dist = abs(words[idx].end - mid_time)
            if dist < best_punct_dist:
                best_punct_dist = dist
                best_punct_idx = idx

    if best_punct_idx is not None:
        split_idx = best_punct_idx + 1
    else:
        # 2. Fallback: split at largest word gap, preferring near the middle and >= min_words on both sides
        best_gap = -1.0
        split_idx = len(words) // 2
        for idx in range(min_words - 1, len(words) - min_words):
            gap = words[idx + 1].start - words[idx].end
            if gap > best_gap:
                best_gap = gap
                split_idx = idx + 1
        # If there is no meaningful pause (all gaps <= 0.05s), split cleanly in the middle
        if best_gap <= 0.05:
            split_idx = len(words) // 2

    if split_idx < min_words or (len(words) - split_idx) < min_words:
        return [sent]

    left_words = words[:split_idx]
    right_words = words[split_idx:]
    left = Sentence(
        text=_join_words(left_words),
        start=left_words[0].start,
        end=left_words[-1].end,
        words=left_words,
        ends_with_terminator=False,
    )
    right = Sentence(
        text=_join_words(right_words),
        start=right_words[0].start,
        end=right_words[-1].end,
        words=right_words,
        ends_with_terminator=sent.ends_with_terminator,
    )
    return _split_long_sentence(left, max_seconds) + _split_long_sentence(right, max_seconds)


def _merge_sentences(left: Sentence, right: Sentence) -> Sentence:
    merged_words = list(left.words) + list(right.words)
    text = _join_words(merged_words) if merged_words else f"{left.text.strip()} {right.text.strip()}".strip()
    return Sentence(
        text=text,
        start=left.start,
        end=right.end,
        words=merged_words,
        ends_with_terminator=right.ends_with_terminator,
    )


def _coalesce_short_fragments(
    sentences: list[Sentence],
    max_sentence_seconds: float,
    max_gap_seconds: float = 0.45,
) -> list[Sentence]:
    """Merge tiny 1-2 word terminated starters/tags into adjacent complete sentences.

    Only ever combines complete full-stop sentences so no broken/unterminated fragments
    are produced, while preventing isolated micro-clips (e.g. 'Okay.' / 'So.' / 'Right?').
    """
    if len(sentences) < 2:
        return sentences

    max_merged_s = max(float(max_sentence_seconds), 45.0)
    work = list(sentences)

    # Pass 1: fold tiny terminated starter (<=2 words, <=1.2s) forward into the next complete sentence,
    # unless it is a question tag ('Right?') directly following an earlier terminated sentence.
    forward_merged: list[Sentence] = []
    i = 0
    while i < len(work):
        cur = work[i]
        cur_words = len(cur.words) if cur.words else len(cur.text.split())
        is_trailing_q_tag = (
            cur.text.strip().endswith("?")
            and bool(forward_merged)
            and forward_merged[-1].ends_with_terminator
            and (cur.start - forward_merged[-1].end) <= max_gap_seconds
        )
        if (
            i + 1 < len(work)
            and cur.ends_with_terminator
            and work[i + 1].ends_with_terminator
            and not is_trailing_q_tag
            and cur_words <= 2
            and cur.duration <= 1.2
        ):
            nxt = work[i + 1]
            gap = nxt.start - cur.end
            if gap <= max_gap_seconds and (nxt.end - cur.start) <= max_merged_s:
                work[i + 1] = _merge_sentences(cur, nxt)
                i += 1
                continue
        forward_merged.append(cur)
        i += 1

    # Pass 2: fold tiny terminated trailing tag (<=2 words, <=1.0s) backward into previous terminated sentence
    out: list[Sentence] = []
    for cur in forward_merged:
        cur_words = len(cur.words) if cur.words else len(cur.text.split())
        if (
            out
            and out[-1].ends_with_terminator
            and cur.ends_with_terminator
            and cur_words <= 2
            and cur.duration <= 1.0
            and (cur.start - out[-1].end) <= max_gap_seconds
            and (cur.end - out[-1].start) <= max_merged_s
        ):
            out[-1] = _merge_sentences(out[-1], cur)
        else:
            out.append(cur)
    return out


def _coalesce_continuation_splits(
    sentences: list[Sentence],
    max_sentence_seconds: float,
) -> list[Sentence]:
    """Rejoin mid-thought '...' breaks and lowercase/decimal false splits within a window."""
    if len(sentences) < 2:
        return sentences

    max_merged_s = max(float(max_sentence_seconds), 45.0)
    out: list[Sentence] = [sentences[0]]
    for nxt in sentences[1:]:
        cur = out[-1]
        gap = nxt.start - cur.end
        cur_txt = cur.text.rstrip()
        is_ellipsis_break = cur_txt.endswith("...") and (
            _ends_with_dangling_ellipsis(cur_txt)
            or _starts_continuation(nxt.text, allow_digit=True)
        )
        is_false_dot_break = (
            cur_txt.endswith(".")
            and not cur_txt.endswith("...")
            and _starts_continuation(nxt.text, allow_digit=_ends_with_digit_dot(cur_txt))
        )
        if (
            (is_ellipsis_break or is_false_dot_break)
            and -0.25 <= gap <= 1.2
            and (nxt.end - cur.start) <= max_merged_s
        ):
            out[-1] = _merge_split_sentences(cur, nxt)
        else:
            out.append(nxt)
    return out


def reconcile_cross_window_boundary(
    prev_sent: Sentence,
    cur_sents: list[Sentence],
    max_sentence_seconds: float = 12.0,
) -> list[Sentence]:
    """Deduplicate boundary word echoes or stitch a sentence split across adjacent ASR windows."""
    if not cur_sents:
        return [prev_sent]

    nxt = cur_sents[0]
    gap = nxt.start - prev_sent.end
    max_merged_s = max(float(max_sentence_seconds), 45.0)

    # 1. Drop tiny boundary echo fragments cut mid-word across windows (e.g. 'website.' + 'site.', 'system.' + 'systems.')
    prev_toks = _alpha_tokens(prev_sent.text)
    nxt_toks = _alpha_tokens(nxt.text)
    if (
        prev_toks
        and nxt_toks
        and -0.25 <= gap <= 0.30
        and len(nxt_toks) <= 2
        and nxt.duration <= 0.75
    ):
        pw = prev_toks[-1]
        nw = nxt_toks[0]
        is_echo = (
            (len(nxt_toks) == 1 and (pw == nw or (len(nw) >= 3 and len(pw) >= 3 and pw.endswith(nw))))
            or (gap <= 0.05 and pw == nw)
        )
        if is_echo:
            expanded = Sentence(
                text=prev_sent.text,
                start=prev_sent.start,
                end=max(prev_sent.end, nxt.end),
                words=list(prev_sent.words),
                ends_with_terminator=prev_sent.ends_with_terminator,
            )
            return [expanded, *cur_sents[1:]]

    # 2. Stitch dangling '...', lowercase continuation, decimal split ('10.' + '1'), or tiny starter
    cur_txt = prev_sent.text.rstrip()
    is_ellipsis_split = cur_txt.endswith("...") and (
        _ends_with_dangling_ellipsis(cur_txt)
        or _starts_continuation(nxt.text, allow_digit=True)
    )
    is_false_dot_split = (
        cur_txt.endswith(".")
        and not cur_txt.endswith("...")
        and _starts_continuation(nxt.text, allow_digit=_ends_with_digit_dot(cur_txt))
    )
    prev_words_cnt = len(prev_sent.words) if prev_sent.words else len(prev_sent.text.split())
    is_tiny_starter = (
        prev_sent.ends_with_terminator
        and nxt.ends_with_terminator
        and not nxt.text.strip().endswith("?")
        and prev_words_cnt <= 2
        and prev_sent.duration <= 1.2
        and gap <= 0.45
    )
    if (
        (is_ellipsis_split or is_false_dot_split or is_tiny_starter)
        and -0.25 <= gap <= 1.2
        and (nxt.end - prev_sent.start) <= max_merged_s
    ):
        return [_merge_split_sentences(prev_sent, nxt), *cur_sents[1:]]

    return [prev_sent, *cur_sents]


def group_into_sentences(
    words: list[Word],
    max_sentence_seconds: float = 12.0,
) -> list[Sentence]:
    """Group word-level timestamps strictly on full-stop sentence boundaries (never split on commas)."""
    if not words:
        return []

    raw_sentences: list[Sentence] = []
    buf: list[Word] = []

    for i, w in enumerate(words):
        if not w.text.strip():
            continue
        buf.append(w)
        nxt_text = words[i + 1].text if i + 1 < len(words) else None
        if is_sentence_terminator(w.text, nxt_text):
            raw_sentences.append(
                Sentence(
                    text=_join_words(buf),
                    start=buf[0].start,
                    end=buf[-1].end,
                    words=list(buf),
                    ends_with_terminator=True,
                )
            )
            buf.clear()

    if buf:
        raw_sentences.append(
            Sentence(
                text=_join_words(buf),
                start=buf[0].start,
                end=buf[-1].end,
                words=list(buf),
                ends_with_terminator=False,
            )
        )

    co_cont = _coalesce_continuation_splits(raw_sentences, max_sentence_seconds)
    coalesced = _coalesce_short_fragments(co_cont, max_sentence_seconds)
    # Only split extreme unpunctuated run-on monsters (>28s or >75 words) so normal
    # 12-20s sentences stay intact while preventing 55s/600-char TTS stalls.
    extreme_dur_s = max(28.0, float(max_sentence_seconds) * 2.2)
    split_target_s = max(22.0, float(max_sentence_seconds) * 1.8)
    final_out: list[Sentence] = []
    for sent in coalesced:
        n_words = len(sent.words) if sent.words else len(sent.text.split())
        if len(sent.words) >= 8 and (sent.duration > extreme_dur_s or n_words > 75):
            final_out.extend(_split_long_sentence(sent, split_target_s))
        else:
            final_out.append(sent)
    return final_out


def compute_window_commit(
    sents: list[Sentence],
    start_t: float,
    end_t: float,
    duration: float,
    allow_incomplete: bool = False,
    *,
    boundary_guard_s: float = 0.0,
) -> tuple[list[Sentence], float, bool]:
    """
    Commit only complete full-stop sentences (dari / terminator) for a window.

    When `allow_incomplete` is False (strict default) and no sentence ends with a
    terminator before `duration`, returns `([], start_t, False)` so the caller extends
    the audio window until the sentence finishes cleanly.

    When `boundary_guard_s > 0` and multiple terminated sentences exist in a non-last
    window, avoids committing a trailing sentence ending right against the raw audio
    slice edge `end_t` so the next window hears it with full lookahead context.

    Returns `(committed_sentences, next_start, is_last_window)`.
    """
    last_win = end_t >= duration - 0.25
    if not sents:
        return [], (duration if last_win else end_t), last_win

    if last_win:
        return list(sents), duration, True

    terminated = [s for s in sents if s.ends_with_terminator]
    if terminated:
        # Never end a non-last commit on a clearly dangling grammatical ellipsis ('as a...', 'their whole...')
        if (
            not allow_incomplete
            and len(terminated) == len(sents)
            and _ends_with_dangling_ellipsis(terminated[-1].text)
        ):
            if len(terminated) >= 2 and terminated[-2].end > start_t + 1.0:
                terminated = terminated[:-1]
            else:
                return [], start_t, False

        last_term_idx = next(i for i, x in enumerate(sents) if x is terminated[-1])
        if (
            boundary_guard_s > 0.0
            and len(terminated) >= 2
            and terminated[-1].end > (end_t - boundary_guard_s)
            and terminated[-2].end > (start_t + 1.0)
        ):
            terminated = terminated[:-1]
            last_term_idx = next(i for i, x in enumerate(sents) if x is terminated[-1])

        commit = sents[: last_term_idx + 1]
        next_start = commit[-1].end
        has_unterminated_after = last_term_idx + 1 < len(sents)
        if next_start <= start_t + 1.0:
            if not has_unterminated_after:
                # Everything remaining up to end_t was silence
                next_start = end_t
            elif allow_incomplete:
                # Reached extension limit with unpunctuated continuation: commit without skipping speech
                if len(sents) > last_term_idx + 2:
                    commit = sents[:-1]
                    next_start = sents[-1].start
                else:
                    commit = list(sents)
                    next_start = end_t
                if next_start <= start_t + 1.0:
                    commit = list(sents)
                    next_start = end_t
        if allow_incomplete:
            import math as _math
            if not _math.isfinite(next_start) or next_start <= start_t + 0.05:
                next_start = max(end_t, start_t + 0.05)
        return commit, next_start, False

    if not allow_incomplete:
        return [], start_t, False

    if len(sents) >= 2:
        commit = sents[:-1]
        next_start = sents[-1].start
    else:
        commit = list(sents)
        next_start = end_t

    if next_start <= start_t + 1.0:
        next_start = end_t

    import math as _math
    if not _math.isfinite(next_start) or next_start <= start_t + 0.05:
        next_start = max(end_t, start_t + 0.05)

    return commit, next_start, False
