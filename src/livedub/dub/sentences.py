"""Sentence grouping, terminator detection, long-sentence splitting, hallucination filtering, and window commit logic."""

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
_TRAILING_CLOSERS = "\"')]}»”’"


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


def filter_hallucinations(segments: list[RawSegment]) -> list[RawSegment]:
    """Apply Whisper hallucination guards from §7.3."""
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

        if seg.avg_logprob < -1.0 and word_count <= 3:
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


def group_into_sentences(
    words: list[Word],
    max_sentence_seconds: float = 12.0,
) -> list[Sentence]:
    """Group word-level timestamps into Sentence objects and split overly long ones."""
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

    result: list[Sentence] = []
    for s in raw_sentences:
        if s.duration > max_sentence_seconds and len(s.words) > 1:
            result.extend(_split_long_sentence(s, max_sentence_seconds))
        else:
            result.append(s)
    return result


def compute_window_commit(
    sents: list[Sentence],
    start_t: float,
    end_t: float,
    duration: float,
) -> tuple[list[Sentence], float, bool]:
    """
    Apply §7.3 commit & next_start logic for a transcription window.

    Returns `(committed_sentences, next_start, is_last_window)`.
    """
    last_win = end_t >= duration - 0.25
    if not sents:
        return [], (duration if last_win else end_t), last_win

    if last_win:
        return list(sents), duration, True

    terminated = [s for s in sents if s.ends_with_terminator]
    if terminated:
        last_term_idx = sents.index(terminated[-1])
        commit = sents[: last_term_idx + 1]
        next_start = commit[-1].end
    elif len(sents) >= 2:
        commit = sents[:-1]
        next_start = sents[-1].start
    else:
        commit = list(sents)
        next_start = end_t

    if next_start <= start_t + 1.0:
        next_start = end_t

    return commit, next_start, False
