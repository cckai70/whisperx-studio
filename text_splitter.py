"""Smart subtitle text cleaning and pre-alignment segmentation utilities.

Zero-dependency module shared by both server.py (for instant UI preview via
POST /api/text/split) and align_worker.py (for pre-alignment segmentation and
word-level chunk slicing).
"""

from __future__ import annotations

import difflib
import math
import re
from typing import Any

# Default maximum visual characters per subtitle line (1 CJK char = 1.0, 1 ASCII char = 0.5).
# 20 visual chars ~= 20 Chinese characters or ~40 English characters (ideal single-line 16:9 subtitle).
DEFAULT_MAX_CHARS = 20

# Closing quotes/brackets that must remain attached to the preceding clause/punctuation.
_CLOSING_BRACKETS = set("”’」』）】》\"')]}")
_OPENING_BRACKETS = set("“‘「『（【《\"'([{")

# Common English abbreviations that end with a period and must not trigger sentence breaks.
_ABBREV_RE = re.compile(
    r"(?:^|[\s(])(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e|Fig|No|Vol|Inc|Ltd|Co|U\.S|U\.K)\.$",
    re.IGNORECASE,
)

# Chinese discourse/conjunction cues preferred as break points for unpunctuated long clauses.
_ZH_BREAK_BEFORE = (
    "但是", "不过", "而且", "所以", "因为", "如果", "然后", "接着",
    "并且", "或者", "以及", "同时", "另外", "其实", "只要", "虽然",
    "那么", "就是", "还是", "依然", "直接", "可以", "需要", "就会",
    "就能", "不要", "千万", "比如", "例如", "否则", "因此", "于是",
)
_ZH_BREAK_AFTER = ("以后", "之后", "以前", "之前", "时候", "的话", "一下")

# Trailing weak punctuation optionally stripped for cleaner video subtitles.
_TRAILING_WEAK_PUNCT_RE = re.compile(r"[，。；、,;]+$")


def visual_length(text: str) -> float:
    """Estimate subtitle visual width in CJK-character units.

    Full-width / CJK characters count as 1.0; ASCII letters, digits, spaces,
    and half-width punctuation count as 0.5.
    """
    total = 0.0
    for ch in text:
        code = ord(ch)
        if code < 128:
            total += 0.5
        elif ch in "·—…“”‘’":
            total += 0.8
        else:
            total += 1.0
    return total


def clean_input_text(raw_text: str) -> str:
    """Strip SRT/VTT/LRC timestamps if the user dropped a subtitle file."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return ""

    # Remove WEBVTT header
    text = re.sub(r"^WEBVTT[^\n]*\n+", "", text, flags=re.IGNORECASE)

    # Only skip bare integer lines when SRT/VTT timestamp arrows actually exist,
    # so standalone numbers (countdowns, years) in plain text are preserved.
    has_srt_timestamps = bool(
        re.search(r"\d{1,2}:\d{2}(?::\d{2})?[,.]\d{3}\s*-->\s*\d{1,2}:\d{2}(?::\d{2})?[,.]\d{3}", text)
    )

    lines: list[str] = []
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        # Skip SRT sequence numbers only in subtitle files
        if has_srt_timestamps and re.fullmatch(r"\d+", stripped):
            continue
        # Skip SRT/VTT timestamp lines
        if re.search(r"\d{1,2}:\d{2}:\d{2}[,.]\d{3}\s*-->\s*\d{1,2}:\d{2}:\d{2}[,.]\d{3}", stripped):
            continue
        if re.search(r"\d{1,2}:\d{2}[,.]\d{3}\s*-->\s*\d{1,2}:\d{2}[,.]\d{3}", stripped):
            continue
        # Strip LRC prefix timestamps like [00:12.34]
        stripped = re.sub(r"^(\[\d{1,2}:\d{2}(?:[.:]\d{1,3})?\])+\s*", "", stripped)
        # Skip LRC metadata tags like [ti:...]
        if re.fullmatch(r"\[[a-zA-Z]+:[^\]]*\]", stripped):
            continue
        if stripped:
            lines.append(stripped)
    return "\n".join(lines)


def join_fragments(a: str, b: str) -> str:
    """Join two text fragments while preserving spacing between ASCII words."""
    if not a:
        return b
    if not b:
        return a
    need_space = (
        a[-1].isascii()
        and b[0].isascii()
        and not a[-1].isspace()
        and not b[0].isspace()
        and b[0] not in ",.!?;:)]}\"'"
        and a[-1] not in "([{\"'/"
    )
    return f"{a} {b}" if need_space else f"{a}{b}"


def _consume_trailing_punct_and_closers(text: str, pos: int, extra_chars: str = "") -> int:
    """Advance index past repeated punctuation and immediately following closing quotes/brackets."""
    n = len(text)
    while pos < n and (text[pos] in extra_chars or text[pos] in _CLOSING_BRACKETS):
        pos += 1
    return pos


def _split_sentences(line: str) -> list[str]:
    """Split a single line into sentences on strong ending punctuation.

    Protects decimal numbers (4.1), filenames/domains (start.bat, hf-mirror.com),
    numbered list prefixes (1. ...), ellipses (...), and common English abbreviations.
    """
    n = len(line)
    parts: list[str] = []
    start = 0
    i = 0

    while i < n:
        ch = line[i]
        is_strong = False

        if ch in "。！？!?；;":
            is_strong = True
            end = _consume_trailing_punct_and_closers(line, i + 1, extra_chars="。！？!?；;….")
        elif ch == "…" and (i + 1 < n and line[i + 1] == "…"):
            is_strong = True
            end = _consume_trailing_punct_and_closers(line, i + 2, extra_chars="…")
        elif ch == ".":
            prev_ch = line[i - 1] if i > 0 else ""
            next_ch = line[i + 1] if i + 1 < n else ""
            # Ignore ellipsis (...), decimals (4.1), extensions/domains (start.bat, .txt)
            is_ellipsis = prev_ch == "." or next_ch == "."
            is_decimal_or_domain = (prev_ch.isalnum() and next_ch.isalnum()) or (
                not prev_ch.isalnum() and next_ch.isalnum()
            )
            # Ignore numbered list markers at start of segment, e.g. "1. " or "12. "
            seg_prefix = line[start : i + 1].strip()
            is_list_marker = bool(re.fullmatch(r"\d{1,3}\.", seg_prefix))
            is_abbrev = bool(_ABBREV_RE.search(line[start : i + 1]))

            if not (is_ellipsis or is_decimal_or_domain or is_list_marker or is_abbrev):
                # Break on period at end of line, followed by whitespace, or followed by CJK/closing quote
                if (
                    i + 1 >= n
                    or next_ch.isspace()
                    or next_ch in _CLOSING_BRACKETS
                    or ord(next_ch) >= 128
                ):
                    is_strong = True
                    end = _consume_trailing_punct_and_closers(line, i + 1, extra_chars=".")

        if is_strong:
            chunk = line[start:end].strip()
            if chunk:
                parts.append(chunk)
            # Skip whitespace after sentence boundary
            while end < n and line[end].isspace():
                end += 1
            start = end
            i = end
        else:
            i += 1

    tail = line[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _split_clauses(text: str, include_enum_comma: bool = False) -> list[str]:
    """Split a sentence into clauses on medium punctuation (commas, colons, dashes).

    Protects numeric commas (1,000), URLs (https://), and timestamps (12:30).
    """
    n = len(text)
    parts: list[str] = []
    start = 0
    i = 0

    while i < n:
        ch = text[i]
        is_break = False
        end = i + 1

        if ch in "，：":
            is_break = True
            end = _consume_trailing_punct_and_closers(text, i + 1, extra_chars="，：,:")
        elif include_enum_comma and ch == "、":
            is_break = True
            end = _consume_trailing_punct_and_closers(text, i + 1, extra_chars="、")
        elif ch == "—" and i + 1 < n and text[i + 1] == "—":
            is_break = True
            end = _consume_trailing_punct_and_closers(text, i + 2, extra_chars="—")
        elif ch == ",":
            prev_ch = text[i - 1] if i > 0 else ""
            next_ch = text[i + 1] if i + 1 < n else ""
            # Protect numbers like 1,000
            if not (prev_ch.isdigit() and next_ch.isdigit()):
                is_break = True
                end = _consume_trailing_punct_and_closers(text, i + 1, extra_chars=",")
        elif ch == ":":
            prev_ch = text[i - 1] if i > 0 else ""
            next_ch = text[i + 1] if i + 1 < n else ""
            # Protect URLs (http://) and time expressions (12:30)
            is_url = text[i : i + 3] == "://"
            is_time = prev_ch.isdigit() and next_ch.isdigit()
            if not is_url and not is_time:
                is_break = True
                end = _consume_trailing_punct_and_closers(text, i + 1, extra_chars=":")

        if is_break:
            chunk = text[start:end].strip()
            if chunk:
                parts.append(chunk)
            while end < n and text[end].isspace():
                end += 1
            start = end
            i = end
        else:
            i += 1

    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _tokenize_spans_for_force_split(text: str) -> list[tuple[int, int]]:
    """Tokenize an unpunctuated clause into atomic (start, end) spans in text.

    Keeps ASCII words/numbers/paths intact, attaches opening quotes to the next token,
    attaches closing quotes/punctuation to the preceding token, and preserves original spacing
    when slicing the source string directly.
    """
    token_re = re.compile(
        r"[A-Za-z0-9]+(?:[._'/@+-][A-Za-z0-9]+)*|\s+|[^\sA-Za-z0-9]"
    )
    spans: list[tuple[int, int]] = []
    pending_start: int | None = None

    for m in token_re.finditer(text):
        tok = m.group(0)
        s, e = m.start(), m.end()
        if tok.isspace():
            continue
        if tok in _OPENING_BRACKETS:
            if pending_start is None:
                pending_start = s
            continue
        if tok in _CLOSING_BRACKETS or tok in "，。！？；：、,.!?;:":
            if spans:
                prev_s, _ = spans[-1]
                spans[-1] = (prev_s, e)
            else:
                if pending_start is None:
                    pending_start = s
            continue
        if pending_start is not None:
            s = pending_start
            pending_start = None
        spans.append((s, e))

    if pending_start is not None:
        if spans:
            prev_s, _ = spans[-1]
            spans[-1] = (prev_s, len(text))
        else:
            spans.append((pending_start, len(text)))

    return spans


def _force_split_long_clause(clause: str, max_chars: float) -> list[str]:
    """Split a single clause exceeding max_chars into balanced, readable pieces."""
    total_w = visual_length(clause)
    if total_w <= max_chars:
        return [clause]

    # First try splitting on Chinese enumeration comma (、) if present
    if "、" in clause:
        enum_parts = _split_clauses(clause, include_enum_comma=True)
        if len(enum_parts) > 1:
            expanded: list[str] = []
            for ep in enum_parts:
                if visual_length(ep) > max_chars:
                    expanded.extend(_force_split_atomic(ep, max_chars))
                else:
                    expanded.append(ep)
            return _pack_clauses(expanded, max_chars)

    return _force_split_atomic(clause, max_chars)


def _force_split_atomic(clause: str, max_chars: float) -> list[str]:
    """Balanced split over indivisible spans, preserving original whitespace & preferring natural cues."""
    spans = _tokenize_spans_for_force_split(clause)
    if len(spans) <= 1:
        return [clause]

    total_w = visual_length(clause)
    num_parts = max(2, math.ceil(total_w / max_chars))
    result: list[str] = []
    pos = 0
    n = len(spans)

    for part_idx in range(num_parts - 1):
        remaining_text = clause[spans[pos][0] : spans[-1][1]].strip()
        rem_w = visual_length(remaining_text)
        parts_left = num_parts - part_idx
        if rem_w <= max_chars:
            break
        target = rem_w / parts_left

        # Evaluate candidate split positions after span index k (pos <= k < n - 1)
        best_k = pos
        best_score = float("inf")

        for k in range(pos, n - 1):
            cur_text = clause[spans[pos][0] : spans[k][1]].strip()
            cur_w = visual_length(cur_text)

            # Stop once we've gone past max_chars (unless k == pos, i.e., first token already exceeds limit)
            if cur_w > max_chars and k > pos:
                break

            dist = abs(cur_w - target)
            bonus = 0.0

            # Check natural pause cues right at the boundary between spans[k] and spans[k+1]
            next_window = clause[spans[k + 1][0] : spans[min(n - 1, k + 4)][1]].lstrip()
            prev_window = clause[spans[max(pos, k - 2)][0] : spans[k][1]].rstrip()
            if any(next_window.startswith(cue) for cue in _ZH_BREAK_BEFORE):
                bonus -= 2.2
            elif next_window.startswith(("+", "＋", "和", "与")):
                bonus -= 1.2
            if any(prev_window.endswith(cue) for cue in _ZH_BREAK_AFTER):
                bonus -= 1.8

            score = dist + bonus
            if score < best_score:
                best_score = score
                best_k = k

        piece = clause[spans[pos][0] : spans[best_k][1]].strip()
        if piece:
            result.append(piece)
        pos = best_k + 1

    if pos < n:
        tail = clause[spans[pos][0] : spans[-1][1]].strip()
        if tail:
            if visual_length(tail) > max_chars and (n - pos) > 1:
                result.extend(_force_split_atomic(tail, max_chars))
            else:
                result.append(tail)

    return result or [clause]


def _pack_clauses(clauses: list[str], max_chars: float) -> list[str]:
    """Pack consecutive clauses up to max_chars and rebalance awkward tiny tails."""
    if not clauses:
        return []

    groups: list[list[str]] = []
    cur_group: list[str] = []
    cur_text = ""

    for clause in clauses:
        if not clause:
            continue
        candidate = join_fragments(cur_text, clause) if cur_text else clause
        if cur_group and visual_length(candidate) > max_chars:
            groups.append(cur_group)
            cur_group = [clause]
            cur_text = clause
        else:
            cur_group.append(clause)
            cur_text = candidate

    if cur_group:
        groups.append(cur_group)

    # Rebalance if the final group is a tiny stub (< 5 visual chars) while the previous
    # group has multiple clauses that can shift one clause over without exceeding max_chars.
    min_tail = min(5.0, max_chars * 0.3)
    if len(groups) >= 2:
        last_text = ""
        for c in groups[-1]:
            last_text = join_fragments(last_text, c)
        if visual_length(last_text) < min_tail and len(groups[-2]) >= 2:
            moved = groups[-2][-1]
            cand_last = join_fragments(moved, last_text)
            cand_prev_list = groups[-2][:-1]
            cand_prev = ""
            for c in cand_prev_list:
                cand_prev = join_fragments(cand_prev, c)
            if (
                visual_length(cand_last) <= max_chars
                and visual_length(cand_prev) >= min_tail
            ):
                groups[-2] = cand_prev_list
                groups[-1] = [moved] + groups[-1]

    out: list[str] = []
    for grp in groups:
        merged = ""
        for c in grp:
            merged = join_fragments(merged, c)
        merged = merged.strip()
        if merged:
            out.append(merged)
    return out


def strip_trailing_punctuation(segment: str) -> str:
    """Optionally strip trailing weak punctuation (，。；、,;) while preserving ? ! ..."""
    s = segment.strip()
    if not s:
        return s
    # Keep ellipsis intact
    if s.endswith("...") or s.endswith("……"):
        return s
    # Strip trailing weak punctuation (and trailing single period if not an abbreviation/number)
    cleaned = _TRAILING_WEAK_PUNCT_RE.sub("", s).strip()
    if cleaned.endswith(".") and not cleaned.endswith("..") and not _ABBREV_RE.search(cleaned):
        if len(cleaned) >= 2 and not re.search(r"\.[A-Za-z0-9]{1,5}$", cleaned):
            cleaned = cleaned[:-1].strip()
    return cleaned or s


def split_reference_sentences(
    text: str,
    max_chars: int = DEFAULT_MAX_CHARS,
    strip_trailing_punct: bool = False,
) -> list[str]:
    """Split reference text into readable subtitle segments before alignment.

    Args:
        text: Raw reference text (or SRT/VTT/LRC content).
        max_chars: Maximum visual characters per subtitle (CJK=1.0, ASCII=0.5).
                   If <= 0, only splits on existing line breaks without further segmentation.
        strip_trailing_punct: If True, removes trailing commas/periods/semicolons on each line.
    """
    cleaned = clean_input_text(text)
    if not cleaned:
        return []

    raw_lines = [ln.strip() for ln in cleaned.split("\n") if ln.strip()]
    if max_chars <= 0:
        if strip_trailing_punct:
            return [strip_trailing_punctuation(ln) for ln in raw_lines]
        return raw_lines

    limit = float(max(6, max_chars))
    segments: list[str] = []

    for line in raw_lines:
        sentences = _split_sentences(line)
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            if visual_length(sent) <= limit:
                segments.append(sent)
                continue

            # Split on clause punctuation (commas, colons, dashes)
            clauses = _split_clauses(sent, include_enum_comma=False)
            expanded_clauses: list[str] = []
            for cl in clauses:
                if visual_length(cl) > limit:
                    expanded_clauses.extend(_force_split_long_clause(cl, limit))
                else:
                    expanded_clauses.append(cl)
            segments.extend(_pack_clauses(expanded_clauses, limit))

    segments = [s.strip() for s in segments if s.strip()]
    if strip_trailing_punct:
        segments = [strip_trailing_punctuation(s) for s in segments]
    return segments


def _is_punct_only(word: str) -> bool:
    return bool(re.fullmatch(r"[\s\W_]+", word, flags=re.UNICODE))


def slice_aligned_chunk_to_sentences(
    chunk_seg: dict[str, Any],
    target_sentences: list[str],
    fallback_spans: list[tuple[float, float]] | None = None,
) -> list[dict[str, Any]]:
    """Slice one wav2vec2-aligned chunk segment back into exact pre-segmented sentences.

    Preserves 100% of each target sentence's text while assigning accurate word-level
    timestamps from the continuous CTC alignment of the parent chunk.
    """
    if not target_sentences:
        return []

    chunk_start = float(chunk_seg.get("start", 0.0))
    chunk_end = float(chunk_seg.get("end", chunk_start + 0.5))
    raw_words = [w for w in (chunk_seg.get("words") or []) if str(w.get("word", "")).strip()]

    if len(target_sentences) == 1:
        seg_start = chunk_start
        seg_end = chunk_end
        if raw_words:
            starts = [float(w["start"]) for w in raw_words if w.get("start") is not None]
            ends = [float(w["end"]) for w in raw_words if w.get("end") is not None]
            if starts:
                seg_start = starts[0]
            if ends:
                seg_end = ends[-1]
        return [{
            "text": target_sentences[0],
            "start": round(seg_start, 3),
            "end": round(max(seg_end, seg_start + 0.1), 3),
            "words": raw_words,
        }]

    if not raw_words:
        # No word timestamps (e.g., alignment fallback): distribute proportionally or use fallback spans
        out: list[dict[str, Any]] = []
        weights = [max(1.0, visual_length(s)) for s in target_sentences]
        total_w = sum(weights) or 1.0
        cursor = chunk_start
        dur_total = max(0.2, chunk_end - chunk_start)
        for idx, (sent, w) in enumerate(zip(target_sentences, weights)):
            if fallback_spans and idx < len(fallback_spans):
                fs, fe = fallback_spans[idx]
                out.append({"text": sent, "start": round(fs, 3), "end": round(max(fe, fs + 0.1), 3), "words": []})
            else:
                seg_dur = dur_total * (w / total_w)
                out.append({
                    "text": sent,
                    "start": round(cursor, 3),
                    "end": round(cursor + seg_dur, 3),
                    "words": [],
                })
                cursor += seg_dur
        return out

    # Fill any missing word timestamps linearly inside the chunk before slicing
    n_words = len(raw_words)
    filled_words: list[dict[str, Any]] = []
    for wi, w in enumerate(raw_words):
        entry = dict(w)
        if entry.get("start") is None or entry.get("end") is None:
            f0 = wi / n_words
            f1 = (wi + 1) / n_words
            entry.setdefault("start", round(chunk_start + (chunk_end - chunk_start) * f0, 3))
            entry.setdefault("end", round(chunk_start + (chunk_end - chunk_start) * f1, 3))
        filled_words.append(entry)

    # Map every non-whitespace char in target_sentences -> sentence index
    sent_chars: list[str] = []
    sent_char_owner: list[int] = []
    for si, sent in enumerate(target_sentences):
        compact = re.sub(r"\s+", "", sent).lower()
        for ch in compact:
            sent_chars.append(ch)
            sent_char_owner.append(si)

    # Map every non-whitespace char in filled_words -> word index
    word_chars: list[str] = []
    word_char_owner: list[int] = []
    for wi, w in enumerate(filled_words):
        compact = re.sub(r"\s+", "", str(w.get("word", ""))).lower()
        for ch in compact:
            word_chars.append(ch)
            word_char_owner.append(wi)

    matcher = difflib.SequenceMatcher(None, "".join(word_chars), "".join(sent_chars), autojunk=False)
    word_votes: list[list[int]] = [[] for _ in range(len(filled_words))]
    for block in matcher.get_matching_blocks():
        for offset in range(block.size):
            w_idx = word_char_owner[block.a + offset]
            s_idx = sent_char_owner[block.b + offset]
            word_votes[w_idx].append(s_idx)

    # Assign each word to its sentence index monotonically
    word_to_sent: list[int | None] = [None] * len(filled_words)
    for wi, votes in enumerate(word_votes):
        if votes:
            # Pick the most frequent sentence owner for this word
            word_to_sent[wi] = max(set(votes), key=votes.count)

    # Fill unassigned words (e.g., unmatched punctuation) from nearest assigned neighbor
    last_known = 0
    for wi in range(len(word_to_sent)):
        if word_to_sent[wi] is None:
            word_to_sent[wi] = last_known
        else:
            if word_to_sent[wi] < last_known:
                word_to_sent[wi] = last_known
            last_known = word_to_sent[wi]

    buckets: list[list[dict[str, Any]]] = [[] for _ in range(len(target_sentences))]
    for wi, w in enumerate(filled_words):
        si = word_to_sent[wi]
        assert si is not None
        buckets[si].append(w)

    results: list[dict[str, Any]] = []
    prev_end = chunk_start
    for si, sent in enumerate(target_sentences):
        w_list = buckets[si]
        if w_list:
            s_start = float(w_list[0]["start"])
            s_end = float(w_list[-1]["end"])
            # Prevent a trailing punctuation token from stretching a subtitle across a long silence
            if len(w_list) >= 2 and _is_punct_only(str(w_list[-1].get("word", ""))):
                prev_word_end = float(w_list[-2]["end"])
                if s_end - prev_word_end > 0.45:
                    s_end = prev_word_end + 0.35
                    w_list[-1] = {**w_list[-1], "end": round(s_end, 3)}
            if s_start < prev_end:
                s_start = prev_end
            if s_end < s_start:
                s_end = s_start + 0.1
            results.append({
                "text": sent,
                "start": round(s_start, 3),
                "end": round(s_end, 3),
                "words": w_list,
            })
            prev_end = s_end
        else:
            # Fallback span if no words landed in this sentence
            if fallback_spans and si < len(fallback_spans):
                fs, fe = fallback_spans[si]
                s_start = max(prev_end, fs)
                s_end = max(s_start + 0.15, fe)
            else:
                s_start = prev_end
                s_end = min(chunk_end, prev_end + 0.4)
            results.append({
                "text": sent,
                "start": round(s_start, 3),
                "end": round(max(s_end, s_start + 0.1), 3),
                "words": [],
            })
            prev_end = max(s_end, s_start + 0.1)

    return results
