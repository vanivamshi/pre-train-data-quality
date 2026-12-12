"""Heuristic document filters: Gopher (Rae et al. 2021), C4 (Raffel et al. 2020), FineWeb (Penedo et al. 2024).

Thresholds follow the published rules and the datatrove reference implementation. Words are split on
whitespace rather than with an NLTK tokenizer (much faster; the thresholds are insensitive to it).

Every filter returns either None (keep) or a short reason string; the first failing rule is recorded so the
report can show "examples of text that got filtered out and why".
"""
from __future__ import annotations

import re
import string
from collections import Counter

PUNCT = set(string.punctuation) | {"…", "–", "—", "“", "”", "‘", "’", "«", "»"}
STOP_WORDS = {"the", "be", "to", "of", "and", "that", "have", "with"}
BULLETS = ("•", "●", "○", "■", "□", "▪", "▫", "*", "-", "–", "—", "·", "◦", "‣", "⁃")
TERMINAL = (".", "!", "?", '"', "'", "…", "”", "’")
POLICY = ("terms of use", "privacy policy", "cookie policy", "uses cookies", "use of cookies", "use cookies")
CITATION = re.compile(r"\[\d*\]|\[edit\]|\[citation needed\]", re.I)
SENT_SPLIT = re.compile(r"[.!?]+(?:\s|$)")
PARA_SPLIT = re.compile(r"\n{2,}")
LINE_SPLIT = re.compile(r"\n+")

EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
IPV4 = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")


# ----------------------------------------------------------------------------------------- Gopher repetition
def _dups(items):
    seen, n_dup, chars = set(), 0, 0
    for x in items:
        if x in seen:
            n_dup += 1
            chars += len(x)
        else:
            seen.add(x)
    return n_dup, chars


def _top_ngram_chars(words, n):
    grams = [" ".join(words[i:i + n]) for i in range(len(words) - n + 1)]
    if not grams:
        return 0
    g, c = Counter(grams).most_common(1)[0]
    return len(g) * c if c > 1 else 0


def _all_dup_ngram_chars(words, n):
    seen, chars, i = set(), 0, 0
    while i < len(words) - n + 1:
        g = " ".join(words[i:i + n])
        if g in seen:
            chars += len(g)
            i += n
        else:
            seen.add(g)
            i += 1
    return chars


def gopher_repetition(text: str, words: list[str]) -> str | None:
    L = max(len(text), 1)
    paras = PARA_SPLIT.split(text.strip())
    n, c = _dups(paras)
    if n / max(len(paras), 1) > 0.30:
        return "gopher_rep:dup_para_frac"
    if c / L > 0.20:
        return "gopher_rep:dup_para_char_frac"
    lines = LINE_SPLIT.split(text)
    n, c = _dups(lines)
    if n / max(len(lines), 1) > 0.30:
        return "gopher_rep:dup_line_frac"
    if c / L > 0.20:
        return "gopher_rep:dup_line_char_frac"
    for k, thr in ((2, 0.20), (3, 0.18), (4, 0.16)):
        if _top_ngram_chars(words, k) / L > thr:
            return f"gopher_rep:top_{k}gram"
    for k, thr in ((5, 0.15), (6, 0.14), (7, 0.13), (8, 0.12), (9, 0.11), (10, 0.10)):
        if _all_dup_ngram_chars(words, k) / L > thr:
            return f"gopher_rep:dup_{k}gram"
    return None


# -------------------------------------------------------------------------------------------- Gopher quality
def gopher_quality(text: str, words: list[str]) -> str | None:
    nonsym = [w for w in words if w not in PUNCT]
    n = len(nonsym)
    if n < 50:
        return "gopher_q:too_few_words"
    if n > 100_000:
        return "gopher_q:too_many_words"
    avg = sum(map(len, nonsym)) / n
    if avg < 3 or avg > 10:
        return "gopher_q:mean_word_length"
    if text.count("#") / n > 0.1:
        return "gopher_q:hash_ratio"
    if (text.count("...") + text.count("…")) / n > 0.1:
        return "gopher_q:ellipsis_ratio"
    lines = text.splitlines()
    if lines:
        if sum(l.lstrip().startswith(BULLETS) for l in lines) / len(lines) > 0.9:
            return "gopher_q:bullet_lines"
        if sum(l.rstrip().endswith(("...", "…")) for l in lines) / len(lines) > 0.3:
            return "gopher_q:ellipsis_lines"
    if sum(any(ch.isalpha() for ch in w) for w in words) / max(len(words), 1) < 0.8:
        return "gopher_q:alpha_words"
    lw = {w.lower() for w in words}
    if len(STOP_WORDS & lw) < 2:
        return "gopher_q:stop_words"
    return None


# ------------------------------------------------------------------------------------------------------ C4
def c4_clean(text: str, filter_no_terminal_punct: bool) -> tuple[str | None, str | None]:
    """Returns (cleaned_text, None) or (None, reason). Line-level cleaning plus doc-level drops."""
    kept = []
    for line in text.splitlines():
        line = CITATION.sub("", line.strip())
        if not line:
            continue
        low = line.lower()
        if "lorem ipsum" in low:
            return None, "c4:lorem_ipsum"
        if "{" in line:
            return None, "c4:curly_bracket"
        ws = line.split()
        if any(len(w) > 1000 for w in ws):
            continue
        if filter_no_terminal_punct and (not line.endswith(TERMINAL) or line.endswith("...")):
            continue
        if len(ws) < 3:
            continue
        if "javascript" in low:
            continue
        if any(p in low for p in POLICY):
            continue
        kept.append(line)
    out = "\n".join(kept)
    if len(SENT_SPLIT.findall(out)) < 5:
        return None, "c4:too_few_sentences"
    if not out.strip():
        return None, "c4:empty_after_clean"
    return out, None


# ------------------------------------------------------------------------------------------------- FineWeb
def fineweb_quality(text: str, words: list[str]) -> str | None:
    lines = [l for l in text.split("\n") if l.strip()]
    if not lines:
        return "fineweb:empty"
    if sum(l.rstrip().endswith(TERMINAL) for l in lines) / len(lines) < 0.12:
        return "fineweb:line_punct_ratio"
    if sum(len(l) <= 30 for l in lines) / len(lines) > 0.67:
        return "fineweb:short_line_ratio"
    if _dups(lines)[1] / max(len(text.replace("\n", "")), 1) > 0.01:
        return "fineweb:char_dup_ratio"
    if text.count("\n") / max(len(words), 1) > 0.3:
        return "fineweb:list_ratio"
    return None


# --------------------------------------------------------------------------------------------- orchestration
def apply_filters(text: str, cfg: dict) -> tuple[str | None, str | None]:
    """Run the configured filters. Returns (kept_text, None) or (None, reason).

    FineWeb order is gopher_rep -> gopher_q -> C4 -> FineWeb on trafilatura text. WET text still contains
    navigation boilerplate (menus = many short duplicated lines), which makes the doc-level repetition rules
    reject good articles wholesale. With c4_first=True (default for WET) C4's line-level cleaning (drops
    lines with <3 words, javascript and cookie/policy lines) runs first, acting as a cheap boilerplate remover.
    """
    f = cfg["filters"]
    if f.get("c4", True) and f.get("c4_first", True):
        text, r = c4_clean(text, f.get("c4_filter_no_terminal_punct", False))
        if r:
            return None, r
    words = text.split()
    if f.get("gopher_repetition", True) and (r := gopher_repetition(text, words)):
        return None, r
    if f.get("gopher_quality", True) and (r := gopher_quality(text, words)):
        return None, r
    if f.get("c4", True) and not f.get("c4_first", True):
        text, r = c4_clean(text, f.get("c4_filter_no_terminal_punct", False))
        if r:
            return None, r
        words = text.split()
    if f.get("fineweb", True) and (r := fineweb_quality(text, words)):
        return None, r
    if f.get("pii_anonymize", True):
        text = EMAIL.sub("email@example.com", text)
        text = IPV4.sub("0.0.0.0", text)
    return text, None
