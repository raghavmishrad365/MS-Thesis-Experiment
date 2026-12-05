"""Rule-based parser: ordered drivers and stated directions from a narrative; label extraction.

Rule-based parser, regex format check in the batch script, one retry, reliability reported on a
50-narrative manual validation subset before scoring. All rules live in configs/parser_rules.yaml; nothing is hard-coded.

How a narrative is read:
1. Each line is tested for a ranked item (rank number, then body) or, failing that, an
   unranked bullet item. Items are kept in order of appearance.
2. In the item body, the first direction word (from the two vocabularies) within the first
   direction_scan_words words fixes the direction. The text before it is the feature text.
3. The feature text is normalised (lower case, letters and digits only) and resolved to a
   canonical column name by longest-substring match against the canonical names, then the
   alias table. Unresolved names stay in the driver list as unrecognised drivers, so an
   invented feature is a hallucinated driver, not a format failure.
4. The format check passes when at least format_min_items items carry both a feature text and
   a direction. Lines with a feature but no direction are kept (they count as named drivers)
   but do not count toward the format check and are excluded from sign agreement.
5. Duplicate canonical features keep their first position; later repeats are dropped.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from thesis.data import EXPERIMENTS_DIR

RANKED = re.compile(r"^\s*\**\s*(?P<rank>\d{1,2})\s*[.):]\s*(?P<body>.+?)\s*$")
UNRANKED = re.compile(r"^\s*[-*\u2022]\s*(?P<body>.+?)\s*$")
WORD = re.compile(r"[A-Za-z]+")
SEPARATORS = ":-\u2013\u2014(,;*\"'` "
DIRECTION_SCAN_WORDS = 10


def normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def decode_escapes(value: str) -> str:
    """Turn backslash-u escape text from the rules file into the characters it names.

    The rules file writes dash characters as escapes (repository rule: no literal en or em dashes);
    regular expressions decode them on their own, plain strings need this helper.
    """
    if "\\" not in value:
        return value
    return value.encode("ascii", "backslashreplace").decode("unicode_escape")


def load_rules(path: Path | None = None) -> dict:
    path = path or EXPERIMENTS_DIR / "configs" / "parser_rules.yaml"
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@dataclass
class Item:
    position: int
    rank: int | None
    feature_text: str
    feature: str | None
    direction: int | None            # +1 increases, -1 decreases, None missing
    direction_word: str | None
    rest: str
    recognised_by: str | None = None  # canonical | alias | None
    ambiguous: bool = False


@dataclass
class Parsed:
    items: list[Item] = field(default_factory=list)
    n_items: int = 0                  # items with feature text and a direction (format-relevant)
    n_named: int = 0                  # distinct named drivers, recognised or not, in order
    n_recognised: int = 0
    format_ok: bool = False
    drivers: list[str] = field(default_factory=list)          # ordered, deduplicated canonical names (recognised only)
    named: list[str] = field(default_factory=list)            # ordered named drivers: canonical or raw text for unrecognised
    directions: dict = field(default_factory=dict)            # canonical -> +1/-1 (first occurrence with a direction)
    unrecognised: list[str] = field(default_factory=list)
    duplicates: int = 0
    issues: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "format_ok": self.format_ok,
            "n_items": self.n_items,
            "n_named": self.n_named,
            "n_recognised": self.n_recognised,
            "drivers": self.drivers,
            "named": self.named,
            "directions": self.directions,
            "unrecognised": self.unrecognised,
            "duplicates": self.duplicates,
            "issues": self.issues,
            "items": [
                {"position": it.position, "rank": it.rank, "feature_text": it.feature_text, "feature": it.feature,
                 "direction": it.direction, "direction_word": it.direction_word, "recognised_by": it.recognised_by,
                 "ambiguous": it.ambiguous, "rest": it.rest[:200]}
                for it in self.items
            ],
        }


class NarrativeParser:
    def __init__(self, dataset: str, features: list[str], rules: dict | None = None):
        self.rules = rules or load_rules()
        self.dataset = dataset
        self.features = list(features)
        self.canonical = {normalise(f): f for f in features}
        self.aliases = {normalise(k): v for k, v in (self.rules["aliases"].get(dataset) or {}).items()}
        self.direction = {}
        for word in self.rules["direction_words"]["increases"]:
            self.direction[word.lower()] = (+1, word)
        for word in self.rules["direction_words"]["decreases"]:
            self.direction[word.lower()] = (-1, word)
        self.format_min_items = int(self.rules["format_min_items"])
        self.scan_words = int(self.rules.get("direction_scan_words", DIRECTION_SCAN_WORDS))
        # Patterns from the rules file (the module constants are only the fallback for tests without a file).
        self.ranked = re.compile(self.rules.get("ranked_item_pattern", RANKED.pattern))
        self.unranked = re.compile(self.rules.get("unranked_item_pattern", UNRANKED.pattern))
        self.sep_pattern = re.compile(self.rules.get("feature_end_separator_pattern", r"[:\-(]"))
        self.strip_chars = decode_escapes(self.rules.get("strip_characters", SEPARATORS))
        self.max_feature_words = int(self.rules.get("max_feature_words", 8))

    # ---- feature resolution -------------------------------------------------------------
    def resolve(self, feature_text: str) -> tuple[str | None, str | None, bool]:
        """Return (canonical name or None, how it was recognised, ambiguous flag)."""
        text = re.sub(r"\([^)]*\)", " ", feature_text)      # drop parenthetical values
        key = normalise(text)
        if not key:
            return None, None, False
        if key in self.canonical:
            return self.canonical[key], "canonical", False
        if key in self.aliases:
            return self.aliases[key], "alias", False
        hits = []
        for table, how in ((self.canonical, "canonical"), (self.aliases, "alias")):
            for nk, canon in table.items():
                pos = key.find(nk)
                if pos >= 0:
                    hits.append((pos, -len(nk), canon, how))
        if not hits:
            return None, None, False
        hits.sort()
        # earliest start wins; among equal starts the longest match wins (sorted by -len)
        best = hits[0]
        distinct = {h[2] for h in hits if not (h[0] >= best[0] and h[0] < best[0] - best[1])}
        distinct.discard(best[2])
        return best[2], best[3], len(distinct) > 0

    # ---- one line -----------------------------------------------------------------------
    def parse_body(self, body: str, position: int, rank: int | None) -> Item | None:
        words = list(WORD.finditer(body))
        direction = None
        direction_word = None
        cut = None
        for i, m in enumerate(words[: self.scan_words]):
            w = m.group(0).lower()
            if w in self.direction:
                direction, direction_word = self.direction[w]
                cut = m.start()
                rest = body[m.end():]
                break
        if cut is None:
            # no direction: the whole body up to the first separator is the feature text
            m = self.sep_pattern.search(body)
            feature_text = body[: m.start()] if m else body
            rest = body[m.end():] if m else ""
        else:
            feature_text = body[:cut]
            rest = body[cut + len(direction_word):] if direction_word else rest
        feature_text = feature_text.strip(self.strip_chars).strip()
        if not feature_text:
            return None
        if len(WORD.findall(feature_text)) > self.max_feature_words:
            return None                                  # a sentence, not a feature label
        feature, how, ambiguous = self.resolve(feature_text)
        return Item(position, rank, feature_text, feature, direction, direction_word, rest.strip(), how, ambiguous)

    # ---- whole narrative -----------------------------------------------------------------
    def parse(self, text: str) -> Parsed:
        out = Parsed()
        position = 0
        for raw_line in (text or "").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            m = self.ranked.match(line)
            rank = None
            if m:
                rank = int(m.group("rank"))
                body = m.group("body")
            else:
                m = self.unranked.match(line)
                if not m:
                    continue
                body = m.group("body")
            item = self.parse_body(body, position, rank)
            if item is None:
                continue
            position += 1
            out.items.append(item)

        seen = set()
        for it in out.items:
            if it.direction is not None:
                out.n_items += 1
            key = it.feature or ("?" + normalise(it.feature_text))
            if key in seen:
                out.duplicates += 1
                continue
            seen.add(key)
            if it.feature:
                out.drivers.append(it.feature)
                out.named.append(it.feature)
                if it.direction is not None and it.feature not in out.directions:
                    out.directions[it.feature] = it.direction
            else:
                out.named.append(it.feature_text)
                out.unrecognised.append(it.feature_text)
            if it.ambiguous:
                out.issues.append(f"ambiguous feature text: {it.feature_text}")
        out.n_named = len(out.named)
        out.n_recognised = len(out.drivers)
        out.format_ok = out.n_items >= self.format_min_items
        if not out.format_ok:
            out.issues.append(f"format: {out.n_items} items with a direction, minimum {self.format_min_items}")
        ranks = [it.rank for it in out.items if it.rank is not None]
        if ranks and ranks != sorted(ranks):
            out.issues.append("ranks out of order")
        return out


class LabelParser:
    """Label extraction (rules v0.2): the answer line decides; later mentions are reasoning.

    1. A line matching answer_line_pattern ("Prediction: <answer>") decides; the answer must contain
       exactly one allowed label (longest phrase consumed first).
    2. Otherwise the first line containing exactly one allowed label decides (fallback 1).
    3. Otherwise, if the whole text contains exactly one distinct label, it decides (fallback 2).
    4. Otherwise a label format failure.
    """

    def __init__(self, options: list[str], rules: dict | None = None):
        self.rules = rules or load_rules()
        self.options = list(options)
        lm = self.rules["label_matching"]
        flags = re.IGNORECASE if lm["case_insensitive"] else 0
        self.patterns = [(o, re.compile(r"(?<![A-Za-z])" + re.escape(o) + r"(?![A-Za-z])", flags))
                         for o in sorted(self.options, key=len, reverse=True)]
        self.answer_line = re.compile(lm["answer_line_pattern"], flags) if lm.get("answer_line_pattern") else None
        self.fallback_line = bool(lm.get("fallback_first_line_with_single_label", True))
        self.fallback_text = bool(lm.get("fallback_whole_text_single_label", True))

    def labels_in(self, text: str) -> list[str]:
        work = text or ""
        found = []
        for option, pat in self.patterns:
            if pat.search(work):
                found.append(option)
                work = pat.sub(" ", work)
        return found

    def parse(self, text: str) -> dict:
        lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
        if self.answer_line is not None:
            for ln in lines:
                m = self.answer_line.match(ln)
                if m:
                    found = self.labels_in(m.group("answer"))
                    if len(found) == 1:
                        return {"format_ok": True, "label": found[0], "found": found, "rule": "answer_line"}
                    return {"format_ok": False, "label": None, "found": found, "rule": "answer_line"}
        if self.fallback_line:
            for ln in lines:
                found = self.labels_in(ln)
                if len(found) == 1:
                    return {"format_ok": True, "label": found[0], "found": found, "rule": "first_line_with_single_label"}
                if len(found) > 1:
                    break
        found = self.labels_in(text or "")
        if self.fallback_text and len(found) == 1:
            return {"format_ok": True, "label": found[0], "found": found, "rule": "whole_text_single_label"}
        return {"format_ok": False, "label": None, "found": found, "rule": None}
