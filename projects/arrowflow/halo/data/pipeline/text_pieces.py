"""Dictionary encode independent BPE inputs inside one raw-text batch.

The dictionary describes input fragments, never documents, and has no lifetime beyond the call.
Each distinct fragment still goes through the backend BPE. A gather restores repetitions and order.
"""

import json
import re

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from tokenizers import models

# Each of these grammars consumes a space only at the start of a match or in a whitespace run.
# Split BEFORE an isolated space, keeping it with its right side. Never cut a whitespace run.
_CONTRACTIONS = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
_CASED = r"[^\r\n\p{L}\p{N}]?"
_UPPER = r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]"
_LOWER = r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]"
_MARKS = r" ?[^\s\p{L}\p{N}]+"
_END = r"|\s*[\r\n]+|\s+(?!\S)|\s+"


def _cased_grammar(ending, digits):
    lower = f"{_CASED}{_UPPER}*{_LOWER}+{ending}"
    upper = f"{_CASED}{_UPPER}+{_LOWER}*{ending}"
    return lower + "|" + upper + r"|\p{N}" + digits + "|" + _MARKS + r"[\r\n/]*" + _END


_GRAMMARS = {
    _CONTRACTIONS + "|" + _CASED + r"\p{L}+|\p{N}|" + _MARKS + r"[\r\n]*" + _END,
    _cased_grammar("", ""),
    _cased_grammar(_CONTRACTIONS + "?", "{1,3}"),
}
_RUN = re.compile(r"\s ")
# A strict subset with unambiguous isolated matches. Leave all other strings to the full backend.
_WORD = r"(?:[A-Z]*[a-z]+|[A-Z]+)"
_PUNCT = r"""[.,;:!?()/"'\-\]]*"""
_ASCII = re.compile(rf"({_WORD})({_PUNCT})(?:(\r?\n)(?:({_WORD})({_PUNCT}))?)?")
_SPACE = "Ġ"
_MARKER = "▁"


def _state(component):
    return json.loads(component.__getstate__()) if component is not None else None


def _marker_boundaries(backend) -> str | None:
    """Only a leading run of markers can merge freely. Exclude any other left context that can merge."""
    model = backend.model
    if model.ignore_merges or not model.byte_fallback:
        return None
    vocab = backend.get_vocab(with_added_tokens=False)
    if _MARKER not in vocab or not all(f"<0x{n:02X}>" in vocab for n in range(256)):
        return None
    blocked = set()
    for token in vocab:
        if _MARKER not in token:
            continue
        if _MARKER in token.lstrip(_MARKER):
            # A crossing token must begin with one literal ASCII symbol followed by a marker.
            left = token.split(_MARKER, 1)[0]
            if len(left) != 1 or not left.isascii() or not left.isprintable() or token.count(_MARKER) != 1:
                return None
            blocked.add(left)
    return "".join(sorted(blocked))


def piece_boundaries(backend) -> str | None:
    """Return the space representation followed by excluded left neighbors, or None for whole documents."""
    model = backend.model
    if (
        not isinstance(model, models.BPE)
        or model.dropout is not None
        or model.continuing_subword_prefix
        or model.end_of_word_suffix
    ):
        return None
    if backend.padding or backend.truncation:
        return None
    for token in backend.get_added_tokens_decoder().values():
        if (
            token.lstrip
            or token.rstrip
            or token.single_word
            or not token.content.startswith(("<", "["))
            or " " in token.content
            or _MARKER in token.content
        ):
            return None
    try:
        post = _state(backend.post_processor)
        norm = _state(backend.normalizer)
        pre = _state(backend.pre_tokenizer)
    except (ValueError, TypeError, RuntimeError):
        return None
    if post and post.get("type") != "ByteLevel":
        sequences = [s.get("Sequence", {}).get("id") for s in post.get("single", []) if "SpecialToken" not in s]
        if post.get("type") != "TemplateProcessing" or sequences != ["A"]:
            return None
    if not pre:
        return None
    if norm == {"type": "Replace", "pattern": {"String": " "}, "content": _MARKER} and pre == {
        "type": "Split",
        "pattern": {"String": " "},
        "behavior": "MergedWithPrevious",
        "invert": False,
    }:
        blocked = _marker_boundaries(backend)
        return _MARKER + blocked if blocked is not None else None
    if norm not in (None, {"type": "NFC"}) or pre.get("type") != "Sequence":
        return None
    parts = pre.get("pretokenizers", [])
    if len(parts) != 2:
        return None
    split, byte = parts
    if (
        split.get("type") == "Split"
        and split.get("behavior") == "Isolated"
        and split.get("invert") is False
        and split.get("pattern", {}).get("Regex") in _GRAMMARS
        and byte.get("type") == "ByteLevel"
        and byte.get("add_prefix_space") is False
        and byte.get("use_regex") is False
    ):
        return _SPACE
    return None


def _whole(backend, texts, step):
    rows = []
    for index in range(0, len(texts), step):
        encoded = backend.encode_batch_fast(texts[index : index + step], add_special_tokens=False)
        rows.extend(row.ids for row in encoded)
    if len(rows) != len(texts):
        raise ValueError("Batch tokenization returned a different number of inputs")
    return rows


def _encode_keys(backend, words, space):
    """Bypass regex matching only on literal ASCII where the exact match boundaries are known."""
    bpe = backend.model.tokenize
    result = []
    other = []
    for word in words:
        if space == _MARKER:
            if word.isascii() and word.isprintable() and "<" not in word and "[" not in word:
                result.append([token.id for token in bpe(space + word)])
                continue
        elif word.isascii():
            match = _ASCII.fullmatch(word)
            if match:
                first, middle, newline, second, end = match.groups()
                pieces = [space + first]
                if newline:
                    middle += "Ċ" if newline == "\n" else "čĊ"
                if middle:
                    pieces.append(middle)
                if second:
                    pieces.append(second)
                if end:
                    pieces.append(end)
                result.append([token.id for part in pieces for token in bpe(part)])
                continue
        other.append(" " + word)
        result.append(None)
    full = iter(_whole(backend, other, 4096))
    return [next(full) if part is None else part for part in result]


def _dictionary_batch(backend, texts, boundaries):
    heads, tails = [], []
    marker = boundaries.startswith(_MARKER)
    blocked = tuple(char + " " for char in boundaries[1:])
    for text in texts:
        if _RUN.search(text) or (marker and (_MARKER in text or any(s in text for s in blocked))):
            heads.append(text)
            tails.append(None)
        else:
            head, space, tail = text.partition(" ")
            heads.append(head)
            tails.append(tail if space else None)
    words = pc.split_pattern(pa.array(tails, type=pa.string()), pattern=" ")
    if len(words.values) < 2 * len(texts):
        return _whole(backend, texts, 32)
    index = pc.dictionary_encode(words.values)
    # A high-cardinality input has little to gain from dictionary encoding.
    if len(index.dictionary) * 2 >= len(words.values):
        return _whole(backend, texts, 32)
    distinct = index.dictionary.to_pylist()
    starts = _whole(backend, heads, 32)
    codes = pa.array(_encode_keys(backend, distinct, boundaries[0]), type=pa.list_(pa.int32()))
    expanded = pc.take(codes, index.indices)
    tail_ids = expanded.values.to_numpy()
    offsets = expanded.offsets.to_numpy()[words.offsets.to_numpy()]
    return [
        np.concatenate((np.asarray(start, dtype=np.int32), tail_ids[lo:hi]))
        for start, lo, hi in zip(starts, offsets[:-1], offsets[1:], strict=True)
    ]


def encode_documents(backend, texts, boundaries):
    """Limit temporary working sets for long documents or many distinct fragments."""
    if boundaries is None:
        return _whole(backend, texts, 32)
    rows = []
    start = chars = 0
    for i, text in enumerate(texts):
        if chars + len(text) > 4 * 1024**2:
            if start < i:
                rows.extend(_dictionary_batch(backend, texts[start:i], boundaries))
            start = i
            chars = 0
        if len(text) > 4 * 1024**2:
            rows.extend(_whole(backend, [text], 1))
            start = i + 1
        else:
            chars += len(text)
    if start < len(texts):
        rows.extend(_dictionary_batch(backend, texts[start:], boundaries))
    return rows
