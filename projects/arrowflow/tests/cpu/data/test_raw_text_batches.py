"""Raw-text offline batches preserve the singleton bake's token and rejection policy."""

import random

import numpy as np
import pyarrow as pa
import pytest
from datasets import Dataset
from multiprocess import get_start_method
from tokenizers import AddedToken, Regex, Tokenizer, models, normalizers, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast

from halo.data.collators.packing import DataCollatorWithPacking
from halo.data.pipeline.coordinated_map import _inherited_map, coordinated_map, coordinated_pack
from halo.data.pipeline.map_cache_key import CACHE_KEY_ATTR
from halo.data.pipeline.rejected_rows import is_valid_example
from halo.data.pipeline.text_pieces import _GRAMMARS, encode_documents, piece_boundaries
from halo.data.pipeline.text_rows import build_text_batch_processor, build_text_row_processor, supports_text_batches
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import _raw_text_validity, tokenize_dataset
from scripts.benchmarks.reference.preparation import digest_rows


@pytest.mark.parametrize("truncate", [False, True])
@pytest.mark.parametrize("append_eos", [False, True])
def test_batch_matches_single_documents(truncate, append_eos):
    backend = Tokenizer(models.WordLevel({"<unk>": 0, "<eos>": 1, "a": 2, "é": 3}, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", eos_token="<eos>")
    rng = random.Random(47)
    texts = [None, "", 123, "   ", "é", "a a a", "a a a a", "a " * 2000, "🚀"]
    texts.extend(" ".join(rng.choices(["a", "é", "猫"], k=rng.randrange(12))) for _ in range(97))
    options = {
        "tokenizer": tokenizer,
        "max_length": 4,
        "text_field": "body",
        "append_eos": append_eos,
        "truncate": truncate,
    }
    single = build_text_row_processor(**options)
    assert supports_text_batches(tokenizer)
    batch = build_text_batch_processor(**options)
    for offset in range(0, len(texts), 32):
        values = texts[offset : offset + 32]
        expected = [single({"body": text}) for text in values]
        actual = batch({"body": values})
        assert actual.to_pylist() == expected
        tokens, masks = (c.chunk(0) for c in actual.columns)
        assert tokens.type == pa.list_(pa.int32()) and masks.type == pa.list_(pa.int8())
        assert tokens.buffers()[1].address == masks.buffers()[1].address
        assert _raw_text_validity(actual) == [is_valid_example(row) for row in expected]
    assert batch({"body": [None, ""]}).to_pydict() == {"input_ids": [[0], [0]], "attention_mask": [[0], [0]]}


def test_only_unmodified_tokenizer_contract_uses_native_batches():
    class CustomTokenizer(PreTrainedTokenizerFast):
        def __call__(self, text, **kwargs):
            return super().__call__("a " + text, **kwargs)

    backend = Tokenizer(models.WordLevel({"<unk>": 0, "<eos>": 1, "a": 2}, unk_token="<unk>"))
    custom = CustomTokenizer(tokenizer_object=backend, unk_token="<unk>")
    assert not supports_text_batches(custom)
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>")
    assert supports_text_batches(tokenizer)
    tokenizer.backend_tokenizer.enable_padding(length=8)
    assert not supports_text_batches(tokenizer)
    tokenizer.backend_tokenizer.no_padding()
    tokenizer.backend_tokenizer.enable_truncation(3)
    assert not supports_text_batches(tokenizer)
    tokenizer.backend_tokenizer.no_truncation()
    tokenizer.split_special_tokens = True
    assert not supports_text_batches(tokenizer)


def test_readonly_transport_preserves_map_identity_and_scope(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "first"))
    source = Dataset.from_dict({"x": list(range(20))})
    prior = _inherited_map.get()

    def twice(row):
        return {"y": 2 * row["x"]}

    ordinary = coordinated_map(source, twice, num_proc=2)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "second"))
    shared = coordinated_map(source, twice, num_proc=2, inherit_readonly=True)
    assert shared.to_dict() == ordinary.to_dict()
    assert getattr(shared, CACHE_KEY_ATTR) == getattr(ordinary, CACHE_KEY_ATTR)

    def scoped(row):
        return {"active": _inherited_map.get() is not None}

    inspection = coordinated_map(source, scoped, num_proc=2, inherit_readonly=True)
    assert list(inspection["active"]) == [get_start_method() == "fork"] * len(source)
    assert _inherited_map.get() is prior
    with pytest.raises(TypeError, match="keep_in_memory"):
        coordinated_map(source, twice, num_proc=2, inherit_readonly=True, keep_in_memory=True)
    assert _inherited_map.get() is prior


def test_zero_ids_and_rejections_are_distinct():
    backend = Tokenizer(models.WordLevel({"<unk>": 0, "a": 1}, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>")
    make = build_text_batch_processor(tokenizer, 4, "text", True, False)
    assert make({"text": []}).num_rows == 0
    rows = make({"text": ["unseen", None, "  ", "a", "", "missing"]})
    assert rows["input_ids"].to_pylist() == [[0], [0], [], [1], [0], [0]]
    assert rows["attention_mask"].to_pylist() == [[1], [0], [], [1], [0], [1]]
    assert _raw_text_validity(rows) == [True, False, False, True, False, True]


def test_sliced_chunk_validity_matches_raw_text_oracle():
    masks = pa.array([[1, 1], [], [0], [1], [1, 1, 1], []], type=pa.list_(pa.int8()))
    chunks = pa.chunked_array([masks.slice(1, 3), masks.slice(4)])
    table = pa.table({"attention_mask": chunks})
    expected = [is_valid_example({"input_ids": [0] * len(m), "attention_mask": m}) for m in chunks.to_pylist()]
    assert _raw_text_validity(table) == expected


@pytest.mark.parametrize("workers", [1, 2])
def test_bake_matches_scalar_map_and_collator(workers, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    backend = Tokenizer(models.WordLevel({"<unk>": 0, "<eos>": 1, "a": 2, "b": 3}, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<eos>", pad_token="<unk>")
    values = [None] * 65 + ["a", "b b", "a b", "a " * 18, "a", "", "é", "   "] * 16
    source = Dataset.from_dict({"text": values, "labels": [123] * len(values)})
    config = PreprocessingConfig(
        model_name_or_path="test", mode="text", pack_sequences=True, max_length=8, num_proc=workers
    )
    actual = tokenize_dataset(source, tokenizer, config)
    expected = source.map(
        build_text_row_processor(tokenizer, 8, truncate=False), remove_columns=source.column_names
    ).filter(is_valid_example)
    assert expected.features == actual.features
    assert actual.to_dict() == expected.to_dict()
    stock = coordinated_pack(expected, 8, num_proc=workers)
    candidate = coordinated_pack(actual, 8, num_proc=workers)
    assert stock.to_dict() == candidate.to_dict()
    collate = DataCollatorWithPacking(tokenizer)
    stock_batch = collate([stock[0], stock[-1]])
    candidate_batch = collate([candidate[0], candidate[-1]])
    assert stock_batch.keys() == candidate_batch.keys()
    for field in stock_batch:
        assert stock_batch[field].equal(candidate_batch[field])
    with pytest.raises(ValueError, match="Every example"):
        tokenize_dataset(source.select(range(32)), tokenizer, config)


def test_literal_corpus_contract_and_corrupt_digest(tmp_path, monkeypatch):
    """Check IDs and EOS directly and prove that equal shape and token count do not imply integrity."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    backend = Tokenizer(models.WordLevel({"<unk>": 0, "<eos>": 1, "a": 2, "b": 3}, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<eos>")
    source = Dataset.from_dict({"text": ["a b a", "", None, "   ", "b", "é a"]})
    config = PreprocessingConfig(
        model_name_or_path="test", mode="text", max_length=3, pack_sequences=False, num_proc=1
    )
    actual = tokenize_dataset(source, tokenizer, config)
    ids = [[2, 3, 1], [1], [3, 1], [0, 2, 1]]
    expected = Dataset.from_dict({"input_ids": ids, "attention_mask": [[1] * len(row) for row in ids]})
    assert actual.to_dict() == expected.to_dict()
    columns = ["input_ids", "attention_mask"]
    expected_digest = digest_rows(expected, columns)
    assert digest_rows(actual, columns) == expected_digest
    corrupt = expected.map(lambda row, i: {"input_ids": [3, 2, 1] if i == 0 else row["input_ids"]}, with_indices=True)
    wrong = digest_rows(corrupt, columns)
    assert wrong["tokens"] == expected_digest["tokens"]
    assert wrong["batch_digests"] != expected_digest["batch_digests"]


def _example_bpe(pattern=None, marker=False, **options):
    """Real merges include a space, a punctuation/newline pair, and a marker crossing."""
    if marker:
        alphabet = list("▁>.-abc") + [f"<0x{i:02X}>" for i in range(256)]
        merges = [("▁", "a"), ("a", "b"), (">", "▁")]
        options["byte_fallback"] = True
    else:
        alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
        merges = [("Ġ", "a"), ("a", "b"), (".", "Ċ"), ("Ġa", "b")]
    vocab = {token: i for i, token in enumerate(alphabet + [a + b for a, b in merges])}
    backend = Tokenizer(models.BPE(vocab, merges, **options))
    if marker:
        backend.normalizer = normalizers.Replace(" ", "▁")
        backend.pre_tokenizer = pre_tokenizers.Split(" ", "merged_with_previous")
    else:
        backend.pre_tokenizer = pre_tokenizers.Sequence(
            [
                pre_tokenizers.Split(Regex(pattern), "isolated"),
                pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
            ]
        )
    backend.add_special_tokens(["<eos>"])
    return backend


def _repeated_texts(backend):
    rng = random.Random(735)
    words = [
        "a",
        "ab",
        "abc",
        "USA",
        "Aaaa",
        "aC",
        "he's",
        "a.\nb",
        "ab\r\nX?",
        "A\n",
        "a.\n/b",
        "<eos>",
        "1",
        "🇮🇳",
        "é",
        "e\u0301",
        "中",
        "👩🏿‍🎓",
        "Ġ",
        "च",
        "\u0301",
        "hello's",
        "1.2",
        "abcd",
        "x:y",
        "ß",
        "行",
        "é,",
        "1e-3",
    ]
    rows = [" ".join(rng.choices(words, k=20)) for _ in range(43)]
    rows.extend(
        [
            "a> a",
            "> b",
            "ab  a",
            "a  ",
            "a\t a",
            " a",
            "ab\n a",
            "ab▁ a",
            "abc\u00a0 a",
            "a a a a ",
            "\x00",
            "a.!\r\nA,B",
        ]
    )
    rows.extend("ab " + t.content + " ab" for t in backend.get_added_tokens_decoder().values())
    return rows


@pytest.mark.parametrize("structure", [*sorted(_GRAMMARS), None])
def test_distinct_bpe_inputs_restore_every_occurrence(structure):
    backend = _example_bpe(structure, marker=structure is None)
    boundaries = piece_boundaries(backend)
    assert boundaries == ("▁>" if structure is None else "Ġ")
    rows = _repeated_texts(backend)
    if structure is not None:
        backend.normalizer = normalizers.NFC()
        assert piece_boundaries(backend) == boundaries
    # Interleave repeated words, singletons, added tokens and rows that require whole-document encoding.
    for values in (rows, list(reversed(rows))):
        got = encode_documents(backend, values, boundaries)
        assert all(isinstance(x, np.ndarray) for x in got)
        assert [x.tolist() for x in got] == [backend.encode(s, add_special_tokens=False).ids for s in values]
    wrapper = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<eos>")
    for cap, append, truncate in [(1, True, True), (7, True, True), (4, False, True), (9, True, False)]:
        one = build_text_row_processor(wrapper, cap, "body", append, truncate)
        many = build_text_batch_processor(wrapper, cap, "body", append, truncate)
        values = [None, *rows, "", 4, *rows[:2]]
        expected = [one({"body": s}) for s in values]
        actual = many({"body": values})
        assert actual.to_pylist() == expected
        assert _raw_text_validity(actual) == [is_valid_example(row) for row in expected]


def test_unknown_bpe_rules_use_whole_documents():
    pattern = sorted(_GRAMMARS)[0]
    assert piece_boundaries(_example_bpe(r"[a-z]+ [a-z]+")) is None
    assert piece_boundaries(_example_bpe(pattern, dropout=0.2)) is None
    for added in (
        AddedToken("<two words>"),
        AddedToken("a"),
        AddedToken("<b>", rstrip=True),
        AddedToken("[c]", single_word=True),
    ):
        backend = _example_bpe(pattern)
        backend.add_tokens([added])
        assert piece_boundaries(backend) is None
    backend = _example_bpe(pattern)
    backend.normalizer = normalizers.Lowercase()
    assert piece_boundaries(backend) is None
    backend.normalizer = None
    backend.post_processor = processors.TemplateProcessing(single="$A $A")
    assert piece_boundaries(backend) is None
    backend.post_processor = None
    assert piece_boundaries(backend) == "Ġ"
    texts = [f"a{i} b{i} c{i}" for i in range(245)]
    expected = [r.ids for r in backend.encode_batch_fast(texts, add_special_tokens=False)]
    assert encode_documents(backend, texts, "Ġ") == expected
    assert encode_documents(backend, texts, None) == expected


@pytest.mark.parametrize("workers", [1, 2])
def test_bpe_map_matches_scalar_across_batches(workers, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    backend = _example_bpe(sorted(_GRAMMARS)[0])
    wrapper = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<eos>")
    assert piece_boundaries(wrapper.backend_tokenizer) == "Ġ"
    values = ([None, "", *_repeated_texts(backend)] * 39) + ["a a b b"]
    source = Dataset.from_dict({"text": values})
    config = PreprocessingConfig(
        model_name_or_path="test", mode="text", pack_sequences=True, max_length=128, num_proc=workers
    )
    actual = tokenize_dataset(source, wrapper, config)
    one = build_text_row_processor(wrapper, 128, truncate=False)
    expected = [one({"text": text}) for text in values if text]
    assert actual.to_list() == expected
    assert actual.features["input_ids"].feature.dtype == "int32"
    assert actual.features["attention_mask"].feature.dtype == "int8"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
