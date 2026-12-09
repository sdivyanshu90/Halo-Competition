"""Raw-text offline batches preserve the singleton bake's token and rejection policy."""

import random

import pyarrow as pa
import pytest
from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from halo.data.collators.packing import DataCollatorWithPacking
from halo.data.pipeline.coordinated_map import coordinated_pack
from halo.data.pipeline.rejected_rows import is_valid_example
from halo.data.pipeline.text_rows import build_text_batch_processor, build_text_row_processor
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
    batch = build_text_batch_processor(**options)
    for offset in range(0, len(texts), 32):
        values = texts[offset : offset + 32]
        expected = [single({"body": text}) for text in values]
        actual = batch({"body": values})
        assert actual == {key: [row[key] for row in expected] for key in ("input_ids", "attention_mask")}
    assert batch({"body": [None, ""]}) == {"input_ids": [[0], [0]], "attention_mask": [[0], [0]]}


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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
