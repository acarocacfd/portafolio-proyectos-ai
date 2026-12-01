from types import SimpleNamespace

import pytest

from rag.app import chunk_text, evaluate_retrieval


class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        return list(range(int(text)))

    def decode(self, values, skip_special_tokens=True):
        return ",".join(map(str, values))


def test_chunking_uses_500_tokens_and_50_overlap():
    chunks = chunk_text("950", Tokenizer())
    assert len(chunks) == 2
    assert chunks[0].split(",")[-1] == "499"
    assert chunks[1].split(",")[0] == "450"
    assert chunks[1].split(",")[-1] == "949"


def test_evaluation_computes_hit_at_five():
    system = SimpleNamespace(retrieve=lambda query, top_k: [{"text": "The answer is Paris"}])
    result = evaluate_retrieval(system, [{"query": "capital?", "expected": "Paris"}])
    assert result["hit_rate@5"] == 1.0


def test_invalid_overlap_is_rejected():
    with pytest.raises(ValueError):
        chunk_text("10", Tokenizer(), chunk_size=5, overlap=5)

