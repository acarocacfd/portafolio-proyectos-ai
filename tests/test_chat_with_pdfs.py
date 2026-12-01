from types import SimpleNamespace

from chat_with_pdfs.ingestion import TextUnit, chunk_units, clean_text
from chat_with_pdfs.ollama import clean_model_output
from chat_with_pdfs.retrieval import reciprocal_rank_fusion, tokenize_lexical
from chat_with_pdfs.service import ChatPDFService


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return list(range(int(text)))

    def decode(self, values, skip_special_tokens=True):
        return " ".join(map(str, values))


def test_page_aware_chunking_preserves_overlap_and_metadata():
    chunks = chunk_units([TextUnit("guide.pdf", 3, "820")], FakeTokenizer(), 450, 80)
    assert len(chunks) == 2
    assert chunks[0].page == chunks[1].page == 3
    assert chunks[0].text.split()[-1] == "449"
    assert chunks[1].text.split()[0] == "370"


def test_rrf_rewards_items_found_by_both_retrievers():
    fused = reciprocal_rank_fusion([["dense", "both"], ["both", "lexical"]])
    assert fused[0][0] == "both"


def test_unicode_lexical_tokenization():
    assert tokenize_lexical("Recuperación híbrida: precisión") == [
        "recuperación",
        "híbrida",
        "precisión",
    ]


def test_service_builds_cited_grounded_prompt():
    retriever = SimpleNamespace(
        retrieve=lambda query: [
            {
                "text": "RAG retrieves evidence before generation.",
                "metadata": {"source": "guide.pdf", "page": 4},
                "score": 2.0,
            }
        ]
    )

    class FakeLLM:
        prompt = ""

        def rewrite_query(self, query, history):
            return query

        def generate(self, prompt, temperature=0.1, max_tokens=512):
            self.prompt = prompt
            return "It retrieves evidence [S1]."

    llm = FakeLLM()
    result = ChatPDFService(retriever, llm).ask("What is RAG?")
    assert "[S1] guide.pdf, página 4" in llm.prompt
    assert result["sources"][0]["page"] == 4
    assert result["answer"].endswith("[S1].")


def test_clean_text_removes_nulls_and_excess_whitespace():
    assert clean_text("a\x00   b\n\n\n\nc") == "a b\n\nc"


def test_model_output_keeps_only_final_channel():
    raw = "<|channel|>thought hidden reasoning <|channel|>final<|message|>Grounded answer [S1]."
    assert clean_model_output(raw) == "Grounded answer [S1]."

