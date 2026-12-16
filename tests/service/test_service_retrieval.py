"""운영 검색 경로(backend/fastapi_app) 단위 테스트. 모델·ChromaDB·OpenAI 없이 돈다."""
import asyncio

import pytest

import backend.fastapi_app.services.recommender as rec_mod
from backend.fastapi_app.rag.retriever import ChromaVectorStore, assess_evidence, collapse_chunk_hits
from backend.fastapi_app.services.recommender import (
    INSUFFICIENT_EVIDENCE_MESSAGE,
    QuantRecommender,
    contains_term,
)
from backend.fastapi_app.services.financial_repo import MockFinancialRepo


# ---------------------------------------------------------------- 단어 경계 동의어 매칭
@pytest.mark.parametrize("text,term,expected", [
    ("per 10배 이하 종목", "per", True),
    ("저per 종목", "per", True),  # 한글 접두어 뒤의 영문 약어
    ("past performance predicts returns", "per", False),
    ("upper bound", "per", False),
    ("esg를 잘하는 기업", "esg", True),
    ("가치주 찾아줘", "가치", True),
    ("가치 투자", "가치", True),
    ("기업가치가 높은 회사", "가치", False),
    ("저변동성 종목", "변동성", True),
    ("고배당주", "배당", True),
    ("최고배당", "배당", False),  # '최고' 의 '고' 는 접두어가 아님
    ("재무 안정성", "안정", True),
    ("불안정한 시장", "안정", False),
])
def test_contains_term(text, term, expected):
    assert contains_term(text, term) is expected


def _rec(vector_store=None, llm=None):
    return QuantRecommender(vector_store=vector_store, financial_repo=MockFinancialRepo(), llm_client=llm)


def test_factor_extraction_uses_word_boundaries():
    r = _rec()
    assert "value" not in r._extract_canonical_factors("모멘텀 전략의 past performance 분석")
    assert "value" not in r._extract_canonical_factors("지배구조가 기업가치에 미치는 영향")
    assert "governance" in r._extract_canonical_factors("지배구조가 기업가치에 미치는 영향")
    assert "value" in r._extract_canonical_factors("저PBR 가치주 추천")


# ---------------------------------------------------------------- 논문 단위 합치기
def _hits():
    ids = ["W1#3", "W2#0", "W1#0", "W3#5", "W2#7"]
    docs = ["A > 3. Data\nbody1", "B\nabs", "A\nabs", "C > Results\nbody3", "B > Method\nbody2"]
    metas = [
        {"paper_id": "W1", "title": "A", "section": "3. Data", "role": "data", "year": 2020},
        {"paper_id": "W2", "title": "B", "section": "abstract", "role": "abstract", "year": 0},
        {"paper_id": "W1", "title": "A", "section": "abstract", "role": "abstract", "year": 2020},
        None,  # 메타데이터가 없어도 청크 id 에서 논문 id 를 얻는다
        {"paper_id": "W2", "title": "B", "section": "Method", "role": "method", "year": 0},
    ]
    dists = [0.20, 0.25, 0.30, 0.40, 0.45]
    return ids, docs, metas, dists


def test_collapse_keeps_best_chunk_per_paper_in_score_order():
    papers = collapse_chunk_hits(*_hits(), top_papers=10)
    assert [p["paper_id"] for p in papers] == ["W1", "W2", "W3"]
    assert papers[0]["chunk_id"] == "W1#3" and papers[0]["section"] == "3. Data"
    assert papers[1]["chunk_id"] == "W2#0"
    assert papers[0]["score"] == pytest.approx(0.80)
    assert papers[1]["year"] is None  # 0 은 '연도 없음'
    assert papers[2]["title"] == ""


def test_collapse_respects_top_papers_and_handles_empty():
    assert len(collapse_chunk_hits(*_hits(), top_papers=2)) == 2
    assert collapse_chunk_hits([], [], [], [], top_papers=5) == []


def test_collapse_prefers_higher_score_even_if_later():
    papers = collapse_chunk_hits(["W1#1", "W1#2"], ["x", "y"], [{"paper_id": "W1"}, {"paper_id": "W1"}],
                                 [0.5, 0.1], top_papers=5)
    assert papers[0]["chunk_id"] == "W1#2"


# ---------------------------------------------------------------- 근거 부족 문턱
def test_assess_evidence_threshold():
    assert assess_evidence([{"score": 0.70}], 0.63)
    assert assess_evidence([{"score": 0.63}], 0.63)
    assert not assess_evidence([{"score": 0.6299}], 0.63)
    assert not assess_evidence([], 0.63)


def test_default_threshold_is_063(monkeypatch):
    import importlib

    from shared.utils import model_config

    monkeypatch.delenv("EVIDENCE_MIN_SCORE", raising=False)
    assert importlib.reload(model_config).EVIDENCE_MIN_SCORE == 0.63


# ---------------------------------------------------------------- 리트리버 결과 형식
class FakeCollection:
    def __init__(self, hits):
        self.hits = hits
        self.calls = []

    def query(self, query_embeddings, n_results, where=None):
        self.calls.append((n_results, where))
        ids, docs, metas, dists = self.hits
        return {"ids": [ids[:n_results]], "documents": [docs[:n_results]],
                "metadatas": [metas[:n_results]], "distances": [dists[:n_results]]}


def _store(collection, name="paper_sections_bge_m3"):
    store = object.__new__(ChromaVectorStore)  # 실제 서버에 연결하지 않는다
    store.host, store.port, store.collection_name = "x", 0, name
    store.has_completeness = name == "paper_strategies"
    store._client, store._collection = object(), collection
    return store


def test_search_evidence_format():
    col = FakeCollection(_hits())
    papers = asyncio.run(_store(col).search_evidence_async([0.1, 0.2], n_chunks=30, top_papers=5))
    assert col.calls == [(30, None)]
    assert set(papers[0]) == {"paper_id", "chunk_id", "title", "section", "role", "year", "venue",
                              "doi", "url", "score", "text"}
    assert [p["paper_id"] for p in papers] == ["W1", "W2", "W3"]


def test_search_evidence_empty_vector_or_disconnected():
    assert asyncio.run(_store(FakeCollection(_hits())).search_evidence_async([], 30, 5)) == []
    store = _store(None)
    store._connect = lambda: None
    assert asyncio.run(store.search_evidence_async([0.1], 30, 5)) == []


def test_section_collection_searches_without_completeness_filter():
    col = FakeCollection(_hits())
    asyncio.run(_store(col).search_papers_async([0.1], n_results=3, min_completeness=80.0))
    assert col.calls == [(3, None)]


# ---------------------------------------------------------------- 추천 흐름: 근거 부족 / 충분
class FakeVectorStore:
    def __init__(self, papers):
        self.papers = papers

    async def search_evidence_async(self, query_embedding, n_chunks, top_papers):
        return self.papers[:top_papers]


class ExplodingLLM:
    """LLM 단계를 끈 상태에서 호출되면 실패시킨다."""

    class chat:
        class completions:
            @staticmethod
            async def create(**kw):
                raise AssertionError("LLM 이 호출되면 안 됨")


def _paper(score, title="Value premium in Korea", section="4. Results"):
    return {"paper_id": "W9", "chunk_id": "W9#4", "title": title, "section": section, "role": "results",
            "year": 2019, "venue": "J", "doi": "", "url": "https://example.org/w9", "score": score,
            "text": f"{title} > {section}\nLow PBR stocks earn higher returns in the KOSPI sample."}


def test_insufficient_evidence_keeps_rule_based_stocks(monkeypatch):
    monkeypatch.setattr(rec_mod, "LLM_EXPLANATION", False)
    monkeypatch.setattr(rec_mod, "EMBEDDING_BACKEND", "bge-m3")
    r = _rec(FakeVectorStore([_paper(0.40)]), ExplodingLLM())
    results, ev = asyncio.run(r.generate_recommendation_with_evidence("저PBR 가치주 추천해줘", [0.1], top_n=3))
    assert ev["status"] == "insufficient" and ev["papers"] == [] and ev["top_score"] == pytest.approx(0.40)
    assert ev["message"] == INSUFFICIENT_EVIDENCE_MESSAGE
    assert results, "근거가 부족해도 재무 규칙 후보는 돌려준다"
    assert all(x.why_this_stock.paper_basis == INSUFFICIENT_EVIDENCE_MESSAGE for x in results)
    assert all(not any("example.org" in e.source for e in x.evidence) for x in results)


def test_sufficient_evidence_passes_paper_quote_and_link(monkeypatch):
    monkeypatch.setattr(rec_mod, "LLM_EXPLANATION", False)
    monkeypatch.setattr(rec_mod, "EMBEDDING_BACKEND", "bge-m3")
    r = _rec(FakeVectorStore([_paper(0.80)]), ExplodingLLM())
    results, ev = asyncio.run(r.generate_recommendation_with_evidence("저PBR 가치주 추천해줘", [0.1], top_n=3))
    assert ev["status"] == "ok" and ev["papers"][0]["paper_id"] == "W9"
    first = results[0]
    assert first.matched_strategies == ["Value premium in Korea"]
    assert first.evidence[0].source.startswith("Value premium in Korea > 4. Results")
    assert first.evidence[0].source.endswith("https://example.org/w9")
    assert first.evidence[0].claim.startswith("Low PBR stocks")  # '제목 > 섹션' 머리줄은 인용에서 뺀다


def test_llm_prompt_contains_section_evidence(monkeypatch):
    monkeypatch.setattr(rec_mod, "LLM_EXPLANATION", True)
    monkeypatch.setattr(rec_mod, "EMBEDDING_BACKEND", "bge-m3")
    seen = {}

    class CapturingLLM:
        class chat:
            class completions:
                @staticmethod
                async def create(**kw):
                    seen["prompt"] = kw["messages"][0]["content"]
                    raise RuntimeError("stop")  # 응답은 필요 없다: 폴백 문장으로 끝난다

    r = _rec(FakeVectorStore([_paper(0.80)]), CapturingLLM())
    asyncio.run(r.generate_recommendation_with_evidence("저PBR 가치주 추천해줘", [0.1], top_n=3))
    assert "[1] Value premium in Korea > 4. Results" in seen["prompt"]
    assert "Low PBR stocks" in seen["prompt"]

    r = _rec(FakeVectorStore([_paper(0.30)]), CapturingLLM())
    asyncio.run(r.generate_recommendation_with_evidence("저PBR 가치주 추천해줘", [0.1], top_n=3))
    assert "No sufficiently related paper" in seen["prompt"]
