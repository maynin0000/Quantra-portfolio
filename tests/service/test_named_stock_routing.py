"""종목명 바로 찾기: 종목명·코드가 단어로 있을 때만 바로 응답하고, 연구 질문은 논문 검색으로 보낸다."""
import asyncio

import pytest

import backend.fastapi_app.services.recommender as rec_mod
from backend.fastapi_app.services.financial_repo import MockFinancialRepo
from backend.fastapi_app.services.recommender import QuantRecommender, find_term_spans


class EmptyEvidence:
    async def search_evidence_async(self, query_embedding, n_chunks, top_papers):
        return []


def _rec():
    return QuantRecommender(vector_store=EmptyEvidence(), financial_repo=MockFinancialRepo(), llm_client=None)


def _named(query):
    return asyncio.run(_rec().search_named_stocks(query, 5))


# ---------------------------------------------------------------- 기존 종목명 동작 유지
@pytest.mark.parametrize("query,ticker", [
    ("삼성전자", "005930"),
    ("005930", "005930"),
    ("삼전 주가", "005930"),
    ("삼성전자를 분석해줘", "005930"),
    ("SK하이닉스 분석", "000660"),
    ("sk 하이닉스", "000660"),
    ("하이닉스", "000660"),
    ("NAVER", "035420"),
    ("네이버 주식", "035420"),
    ("KT&G", "033780"),
    ("KT", "030200"),
    ("현대차 어때", "005380"),
    ("삼성잔자", "005930"),  # 짧은 질문의 오타 보정
])
def test_named_stock_first_result(query, ticker):
    results = _named(query)
    assert results and results[0].ticker == ticker
    assert results[0].matched_strategies == ["직접 종목명 검색"]


def test_longer_name_wins_over_contained_short_name():
    # 예전에는 'SK하이닉스' 안의 'SK', 'LG화학' 안의 'LG' 도 함께 잡혔다
    assert [r.ticker for r in _named("SK하이닉스 분석") if r.matched_strategies == ["직접 종목명 검색"]] == ["000660"]
    assert [r.ticker for r in _named("LG화학 배당")] == ["051910"]


def test_comparison_and_condition_requests_still_work():
    assert [r.ticker for r in _named("삼성전자 vs SK하이닉스 비교")] == ["005930", "000660"]
    assert all(r.matched_strategies == ["종목 비교"] for r in _named("크래프톤이랑 NAVER 중에 뭐가 나아"))
    assert [r.matched_strategies for r in _named("삼성전자 저PBR 맞아?")] == [["종목 조건 분석"]]


# ---------------------------------------------------------------- 연구 질문은 가로채지 않는다
@pytest.mark.parametrize("query", [
    "요즘 IT·바이오 같은 성장주가 가치주보다 수익이 더 좋다던데 한국에서 실제로 비교해 본 논문 있어?",
    "공매도 제약 지수와 모멘텀 수익의 관계: 패자 종목이 주도하는가",
    "유가증권시장 저변동성 이상현상의 존재와 투자전략 수익성 검증",
    "금융위기 같은 유동성 위기 때 소형주·가치주 프리미엄 전략이 더 위험해져?",
    "ESG 공시 점수와 주가 폭락위험: NCSKEW·DUVOL 측정치",
    "태국 증시 소형주·가치주 연구에서 금융회사를 표본에서 빼지 않은 이유가 뭐야?",
    "2차전지 업종의 고PER 프리미엄과 이후 주가수익률",
    "완전한 전략이 있을까",  # '한전'(한국전력 별칭)이 띄어쓰기를 넘어 걸리면 안 된다
])
def test_research_questions_are_not_intercepted(query):
    assert _named(query) == []
    assert _rec()._match_stock_group(query) is None


def test_spans_respect_word_boundaries():
    assert find_term_spans("esg 공시와 ncskew 측정치", "sk") == []
    assert find_term_spans("sk 하이닉스 주가", "sk하이닉스") == [(0, 7)]
    assert find_term_spans("주가 005930 확인", "005930") == [(3, 9)]
    assert find_term_spans("1005930", "005930") == []


# ---------------------------------------------------------------- 업종·기업집단은 논문 검색 뒤 필터
@pytest.mark.parametrize("query,label", [
    ("반도체 관련주", "반도체"),
    ("은행주 추천", "금융"),
    ("2차전지 종목", "2차전지"),
    ("삼성 관련주", "삼성 계열사"),
    ("이재용 관련주", "삼성 계열사"),
    ("반도체", "반도체"),
])
def test_group_requests_go_through_paper_search_then_filter(monkeypatch, query, label):
    monkeypatch.setattr(rec_mod, "LLM_EXPLANATION", False)
    monkeypatch.setattr(rec_mod, "EMBEDDING_BACKEND", "bge-m3")
    r = _rec()
    assert asyncio.run(r.search_named_stocks(query, 5)) == []
    results, ev = asyncio.run(r.generate_recommendation_with_evidence(query, [0.1], 5))
    kind, group = r._match_stock_group(query)
    assert group["label"] == label and ev["stock_filter"] == label
    assert results and {x.ticker for x in results} <= set(group["tickers"])
