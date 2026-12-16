"""모델 다운로드 없이 돌아가는 검색 로직 테스트 (벡터 검색은 가짜로 대체)."""
from rag_lab.corpus import Paper
from rag_lab.evaluate import Question, abstention_cv, choose_threshold
from rag_lab.retrievers import BM25Retriever, CurrentLogicRetriever, HybridRetriever
from rag_lab.source_constants import load_default_kci_queries, load_factor_synonyms
from rag_lab.tokenize_ko import tokenize

PAPERS = [
    Paper("p1", "가치주 프리미엄과 저PBR 전략", "한국 주식시장에서 저PBR 가치주의 초과수익률을 분석한다."),
    Paper("p2", "배당수익률과 미래 주가수익률", "고배당 기업의 배당수익률이 미래 수익률을 예측하는지 검증한다."),
    Paper("p3", "주가 모멘텀과 수익률 반전", "과거 12개월 수익률 상위 종목의 모멘텀 효과를 살펴본다."),
    Paper("p4", "기업 지배구조와 기업가치", "ESG 평가와 지배구조가 기업가치에 미치는 영향."),
]


class FakeDense:
    """질문과 상관없이 고정된 순서를 돌려주는 가짜 벡터 검색."""

    name = "fake-dense"

    def __init__(self, order):
        self.order = order

    def search(self, query, top_n):
        return [(pid, 1.0 - i * 0.1) for i, pid in enumerate(self.order[:top_n])]


def test_source_constants_are_read_from_production_code():
    queries = load_default_kci_queries()
    syns = load_factor_synonyms()
    assert "가치주" in queries and len(queries) >= 40
    assert {"value", "dividend", "momentum"} <= set(syns)
    assert "배당" in syns["dividend"]


def test_tokenizer_strips_particles_and_lowercases():
    toks = tokenize("저PBR 가치주의 초과수익률은")
    assert "가치주" in toks and "pbr" in toks and "저" in toks
    assert "의" not in toks and "은" not in toks


def test_bm25_finds_exact_term():
    bm25 = BM25Retriever(PAPERS)
    assert bm25.search("배당수익률 높은 종목", 3)[0][0] == "p2"
    assert bm25.search("모멘텀", 3)[0][0] == "p3"


def test_current_logic_reorders_by_synonym_count_then_dense_order():
    dense = FakeDense(["p4", "p3", "p2", "p1"])
    current = CurrentLogicRetriever(PAPERS, dense, load_factor_synonyms())
    ranked = [pid for pid, _ in current.search("배당 많이 주는 종목", 4)]
    assert ranked[0] == "p2"  # '배당' 동의어가 들어간 유일한 문서
    # 동의어가 없는 질문이면 벡터 순서 그대로
    assert [pid for pid, _ in current.search("반도체 업황", 4)] == ["p4", "p3", "p2", "p1"]


def test_current_logic_substring_false_positive_is_reproduced():
    """'per' 같은 짧은 영문 동의어가 다른 단어 안에서도 잡히는 기존 동작을 그대로 재현한다."""
    papers = PAPERS + [Paper("p5", "Upper bound of returns", "We study performance persistence.")]
    dense = FakeDense(["p3", "p5", "p1"])
    current = CurrentLogicRetriever(papers, dense, load_factor_synonyms())
    ranked = [pid for pid, _ in current.search("저per 종목", 3)]
    assert ranked[0] == "p5"  # 'performance' 안의 'per' 때문에 위로 올라옴 (알려진 약점)


def test_hybrid_combines_both_lists():
    dense = FakeDense(["p4", "p1", "p2", "p3"])
    hybrid = HybridRetriever(dense, BM25Retriever(PAPERS), candidates=4)
    ranked = [pid for pid, _ in hybrid.search("배당수익률", 4)]
    assert ranked.index("p2") < ranked.index("p3")


def test_threshold_and_cross_validated_abstention():
    assert choose_threshold([(0.9, True), (0.8, True), (0.2, False), (0.1, False)]) == 0.8
    qs = [Question(f"q{i}", "", ["p1"] if i < 4 else [], i < 4) for i in range(8)]
    top1 = {f"q{i}": (0.9 if i < 4 else 0.1) for i in range(8)}
    result = abstention_cv(top1, qs)
    assert result["unanswerable_rejected"] == 1.0
    assert result["answerable_wrongly_rejected"] == 0.0
