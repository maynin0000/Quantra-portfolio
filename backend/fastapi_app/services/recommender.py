import asyncio
from difflib import SequenceMatcher
import json
import logging
import re
from typing import List, Tuple

from shared.schemas.financial import FinancialRawData
from shared.schemas.recommendation import Evidence, MatchResult, RecommendationResult, WhyThisStock
from shared.constants.stocks import SECTOR_STOCK_GROUPS, STOCK_PEER_GROUPS
from shared.utils.model_config import (
    EMBEDDING_BACKEND,
    EVIDENCE_MIN_SCORE,
    EVIDENCE_PAPERS,
    LLM_EXPLANATION,
    OPENAI_CHAT_MODEL,
    RETRIEVE_CHUNKS,
)
from backend.fastapi_app.rag.retriever import assess_evidence

logger = logging.getLogger(__name__)

INSUFFICIENT_EVIDENCE_MESSAGE = "관련 논문 근거가 부족합니다. 재무 지표 규칙으로만 고른 후보입니다."
# 키워드 폴백(예전 초록 경로)에서 한 번에 훑는 문서 수 상한. 매 요청 전체 컬렉션을 읽지 않게 한다.
LEXICAL_FALLBACK_LIMIT = 2000
_ASCII_WORD = re.compile(r"[0-9a-z]")
_WORD_CHAR = re.compile(r"[0-9a-z가-힣]")
# 한국어 용어 앞에 붙어도 같은 뜻으로 보는 접두어 (저변동성 → 변동성, 고배당 → 배당)
_KO_PREFIXES = ("저", "고")


def contains_term(text: str, term: str) -> bool:
    """용어가 '단어로' 들어 있는지 본다 (소문자 텍스트 기준).

    - 영문 용어는 앞뒤가 영숫자가 아니어야 한다: 'per' 는 'PER 10배' 에는 걸리고 'performance' 에는 안 걸린다.
      뒤에 한글 조사가 붙는 것('ESG를')은 허용한다.
    - 한글 용어는 앞이 글자가 아니어야 한다: '가치' 는 '가치주', '가치 투자' 에는 걸리고 '기업가치' 에는 안 걸린다.
      뒤에 조사·접미어가 붙는 것('배당을', '안정성')과 '저'·'고' 접두어('저변동성', '고배당')는 허용한다.
    """
    term = term.lower()
    if not term:
        return False
    start = text.find(term)
    while start != -1:
        end = start + len(term)
        before = text[start - 1] if start > 0 else ""
        after = text[end] if end < len(text) else ""
        if _ASCII_WORD.match(term[0]):
            ok = not _ASCII_WORD.match(before) and not _ASCII_WORD.match(after)
        else:
            ok = not _WORD_CHAR.match(before) or (
                before in _KO_PREFIXES and (start < 2 or not _WORD_CHAR.match(text[start - 2]))
            )
        if ok:
            return True
        start = text.find(term, start + 1)
    return False


_HANGUL = re.compile(r"[가-힣]")
# 업종·기업집단 단어 바로 뒤에 이런 말이 오면 '종목을 찾는 요청'으로 본다 ('반도체 관련주', '은행주 추천',
# '삼성 계열사'). 그렇지 않으면('금융위기 때…', '공매도 제약 지수') 연구 질문의 일부로 보고 필터로 쓰지 않는다.
STOCK_REQUEST_WORDS = ("주", "종목", "관련", "대장주", "테마", "계열", "추천", "주식")


def _is_ascii_word_char(ch: str) -> bool:
    return bool(ch) and bool(_ASCII_WORD.match(ch))


def stock_term_pattern(term: str) -> re.Pattern:
    """종목명·별칭·코드를 질문에서 찾는 정규식.

    - 영문·숫자로 시작/끝나면 앞/뒤가 영숫자가 아니어야 한다: 'sk' 는 'ncskew' 에, 'kt' 는 'ktx' 에 안 걸린다.
    - 한글로 시작하면 앞이 한글이 아니어야 한다 (뒤의 조사·'주'는 허용: '삼성전자를', '현대차주').
    - 영문과 한글이 바뀌는 자리에는 띄어쓰기를 허용한다: 'sk 하이닉스', 'lg 화학'.
    """
    term = term.lower().strip()
    pieces = []
    for i, ch in enumerate(term):
        if i and _is_ascii_word_char(term[i - 1]) != _is_ascii_word_char(ch) and (
            _HANGUL.match(ch) or _HANGUL.match(term[i - 1])
        ):
            pieces.append(r"\s*")
        pieces.append(re.escape(ch))
    head = r"(?<![0-9a-z])" if _is_ascii_word_char(term[0]) else r"(?<![가-힣])"
    tail = r"(?![0-9a-z])" if _is_ascii_word_char(term[-1]) else ""
    return re.compile(head + "".join(pieces) + tail)


def find_term_spans(text: str, term: str) -> list[tuple[int, int]]:
    if not term.strip():
        return []
    return [m.span() for m in stock_term_pattern(term).finditer(text.lower())]


def is_group_request(query: str, keyword: str) -> bool:
    """keyword 가 단어로 들어 있고, 그 바로 뒤(띄어쓰기 허용)에 요청 신호가 붙어 있는지."""
    q = query.lower()
    for _, end in find_term_spans(q, keyword):
        after = q[end:end + 8].lstrip()
        if after.startswith(STOCK_REQUEST_WORDS):
            return True
    return False


class QuantRecommender:
    GENERIC_GROUP_KEYWORDS = {"삼성", "현대", "한화", "포스코", "두산"}
    STOCK_ALIASES = {
        "005930": ["삼성전자", "삼전", "samsung전자", "samsungelectronics"],
        "000660": ["sk하이닉스", "하이닉스", "skhynix", "hynix"],
        "035420": ["네이버", "naver"],
        "033780": ["케이티앤지"],
        "373220": ["lg엔솔"],
        "207940": ["삼성바이오"],
        "005490": ["포스코홀딩스"],
        "015760": ["한전"],
        "036570": ["nc소프트"],
        "012450": ["한화에어로"],
        "047050": ["포스코인터"],
    }
    ENTITY_GROUPS = {
        "samsung": {
            "label": "삼성 계열사",
            "keywords": ["이재용", "삼성", "삼성그룹", "삼성계열", "삼성관련"],
            "tickers": ["005930", "028260", "207940", "006400", "018260"],
            "basis_date": "2026-06-25",
        },
        "sk": {
            "label": "SK 계열사",
            "keywords": ["최태원", "sk그룹", "sk계열", "sk관련"],
            "tickers": ["034730", "000660", "096770"],
            "basis_date": "2026-06-25",
        },
        "lg": {
            "label": "LG 계열사",
            "keywords": ["구광모", "lg그룹", "lg계열", "lg관련"],
            "tickers": ["003550", "066570", "051910", "373220"],
            "basis_date": "2026-06-25",
        },
        "hyundai_motor": {
            "label": "현대자동차그룹 계열사",
            "keywords": ["정의선", "현대", "현대차그룹", "현대자동차그룹", "현대관련"],
            "tickers": ["005380", "000270", "012330"],
            "basis_date": "2026-06-25",
        },
        "hanwha": {
            "label": "한화 계열사",
            "keywords": ["김승연", "한화", "한화그룹", "한화계열", "한화관련"],
            "tickers": ["012450", "042660"],
            "basis_date": "2026-06-25",
        },
        "posco": {
            "label": "포스코그룹 계열사",
            "keywords": ["포스코", "posco그룹", "포스코그룹", "포스코계열", "포스코관련"],
            "tickers": ["005490", "003670", "047050"],
            "basis_date": "2026-06-25",
        },
        "hd_hyundai": {
            "label": "HD현대 계열사",
            "keywords": ["hd현대그룹", "hd현대계열", "hd현대관련"],
            "tickers": ["267250", "329180", "009540"],
            "basis_date": "2026-06-25",
        },
        "doosan": {
            "label": "두산그룹 계열사",
            "keywords": ["두산", "두산그룹", "두산계열", "두산관련"],
            "tickers": ["034020", "241560"],
            "basis_date": "2026-06-25",
        },
    }

    FACTOR_SYNONYMS = {
        "value": ["pbr", "per", "ev/ebitda", "psr", "저pbr", "저평가", "value", "가치주", "가치"],
        "quality": ["roe", "roa", "영업이익률", "수익성", "profitability", "quality", "퀄리티", "우량주"],
        "growth": ["growth", "성장", "성장주", "매출성장", "이익성장", "고성장"],
        "dividend": ["dividend", "\ubc30\ub2f9", "\ubc30\ub2f9\uc218\uc775\ub960", "\uace0\ubc30\ub2f9", "income"],
        "momentum": ["momentum", "\ubaa8\uba58\ud140", "\ucd94\uc138", "\uc0c1\uc2b9\uc138", "sentiment", "\uc2ec\ub9ac"],
        "defensive": ["debt", "부채", "안정", "안전", "재무건전성", "volatility", "변동성", "방어", "risk", "리스크"],
        "size": ["size", "\ub300\ud615\uc8fc", "\uc18c\ud615\uc8fc", "liquidity", "\uc720\ub3d9\uc131", "\uc2dc\uac00\ucd1d\uc561"],
        "governance": ["governance", "esg", "\uc9c0\ubc30\uad6c\uc870", "\uc9c0\ubc30"],
    }

    FACTOR_RULES = {
        "value": [
            ("pbr", "PBR", "< 1.2", lambda v: 0 < v < 1.2, 25),
            ("per", "PER", "< 15", lambda v: 0 < v < 15, 20),
            ("ev_ebitda", "EV/EBITDA", "< 10", lambda v: 0 < v < 10, 15),
            ("psr", "PSR", "< 2", lambda v: 0 < v < 2, 10),
            ("fcf_yield", "FCF 수익률", "> 5%", lambda v: v > 5, 15),
            ("roe", "ROE", "> 8%", lambda v: v > 8, 10),
            ("op_margin", "영업이익률", "> 5%", lambda v: v > 5, 10),
            ("debt_ratio", "부채비율", "< 150%", lambda v: v < 150, 10),
        ],
        "quality": [
            ("roe", "ROE", "> 10%", lambda v: v > 10, 25),
            ("roa", "ROA", "> 5%", lambda v: v > 5, 15),
            ("op_margin", "영업이익률", "> 8%", lambda v: v > 8, 20),
            ("debt_ratio", "부채비율", "< 100%", lambda v: v < 100, 20),
            ("current_ratio", "유동비율", "> 100%", lambda v: v > 100, 20),
            ("operating_cash_flow", "영업현금흐름", "> 0", lambda v: v > 0, 10),
        ],
        "growth": [
            ("revenue_growth", "매출성장률", "> 10%", lambda v: v > 10, 25),
            ("profit_growth", "순이익성장률", "> 10%", lambda v: v > 10, 25),
            ("op_growth", "영업이익성장률", "> 10%", lambda v: v > 10, 20),
            ("op_margin", "영업이익률", "> 5%", lambda v: v > 5, 15),
            ("operating_cash_flow", "영업현금흐름", "> 0", lambda v: v > 0, 10),
            ("momentum_1y", "12개월 모멘텀", "> 0%", lambda v: v > 0, 15),
        ],
        "momentum": [
            ("momentum_1y", "12개월 모멘텀", "> 0%", lambda v: v > 0, 35),
            ("momentum_6m", "6개월 모멘텀", "> 0%", lambda v: v > 0, 25),
            ("momentum_3m", "3개월 모멘텀", "> 0%", lambda v: v > 0, 20),
            ("momentum_1m", "1개월 모멘텀", "> -5%", lambda v: v > -5, 5),
            ("volatility", "변동성", "< 40%", lambda v: v < 40, 15),
        ],
        "dividend": [
            ("dividend_yield", "배당수익률", "> 3%", lambda v: v > 3, 35),
            ("dividend_growth", "배당성장률", ">= 0%", lambda v: v >= 0, 15),
            ("roe", "ROE", "> 8%", lambda v: v > 8, 15),
            ("debt_ratio", "부채비율", "< 150%", lambda v: v < 150, 20),
            ("op_margin", "영업이익률", "> 5%", lambda v: v > 5, 15),
        ],
        "defensive": [
            ("debt_ratio", "부채비율", "< 100%", lambda v: v < 100, 25),
            ("current_ratio", "유동비율", "> 100%", lambda v: v > 100, 20),
            ("volatility", "변동성", "< 30%", lambda v: v < 30, 25),
            ("roe", "ROE", "> 5%", lambda v: v > 5, 15),
            ("dividend_yield", "배당수익률", "> 2%", lambda v: v > 2, 15),
            ("operating_cash_flow", "영업현금흐름", "> 0", lambda v: v > 0, 10),
        ],
    }

    def __init__(self, vector_store, financial_repo, llm_client):
        self.vector_store = vector_store
        self.financial_repo = financial_repo
        self.llm_client = llm_client

    def _extract_canonical_factors(self, query: str) -> List[str]:
        query_lower = query.lower()
        return [
            canonical
            for canonical, synonyms in self.FACTOR_SYNONYMS.items()
            if any(contains_term(query_lower, syn) for syn in synonyms)
        ]

    @staticmethod
    def _normalize_stock_term(value: str) -> str:
        return re.sub(r"[^0-9a-z가-힣]", "", value.lower())

    async def search_named_stocks(
        self,
        user_query: str,
        top_n: int = 5,
    ) -> List[RecommendationResult]:
        """종목명·종목코드가 질문에 '단어로' 들어 있을 때만 RAG 검색보다 우선해서 반환한다.

        업종·기업집단 단어(반도체, 금융, 삼성 관련주 …)는 여기서 처리하지 않는다. 논문 검색을 거친 뒤
        종목 필터로 쓴다(generate_recommendation_with_evidence). 연구 질문('금융위기 때 소형주…',
        'NCSKEW 측정치')이 종목 목록으로 새지 않게 하기 위해서다.
        """
        normalized_query = self._normalize_stock_term(user_query)
        if not normalized_query:
            return []

        stocks = await self.financial_repo.get_all_stocks()
        stocks_by_ticker = {stock.ticker: stock for stock in stocks}
        query_lower = user_query.lower()
        found = []  # (stock, exact, start, end)
        for stock in stocks:
            for candidate in [stock.name, stock.ticker, *self.STOCK_ALIASES.get(stock.ticker, [])]:
                normalized_candidate = self._normalize_stock_term(candidate)
                if not normalized_candidate:
                    continue
                exact = normalized_query == normalized_candidate
                for start, end in find_term_spans(query_lower, candidate):
                    found.append((stock, exact, start, end))
        # 더 긴 이름 안에 들어 있는 짧은 이름은 버린다: 'SK하이닉스' 의 'SK', 'LG화학' 의 'LG', 'KT&G' 의 'KT'
        kept = [
            m for m in found
            if not any(o is not m and o[0] is not m[0] and o[2] <= m[2] and m[3] <= o[3]
                       and (o[3] - o[2]) > (m[3] - m[2]) for o in found)
        ]
        best: dict[str, tuple] = {}
        for stock, exact, start, end in kept:
            key = (0 if exact else 1, start, -(end - start))
            if stock.ticker not in best or key < best[stock.ticker][:3]:
                best[stock.ticker] = (*key, stock)
        positioned_matches = list(best.values())

        if any(match[0] == 0 for match in positioned_matches):
            positioned_matches = [match for match in positioned_matches if match[0] == 0]
        elif not positioned_matches and len(user_query.split()) <= 2:
            # 오타 보정은 '삼성잔자'처럼 종목명만 친 짧은 질문에만 쓴다 (긴 연구 질문에서 오탐이 났다)
            typo_matches = self._search_typo_stocks(user_query, stocks)
            if typo_matches:
                positioned_matches = [
                    (2, index, -len(stock.name), stock)
                    for index, stock in enumerate(typo_matches)
                ]

        positioned_matches.sort(key=lambda item: item[:3])
        matched_stocks = [stock for _, _, _, stock in positioned_matches[:top_n]]
        comparison_requested = (
            len(matched_stocks) >= 2
            and any(word in user_query.lower() for word in ["비교", "vs", "대비", "중에", "중에서"])
        )
        if comparison_requested:
            return [
                self._format_comparison_stock(stock, matched_stocks)
                for stock in matched_stocks
            ]

        query_factors = self._extract_canonical_factors(user_query)
        if len(matched_stocks) == 1 and query_factors:
            return [self._format_condition_stock(matched_stocks[0], query_factors)]

        direct_results = [
            self._format_named_stock(stock)
            for stock in matched_stocks
        ]
        if len(direct_results) == 1:
            target = positioned_matches[0][3]
            similar_stocks = self._find_similar_stocks(
                target,
                stocks_by_ticker,
                limit=min(3, max(top_n - 1, 0)),
            )
            direct_results.extend(
                self._format_similar_stock(stock, target)
                for stock in similar_stocks
            )
        return direct_results

    def _format_comparison_stock(
        self,
        stock: FinancialRawData,
        compared_stocks: List[FinancialRawData],
    ) -> RecommendationResult:
        result = self._format_named_stock(stock)
        result.matched_strategies = ["종목 비교"]
        result.why_this_stock = WhyThisStock(
            paper_basis="사용자가 여러 종목의 비교를 요청했습니다.",
            current_status=self._stock_status_text(stock),
            match_summary=f"{len(compared_stocks)}개 종목을 동일한 지표 기준으로 비교합니다.",
        )
        result.simple_summary = f"비교 대상: {stock.name}({stock.ticker})"
        return result

    def _format_condition_stock(
        self,
        stock: FinancialRawData,
        factors: List[str],
    ) -> RecommendationResult:
        active = [factor for factor in factors if factor in self.FACTOR_RULES]
        match_results = []
        passed = 0
        for factor in active:
            for field, label, condition, predicate, _ in self.FACTOR_RULES[factor]:
                value = getattr(stock, field)
                if value is None:
                    continue
                is_match = bool(predicate(float(value)))
                passed += int(is_match)
                match_results.append(MatchResult(
                    factor=label,
                    paper_condition=condition,
                    stock_value=float(value),
                    is_match=is_match,
                    gap=0.0,
                ))
        coverage = len(match_results)
        result = self._format_named_stock(stock)
        result.matched_strategies = ["종목 조건 분석"]
        result.match_results = match_results
        result.recommendation_score = (
            round(passed / coverage * 100, 2) if coverage else 0.0
        )
        result.why_this_stock = WhyThisStock(
            paper_basis=f"검색어에서 {', '.join(active)} 조건을 인식했습니다.",
            current_status=self._stock_status_text(stock),
            match_summary=(
                f"확인 가능한 조건 {coverage}개 중 {passed}개를 충족했습니다."
                if coverage else "해당 조건을 판단할 재무 데이터가 부족합니다."
            ),
        )
        result.simple_summary = f"{stock.name}의 요청 조건 분석 결과입니다."
        return result

    @staticmethod
    def _stock_status_text(stock: FinancialRawData) -> str:
        values = []
        for field, label in (
            ("pbr", "PBR"), ("per", "PER"), ("roe", "ROE"),
            ("dividend_yield", "배당"), ("momentum_1y", "12개월 모멘텀"),
            ("volatility", "변동성"),
        ):
            value = getattr(stock, field)
            if value is not None:
                values.append(f"{label} {value:g}")
        return ", ".join(values) or "표시 가능한 지표가 제한적입니다."

    @staticmethod
    def _find_similar_stocks(
        target: FinancialRawData,
        stocks_by_ticker: dict[str, FinancialRawData],
        limit: int,
    ) -> List[FinancialRawData]:
        candidates = []
        for group in STOCK_PEER_GROUPS:
            if target.ticker not in group:
                continue
            for ticker in group:
                if ticker != target.ticker and ticker not in candidates:
                    candidates.append(ticker)

        def distance(ticker: str) -> tuple[float, int]:
            peer = stocks_by_ticker[ticker]
            fields = ("pbr", "per", "roe", "momentum_1y", "market_cap")
            differences = []
            for field in fields:
                left = getattr(target, field)
                right = getattr(peer, field)
                if left is None or right is None:
                    continue
                scale = max(abs(float(left)), abs(float(right)), 1.0)
                differences.append(abs(float(left) - float(right)) / scale)
            return (
                sum(differences) / len(differences) if differences else 1.0,
                candidates.index(ticker),
            )

        available = [ticker for ticker in candidates if ticker in stocks_by_ticker]
        available.sort(key=distance)
        return [stocks_by_ticker[ticker] for ticker in available[:limit]]

    def _format_similar_stock(
        self,
        stock: FinancialRawData,
        target: FinancialRawData,
    ) -> RecommendationResult:
        result = self._format_named_stock(stock)
        result.recommendation_score = 0.0
        result.confidence_score = min(result.confidence_score, 75.0)
        result.matched_strategies = ["유사 종목 추천"]
        comparable_fields = []
        for field, label in (
            ("market_cap", "시가총액"),
            ("pbr", "PBR"),
            ("per", "PER"),
            ("momentum_1y", "12개월 모멘텀"),
            ("volatility", "변동성"),
        ):
            if getattr(target, field) is not None and getattr(stock, field) is not None:
                comparable_fields.append(label)
        basis = "·".join(comparable_fields[:3]) or "업종·사업군"
        result.why_this_stock = WhyThisStock(
            paper_basis=f"{target.name}과 같은 업종·사업군 후보로 분류했습니다.",
            current_status=(
                f"{target.name} 검색 결과와 함께 비교할 수 있는 유사 종목입니다."
            ),
            match_summary=f"같은 사업군을 우선하고 {basis} 유사도를 보조 기준으로 사용했습니다.",
        )
        result.simple_summary = f"{target.name}과 비교해 볼 유사 종목: {stock.name}({stock.ticker})"
        result.risk_factors = ["유사 업종 분류는 투자 성과의 유사성을 보장하지 않습니다."]
        return result

    def _match_stock_group(self, user_query: str):
        """질문이 업종·기업집단 종목을 찾는 요청이면 (종류, 그룹) 을 돌려준다. 아니면 None.

        그룹 단어 바로 뒤에 '주·종목·관련주·추천…' 같은 요청 신호가 붙거나, 질문이 그 단어뿐일 때만 인정한다.
        """
        normalized_query = self._normalize_stock_term(user_query)
        candidates = []
        for kind, groups in (("sector", SECTOR_STOCK_GROUPS.values()), ("entity", self.ENTITY_GROUPS.values())):
            for group in groups:
                for keyword in group["keywords"]:
                    nk = self._normalize_stock_term(keyword)
                    if not nk:
                        continue
                    if normalized_query == nk:
                        candidates.append((len(nk), kind, group))
                    elif is_group_request(user_query, keyword):
                        candidates.append((len(nk), kind, group))
        if not candidates:
            return None
        _, kind, group = max(candidates, key=lambda c: c[0])
        return kind, group

    def _format_group_stocks(self, kind: str, group: dict, stocks_by_ticker: dict, top_n: int):
        fmt = self._format_sector_stock if kind == "sector" else self._format_entity_stock
        return [fmt(stocks_by_ticker[t], group) for t in group["tickers"] if t in stocks_by_ticker][:top_n]

    def _format_sector_stock(
        self,
        stock: FinancialRawData,
        group: dict,
    ) -> RecommendationResult:
        return RecommendationResult(
            ticker=stock.ticker,
            name=stock.name,
            recommendation_score=0.0,
            confidence_score=75.0,
            matched_strategies=[f"{group['label']} 연관 검색"],
            why_this_stock=WhyThisStock(
                paper_basis=(
                    f"검색어를 {group['label']} 업종 질의로 해석했습니다. "
                    f"업종 기준일은 {group['basis_date']}입니다."
                ),
                current_status=f"{group['label']} 관련 종목으로 분류된 검색 결과입니다.",
                match_summary=(
                    f"{group['label']} 업종에 속한 종목만 우선 추렸습니다. "
                    "유사 업종끼리 묶어 보여주는 결과입니다."
                ),
            ),
            match_results=[],
            risk_factors=[
                "업종 연관 검색 결과이며, 개별 종목의 투자 추천은 아닙니다.",
                "업종 대표주 위주로 보여주므로 세부 소재/장비주는 별도 탐색이 필요합니다.",
            ],
            simple_summary=f"{stock.name}({stock.ticker}) — {group['label']} 업종 연관 검색 결과",
            evidence=[
                Evidence(
                    claim=f"{group['label']} 업종 카탈로그에 포함되어 있습니다.",
                    source=f"데모 업종 매핑 · 기준일 {group['basis_date']}",
                )
            ],
            data_date=stock.data_date,
            data_sources=self._data_sources(stock),
        )

    def _search_typo_stocks(
        self,
        user_query: str,
        stocks: List[FinancialRawData],
    ) -> List[FinancialRawData]:
        """3자 이상 종목명에 한해 제한적으로 오타·접두 검색을 허용한다."""
        normalized_query = self._normalize_stock_term(user_query)
        query_terms = {
            normalized_query,
            *(
                self._normalize_stock_term(term)
                for term in re.findall(r"[0-9A-Za-z가-힣]+", user_query)
            ),
        }
        query_terms = {
            term for term in query_terms
            if len(term) >= 3 and term not in {"분석", "검색", "주가", "종목", "추천"}
        }
        if not query_terms:
            return []

        scored = []
        for stock in stocks:
            candidates = [stock.name, *self.STOCK_ALIASES.get(stock.ticker, [])]
            best_score = 0.0
            for candidate in candidates:
                normalized_candidate = self._normalize_stock_term(candidate)
                if len(normalized_candidate) < 3:
                    continue
                for term in query_terms:
                    if normalized_candidate.startswith(term) or term.startswith(normalized_candidate):
                        prefix_ratio = min(len(term), len(normalized_candidate)) / max(
                            len(term), len(normalized_candidate)
                        )
                        score = 0.9 + 0.1 * prefix_ratio
                    elif self._edit_distance(term, normalized_candidate) <= 1:
                        score = 0.8
                    else:
                        score = SequenceMatcher(None, term, normalized_candidate).ratio()
                    best_score = max(best_score, score)
            if best_score >= 0.72:
                scored.append((best_score, len(stock.name), stock))

        scored.sort(key=lambda item: (-item[0], -item[1]))
        return [stock for _, _, stock in scored[:1]]

    @staticmethod
    def _edit_distance(left: str, right: str) -> int:
        previous = list(range(len(right) + 1))
        for left_index, left_char in enumerate(left, 1):
            current = [left_index]
            for right_index, right_char in enumerate(right, 1):
                current.append(min(
                    current[-1] + 1,
                    previous[right_index] + 1,
                    previous[right_index - 1] + (left_char != right_char),
                ))
            previous = current
        return previous[-1]

    def _format_entity_stock(
        self,
        stock: FinancialRawData,
        group: dict,
    ) -> RecommendationResult:
        return RecommendationResult(
            ticker=stock.ticker,
            name=stock.name,
            recommendation_score=0.0,
            confidence_score=70.0,
            matched_strategies=["인물·기업집단 연관 검색"],
            why_this_stock=WhyThisStock(
                paper_basis=(
                    f"검색어를 {group['label']} 연관 키워드로 해석했습니다. "
                    f"관계 기준일은 {group['basis_date']}입니다."
                ),
                current_status=f"{group['label']} 연관 종목으로 분류된 검색 결과입니다.",
                match_summary="인물·기업집단 연관성은 투자 매력도나 매수 의견을 의미하지 않습니다.",
            ),
            match_results=[],
            risk_factors=[
                "기업집단 연관 검색 결과이며 투자 추천 순위가 아닙니다.",
                "계열 관계와 지배구조는 변경될 수 있습니다.",
            ],
            simple_summary=f"{stock.name}({stock.ticker}) — {group['label']} 연관 검색 결과",
            evidence=[
                Evidence(
                    claim=f"{group['label']} 연관 종목 카탈로그에 포함되어 있습니다.",
                    source=f"데모 기업집단 매핑 · 기준일 {group['basis_date']}",
                )
            ],
            data_date=stock.data_date,
            data_sources=self._data_sources(stock),
        )

    def _format_named_stock(self, stock: FinancialRawData) -> RecommendationResult:
        fields = [
            ("PBR", "참고 지표", stock.pbr, stock.pbr is not None and 0 < stock.pbr < 1.2),
            ("PER", "참고 지표", stock.per, stock.per is not None and 0 < stock.per < 15),
            ("ROE", "참고 지표", stock.roe, stock.roe is not None and stock.roe > 10),
            (
                "12개월 모멘텀",
                "참고 지표",
                stock.momentum_1y,
                stock.momentum_1y is not None and stock.momentum_1y > 0,
            ),
        ]
        match_results = [
            MatchResult(
                factor=label,
                paper_condition=condition,
                stock_value=float(value),
                is_match=bool(is_match),
                gap=0.0,
            )
            for label, condition, value, is_match in fields
            if value is not None
        ]
        current_status = ", ".join(
            f"{result.factor} {result.stock_value:g}"
            for result in match_results
        ) or "표시 가능한 재무 지표가 제한적입니다."

        return RecommendationResult(
            ticker=stock.ticker,
            name=stock.name,
            recommendation_score=0.0,
            confidence_score=min(95.0, max(55.0, stock.data_completeness)),
            matched_strategies=["직접 종목명 검색"],
            why_this_stock=WhyThisStock(
                paper_basis="사용자가 종목명 또는 종목코드를 직접 지정했습니다.",
                current_status=current_status,
                match_summary="검색어와 종목명이 일치하여 우선 표시한 결과입니다.",
            ),
            match_results=match_results,
            risk_factors=[
                "직접 검색 결과이며 매수 추천 순위가 아닙니다.",
                *(
                    ["현재 재무 필드가 제한적이므로 가격·모멘텀 중심으로 표시합니다."]
                    if stock.data_completeness < 50 else []
                ),
            ],
            simple_summary=f"{stock.name}({stock.ticker}) 직접 검색 결과입니다.",
            evidence=[
                Evidence(
                    claim="사용자 검색어와 종목명 또는 별칭이 일치합니다.",
                    source="종목 마스터 데이터",
                )
            ],
            data_date=stock.data_date,
            data_sources=self._data_sources(stock),
        )

    def _factor_overlap(self, doc_lower: str, factors: List[str]) -> int:
        return sum(
            1 for factor in factors
            if any(contains_term(doc_lower, syn) for syn in self.FACTOR_SYNONYMS[factor])
        )

    async def generate_recommendation(
        self,
        user_query: str,
        query_embedding: List[float],
        top_n: int = 5,
    ) -> List[RecommendationResult]:
        results, _ = await self.generate_recommendation_with_evidence(user_query, query_embedding, top_n)
        return results

    async def generate_recommendation_with_evidence(
        self,
        user_query: str,
        query_embedding: List[float],
        top_n: int = 5,
    ) -> Tuple[List[RecommendationResult], dict]:
        """추천 결과와 함께 근거 논문 목록·근거 부족 여부를 돌려준다."""
        logger.info("[Recommender] starting recommendation for query: %s", user_query)

        direct_results = await self.search_named_stocks(user_query, top_n)
        if direct_results:
            logger.info("[Recommender] direct stock-name matches: %s", len(direct_results))
            return direct_results, {"status": "direct_match", "papers": [], "message": ""}

        canonical_factors = self._extract_canonical_factors(user_query)
        logger.info("[Recommender] extracted canonical factors: %s", canonical_factors)

        if EMBEDDING_BACKEND == "openai":
            evidence = await self._legacy_abstract_evidence(query_embedding, canonical_factors)
            if evidence is None:
                logger.warning("[Recommender] no related paper strategies found")
                return [], {"status": "no_papers", "papers": [], "message": ""}
            papers, sufficient = evidence, True
        else:
            papers = await self.vector_store.search_evidence_async(
                query_embedding=query_embedding,
                n_chunks=RETRIEVE_CHUNKS,
                top_papers=EVIDENCE_PAPERS,
            )
            sufficient = assess_evidence(papers, EVIDENCE_MIN_SCORE)

        top_score = papers[0]["score"] if papers else None
        if sufficient:
            evidence_meta = {"status": "ok", "papers": papers, "top_score": top_score, "message": ""}
            strategy_papers = papers[:3]
        else:
            logger.info("[Recommender] insufficient evidence: top score=%s < %.3f", top_score, EVIDENCE_MIN_SCORE)
            # candidates: 문턱에 못 미쳐 근거로 쓰지 않은 상위 논문 (화면·설명에는 쓰지 않고 진단용으로만 내려 보냄)
            evidence_meta = {"status": "insufficient", "papers": [], "candidates": papers, "top_score": top_score,
                             "message": INSUFFICIENT_EVIDENCE_MESSAGE}
            strategy_papers = []

        all_stocks: List[FinancialRawData] = await self.financial_repo.get_all_stocks()
        stock_group = self._match_stock_group(user_query)
        if stock_group:
            # 업종·기업집단 요청: 논문 근거는 그대로 두고, 종목 후보만 그 그룹으로 좁힌다
            kind, group = stock_group
            evidence_meta["stock_filter"] = group["label"]
            tickers = set(group["tickers"])
            all_stocks = [stock for stock in all_stocks if stock.ticker in tickers]
        matched_stocks = await self._match_strategies_to_stocks(
            [p["text"] for p in strategy_papers],
            all_stocks,
            canonical_factors,
            user_query,
        )
        top_stocks = matched_stocks[:top_n]
        if not top_stocks:
            if stock_group:
                # 규칙 점수를 넘는 종목이 없으면 예전처럼 그룹 대표 종목 목록을 보여 준다
                by_ticker = {stock.ticker: stock for stock in all_stocks}
                return self._format_group_stocks(*stock_group, by_ticker, top_n), evidence_meta
            return [], evidence_meta

        results = await self._batch_format_to_schema(top_stocks, strategy_papers)
        return results, evidence_meta

    async def _legacy_abstract_evidence(self, query_embedding, canonical_factors):
        """예전 경로(EMBEDDING_BACKEND=openai): 초록 10개 + 팩터 동의어 재정렬 + 상한 있는 키워드 폴백."""
        search_results = await self.vector_store.search_papers_async(
            query_embedding=query_embedding,
            n_results=10,
            min_completeness=80.0,
        )
        raw_docs = search_results.get("documents", [[]])[0]
        raw_meta = (search_results.get("metadatas") or [[]])[0] or [{}] * len(raw_docs)
        raw_dist = (search_results.get("distances") or [[]])[0] or [None] * len(raw_docs)
        if not raw_docs:
            return None
        reranked = sorted(
            ((doc, self._factor_overlap(doc.lower(), canonical_factors), idx, meta or {}, dist)
             for idx, (doc, meta, dist) in enumerate(zip(raw_docs, raw_meta, raw_dist))),
            key=lambda item: (-item[1], item[2]),
        )

        if canonical_factors and reranked[0][1] == 0:
            try:
                collection = getattr(self.vector_store, "paper_collection", None)
                if collection is not None:
                    all_results = await asyncio.to_thread(
                        collection.get,
                        where={"completeness": {"$gte": 80.0}},
                        include=["documents", "metadatas"],
                        limit=LEXICAL_FALLBACK_LIMIT,
                    )
                    docs = (all_results or {}).get("documents", []) or []
                    metas = (all_results or {}).get("metadatas", []) or [{}] * len(docs)
                    lexical = sorted(
                        ((doc, self._factor_overlap(doc.lower(), canonical_factors), idx, meta or {}, None)
                         for idx, (doc, meta) in enumerate(zip(docs, metas))),
                        key=lambda item: (-item[1], item[2]),
                    )
                    if lexical and lexical[0][1] > 0:
                        reranked = lexical
                        logger.info("[Reranking] lexical fallback selected overlap=%s", lexical[0][1])
            except Exception as e:
                logger.warning("[Reranking] lexical fallback failed: %s", e)

        return [
            {
                "paper_id": meta.get("paper_id", ""),
                "title": meta.get("title", ""),
                "section": "abstract",
                "role": "abstract",
                "year": meta.get("year"),
                "venue": meta.get("journal", meta.get("venue", "")),
                "doi": meta.get("doi", ""),
                "url": meta.get("url", ""),
                "score": round(1.0 - dist, 4) if dist is not None else None,
                "text": doc,
            }
            for doc, _, _, meta, dist in reranked[:EVIDENCE_PAPERS]
        ]

    async def _match_strategies_to_stocks(
        self,
        strategies: List[str],
        stocks: List[FinancialRawData],
        query_factors: List[str],
        user_query: str,
    ):
        combined_strategy_text = " ".join(strategies).lower()
        active_factors = [
            factor for factor in query_factors
            if factor in self.FACTOR_RULES
        ]
        if not active_factors:
            active_factors = [
                factor for factor, synonyms in self.FACTOR_SYNONYMS.items()
                if factor in self.FACTOR_RULES
                and any(contains_term(combined_strategy_text, syn) for syn in synonyms)
            ]
        if not active_factors:
            active_factors = ["value", "quality"]

        requested_tier = self._extract_size_tier(user_query)
        scored_stocks = []

        for stock in stocks:
            if requested_tier and stock.market_cap_tier != requested_tier:
                continue

            earned_weight = 0.0
            available_weight = 0.0
            total_weight = 0.0
            available_count = 0
            match_details = []
            match_results = []

            for factor in active_factors:
                rules = self.FACTOR_RULES[factor]
                total_weight += sum(rule[4] for rule in rules)
                for field, label, condition, predicate, weight in rules:
                    value = getattr(stock, field)
                    if value is None:
                        continue
                    available_count += 1
                    available_weight += weight
                    passed = bool(predicate(float(value)))
                    earned_weight += weight * self._criterion_strength(
                        field,
                        float(value),
                    )
                    if passed:
                        match_details.append(f"{label} {value:g}")
                    match_results.append(MatchResult(
                        factor=label,
                        paper_condition=condition,
                        stock_value=float(value),
                        is_match=passed,
                        gap=0.0,
                    ))

            if "value" in active_factors:
                relative_strength = self._relative_value_strength(stock, stocks)
                if relative_strength is not None:
                    total_weight += 15
                    available_weight += 15
                    available_count += 1
                    earned_weight += 15 * relative_strength
                    relative_score = round(relative_strength * 100, 2)
                    relative_pass = relative_strength >= 0.6
                    if relative_pass:
                        match_details.append(f"동종군 상대가치 {relative_score:g}점")
                    match_results.append(MatchResult(
                        factor="동종군 상대가치",
                        paper_condition="상위 40%",
                        stock_value=relative_score,
                        is_match=relative_pass,
                        gap=0.0,
                    ))

            if available_count < 2 or available_weight == 0:
                continue

            factor_score = earned_weight / available_weight * 100
            coverage = min(1.0, available_weight / max(total_weight, 1))
            score = round(factor_score * (0.7 + 0.3 * coverage), 2)
            if score >= 35:
                scored_stocks.append(
                    (stock, score, match_details, match_results, round(coverage * 100, 1))
                )

        scored_stocks.sort(key=lambda x: x[1], reverse=True)
        return scored_stocks

    @staticmethod
    def _criterion_strength(field: str, value: float) -> float:
        """임계값 통과 여부뿐 아니라 지표의 강도를 0~1 연속 점수로 환산한다."""
        lower_is_better = {
            "pbr": (2.0, 1.5),
            "per": (25.0, 20.0),
            "ev_ebitda": (15.0, 12.0),
            "psr": (3.0, 2.5),
            "debt_ratio": (200.0, 180.0),
            "volatility": (50.0, 40.0),
        }
        higher_is_better = {
            "roe": (0.0, 20.0),
            "roa": (0.0, 10.0),
            "op_margin": (0.0, 20.0),
            "current_ratio": (50.0, 150.0),
            "revenue_growth": (-5.0, 35.0),
            "profit_growth": (-5.0, 35.0),
            "op_growth": (-5.0, 35.0),
            "momentum_1y": (-20.0, 50.0),
            "momentum_6m": (-15.0, 35.0),
            "momentum_3m": (-10.0, 25.0),
            "momentum_1m": (-10.0, 20.0),
            "dividend_yield": (0.0, 7.0),
            "dividend_growth": (-5.0, 15.0),
            "fcf_yield": (-5.0, 20.0),
        }
        if field in lower_is_better:
            ceiling, span = lower_is_better[field]
            return max(0.0, min(1.0, (ceiling - value) / span))
        if field in higher_is_better:
            floor, span = higher_is_better[field]
            return max(0.0, min(1.0, (value - floor) / span))
        if field in {"operating_cash_flow", "free_cash_flow"}:
            return 1.0 if value > 0 else 0.0
        return 1.0

    @staticmethod
    def _relative_value_strength(stock: FinancialRawData, stocks: List[FinancialRawData]):
        peers = [
            peer for peer in stocks
            if peer.ticker != stock.ticker
            and (
                (stock.sector and peer.sector == stock.sector)
                or (not stock.sector and peer.market_cap_tier == stock.market_cap_tier)
            )
        ]
        if len(peers) < 3:
            peers = [peer for peer in stocks if peer.ticker != stock.ticker]

        percentiles = []
        for field in ("pbr", "per", "ev_ebitda", "psr"):
            value = getattr(stock, field)
            peer_values = [
                getattr(peer, field)
                for peer in peers
                if getattr(peer, field) is not None and getattr(peer, field) > 0
            ]
            if value is None or value <= 0 or len(peer_values) < 3:
                continue
            cheaper_count = sum(peer_value >= value for peer_value in peer_values)
            percentiles.append(cheaper_count / len(peer_values))
        if not percentiles:
            return None
        return sum(percentiles) / len(percentiles)

    @staticmethod
    def _extract_size_tier(query: str):
        query_lower = query.lower()
        if any(word in query_lower for word in ["소형주", "소형", "small cap", "small-cap"]):
            return "small"
        if any(word in query_lower for word in ["중형주", "중형", "mid cap", "mid-cap"]):
            return "mid"
        if any(word in query_lower for word in ["대형주", "대형", "large cap", "large-cap"]):
            return "large"
        return None

    async def _batch_format_to_schema(
        self,
        top_stocks: List[Tuple],
        papers: List[dict],
    ) -> List[RecommendationResult]:
        """papers: 근거 논문 목록(search_evidence_async 형식). 비어 있으면 '근거 부족'으로 설명한다."""
        stock_summaries = []
        for stock, score, match_details, _, coverage in top_stocks:
            stock_summaries.append({
                "ticker": stock.ticker,
                "name": stock.name,
                "quant_score": score,
                "matched_factors": match_details,
                "data_coverage": coverage,
            })

        if papers:
            paper_block = "\n\n".join(
                f"[{i}] {self._paper_label(p)}\n{self._quote(p, 400)}" for i, p in enumerate(papers, 1)
            )
            paper_rule = "Base paper_basis and evidence only on the paper excerpts below; cite them as [n] title (section)."
        else:
            paper_block = "(none)"
            paper_rule = ("No sufficiently related paper was found. Say in paper_basis that paper evidence is "
                          "insufficient and that the stocks were selected by financial rules only. Do not invent papers.")
        system_prompt = f"""
Return JSON only. Analyze the paper evidence and matched stocks.
{paper_rule}

Paper evidence (title > section, excerpt):
{paper_block}

Matched stocks:
{json.dumps(stock_summaries, ensure_ascii=False)}

Schema:
{{
  "recommendations": [
    {{
      "ticker": "stock ticker",
      "confidence_score": 85.5,
      "why_this_stock": {{
        "paper_basis": "one sentence about the paper basis",
        "current_status": "one sentence about the stock's current factor status",
        "match_summary": "one sentence explaining the match"
      }},
      "simple_summary": "short investor-friendly recommendation summary",
      "risk_factors": ["risk 1", "risk 2"],
      "evidence": [
        {{
          "source": "paper strategy or matched financial factor",
          "claim": "concrete supporting claim"
        }}
      ]
    }}
  ]
}}
"""

        llm_responses = {}
        try:
            if not LLM_EXPLANATION:
                raise RuntimeError("LLM_EXPLANATION=off")
            response = await self.llm_client.chat.completions.create(
                model=OPENAI_CHAT_MODEL,
                response_format={"type": "json_object"},
                messages=[{"role": "system", "content": system_prompt}],
                temperature=0.3,
            )
            parsed_data = json.loads(response.choices[0].message.content)
            for item in parsed_data.get("recommendations", []):
                if "ticker" in item:
                    llm_responses[item["ticker"]] = item
        except Exception as e:
            if LLM_EXPLANATION:
                logger.error("[Recommender Error] LLM explanation failed; using fallback: %s", e)

        if papers:
            default_basis = f"근거 논문: {self._paper_label(papers[0])}"
        else:
            default_basis = INSUFFICIENT_EVIDENCE_MESSAGE
        paper_evidence = [
            Evidence(claim=self._quote(p, 200), source=self._paper_label(p, with_url=True))
            for p in papers[:3]
        ]
        strategy_names = [p.get("title", "")[:80] for p in papers[:3] if p.get("title")] or ["재무 규칙 기반 (논문 근거 부족)"]

        final_results = []
        for stock, score, match_details, match_results, coverage in top_stocks:
            llm_info = llm_responses.get(stock.ticker, {})
            raw_why = llm_info.get("why_this_stock", {})
            if not isinstance(raw_why, dict):
                raw_why = {}

            why_obj = WhyThisStock(
                paper_basis=raw_why.get("paper_basis", default_basis),
                current_status=raw_why.get("current_status", f"Matched factors: {', '.join(match_details)}"),
                match_summary=raw_why.get("match_summary", raw_why.get("reason", "Matched by quantitative financial rules")),
            )

            raw_evidence = llm_info.get("evidence", [])
            evidence_list = []
            if isinstance(raw_evidence, list):
                for ev in raw_evidence:
                    if not isinstance(ev, dict):
                        continue
                    claim = ev.get("claim") or ev.get("content")
                    source = ev.get("source") or "RAG strategy"
                    if claim:
                        evidence_list.append(Evidence(claim=str(claim), source=str(source)))
            # LLM 이 무엇을 쓰든, 검색된 원문 근거(제목·섹션·인용·링크)는 항상 함께 내려 보낸다
            evidence_list = paper_evidence + evidence_list

            result = RecommendationResult(
                ticker=stock.ticker,
                name=stock.name,
                recommendation_score=score,
                confidence_score=float(llm_info.get(
                    "confidence_score",
                    min(99.0, score * 0.8 + coverage * 0.2),
                )),
                matched_strategies=strategy_names,
                why_this_stock=why_obj,
                match_results=match_results,
                risk_factors=llm_info.get("risk_factors", ["Market volatility risk"]),
                simple_summary=llm_info.get("simple_summary", f"{stock.name}: quant-matched candidate"),
                evidence=evidence_list,
                data_date=stock.data_date,
                data_sources=self._data_sources(stock),
            )
            final_results.append(result)

        return final_results

    @staticmethod
    def _paper_label(paper: dict, with_url: bool = False) -> str:
        parts = [paper.get("title") or paper.get("paper_id") or "논문"]
        if paper.get("section") and paper.get("section") not in ("abstract",):
            parts.append(f"> {paper['section']}")
        elif paper.get("section") == "abstract":
            parts.append("> 초록")
        meta = ", ".join(str(x) for x in (paper.get("venue"), paper.get("year")) if x)
        label = " ".join(parts) + (f" ({meta})" if meta else "")
        link = paper.get("url") or (f"https://doi.org/{paper['doi'].split('doi.org/')[-1]}" if paper.get("doi") else "")
        return f"{label} {link}".strip() if with_url else label

    @staticmethod
    def _quote(paper: dict, limit: int) -> str:
        """청크 앞의 '제목 > 섹션' 머리줄을 떼고 본문 앞부분만 짧게 인용한다."""
        text = paper.get("text") or ""
        first, _, rest = text.partition("\n")
        if rest and (" > " in first or first.strip() == (paper.get("title") or "").strip()):
            text = rest
        text = " ".join(text.split())
        return text if len(text) <= limit else text[:limit].rstrip() + "…"

    @staticmethod
    def _data_sources(stock: FinancialRawData) -> List[str]:
        sources = []
        if stock.price is not None or stock.momentum_1y is not None:
            sources.append("가격·모멘텀: FinanceDataReader 실수집")
        if any(getattr(stock, field) is not None for field in ("pbr", "per", "roe", "dividend_yield")):
            sources.append("재무지표: KRX 실수집 또는 데모 보완")
        return sources or ["종목 기본정보: 공통 카탈로그"]
