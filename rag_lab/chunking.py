"""논문을 검색 단위(청크)로 자른다. 모델·네트워크 없이 도는 순수 함수만 둔다.

방식 (evaluate --chunking 값)
- abstract     : 제목 + 초록 1개 (기존 기준선)
- meta         : 제목 + 학술지·연도 + 키워드 + 초록 1개
- paragraph    : meta 1개 + 본문 문단 청크들 (짧은 문단은 합치고 긴 문단은 문장 경계에서 자름)
- section      : meta 1개 + 본문 섹션 청크들 (서론/데이터/방법/결과/결론 단위, 길면 나눔)
- parent_child : 문단으로 찾고(child), 리랭커와 답변에는 그 문단이 속한 섹션(parent)을 쓴다

본문이 없거나 추출에 실패한 논문은 meta 청크 하나만 갖는다.
청크 id 는 "<논문ID>#<번호>" 이고, 평가할 때는 논문 단위로 합쳐(가장 높은 청크 점수) 같은 논문이 상위권을 독점하지 않게 한다.
참고문헌 이후는 버린다 (다른 논문 제목이 섞여 엉뚱한 검색을 부르므로).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

MODES = ("abstract", "meta", "paragraph", "section", "parent_child")

ROMAN = "ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩ"
_HEADING = re.compile(
    rf"^(?:[{ROMAN}]|(?:X|IX|IV|V?I{{1,3}}|VI{{0,3}})(?=[.\s])|\d{{1,2}}(?:\.\d{{1,2}})*)[.)]?\s+\S"
)
_REFERENCES = re.compile(r"^\s*(?:[{0}IVX\d.\s]*)\s*(참\s*고\s*문\s*헌|references|bibliography)\s*$".format(ROMAN), re.I)
_BARE_HEADING = re.compile(
    r"^\s*(서\s*론|결\s*론|요\s*약|introduction|conclusions?|data|methodology|empirical results|results)\s*$", re.I
)
ROLE_WORDS = {
    "intro": ["서론", "서 론", "introduction", "머리말"],
    "literature": ["선행연구", "문헌", "literature", "related"],
    "data": ["자료", "데이터", "표본", "data", "sample"],
    "method": ["방법", "모형", "가설", "설계", "method", "model", "hypothes"],
    "results": ["결과", "분석", "실증", "검증", "results", "empirical", "evidence", "robust"],
    "conclusion": ["결론", "맺음", "시사점", "conclusion", "concluding"],
}


@dataclass
class Chunk:
    """retrievers 가 쓰는 문서 단위. paper_id 칸에 청크 id 를 넣어 기존 검색기를 그대로 재사용한다."""

    paper_id: str  # 청크 id: "<논문ID>#<번호>"
    text: str  # 임베딩·BM25 에 쓰는 텍스트
    parent_text: str = ""  # parent_child 에서 리랭커·LLM 에 넘길 넓은 문맥
    section: str = ""
    role: str = ""

    @property
    def source_paper(self) -> str:
        return paper_of(self.paper_id)


def paper_of(chunk_id: str) -> str:
    return chunk_id.split("#", 1)[0]


# 영어 논문 섹션 제목에 흔한 단어 (번호 없는 제목·대문자 제목을 받아들일 때 근거로 쓴다)
SECTION_WORDS = (
    "introduction", "background", "motivation", "literature", "related work", "review", "hypothes", "data",
    "sample", "method", "model", "framework", "design", "variable", "estimation", "empirical", "result",
    "finding", "analysis", "analyses", "evidence", "robust", "discussion", "conclu", "summary", "implication",
    "acknowledg", "appendix", "abstract", "abstrak",
)
_SMALL_WORDS = {"and", "of", "the", "for", "in", "on", "to", "a", "an", "with", "from", "by", "vs", "versus", "at", "or"}
_NUM_PREFIX = re.compile(rf"^(?:[{ROMAN}]|(?:X|IX|IV|V?I{{1,3}}|VI{{0,3}})(?=[.\s])|\d{{1,2}}(?:\.\d{{1,2}})*)[.)]?\s+")
_MATHY = re.compile(r"[=×−∑∫±≤≥√∂∈→<>|-]")


def _has_section_word(text: str) -> bool:
    t = text.lower()
    return any(w in t for w in SECTION_WORDS)


def _is_title_case(words: list[str]) -> bool:
    return bool(words) and words[0][:1].isupper() and words[-1].lower() not in _SMALL_WORDS and all(
        w[:1].isupper() or w.lower() in _SMALL_WORDS for w in words)


def is_heading(text: str) -> bool:
    t = text.strip()
    if len(t) > 60 or t.endswith((".", "다.", "다")) and len(t) > 25:
        return False
    if _MATHY.search(t) or "et al" in t.lower():  # 수식 조각, "20 A.L. Kim et al." 같은 쪽 머리글
        return False
    if _HEADING.match(t):
        rest = _NUM_PREFIX.sub("", t, count=1)
        letters = sum(c.isalpha() for c in rest)
        # 번호 뒤가 글자로 시작하고 대부분 글자여야 제목 ("2 is the ...", "1 (Low Vol) 3 5" 같은 표·수식 조각 제외)
        return (letters >= 2 and letters / max(1, len(rest.replace(" ", ""))) >= 0.6
                and (rest[:1].isupper() or "가" <= rest[:1] <= "힣"))
    if _BARE_HEADING.match(t):
        return True
    words = t.rstrip(":").split()
    if len(words) <= 8 and re.fullmatch(r"[A-Z][A-Z\s&,:\-]{3,}", t) and _has_section_word(t):
        return True  # "LITERATURE REVIEW AND HYPOTHESES DEVELOPMENT"
    return len(words) <= 6 and _is_title_case(words) and _has_section_word(t)  # "Materials and Methods"


def split_heading_prefix(text: str) -> tuple[str, str] | None:
    """PDF 블록에서 번호 붙은 제목과 첫 문단이 한 덩어리로 붙은 경우를 떼어 낸다.
    "2. Data and Econometric Methodology This study employed ..." -> ("2. Data and Econometric Methodology", "This study ...")
    제목 단어(대문자 시작·소사)가 이어지다 소문자 단어가 나오면, 그 앞의 대문자 단어 하나는 문장 첫 단어로 본다."""
    t = text.strip()
    m = re.match(r"^((?:\d{1,2}(?:\.\d{1,2})*\.|[IVX]{1,4}\.)\s+)(.*)$", t)
    if not m or len(t) < 80:
        return None
    words = m.group(2).split(" ")
    run = 0
    while run < len(words) and words[run] and (words[run][:1].isupper() or words[run].lower() in _SMALL_WORDS):
        run += 1
    if run < 2 or run >= len(words) or words[run][:1].isupper():
        return None
    head_words = words[:run - 1]
    if not head_words or len(head_words) > 8 or not _is_title_case(head_words):
        return None
    heading = m.group(1) + " ".join(head_words)
    if _MATHY.search(heading):
        return None
    return heading, " ".join(words[run - 1:])


_REF_INLINE = re.compile(r"^(?:[\dIVX.]+\s*)?(?:References|REFERENCES|Bibliography|BIBLIOGRAPHY|Literature Cited|참\s*고\s*문\s*헌)\s+[A-Z가-힣]")
_CITATION = re.compile(r"^[A-Z][A-Za-z'’\-]+,\s*(?:[A-Z]\.|[A-Z][a-z]+).{0,300}?(?:19|20)\d{2}")


def references_start(paragraphs: list[str]) -> int | None:
    """참고문헌이 시작하는 문단 번호. 제목이 따로 있으면 그 자리, 첫 항목과 붙어 있으면 그 문단,
    제목이 없으면 뒤쪽 40% 안에서 인용 형식 문단이 3개(문서 끝이면 2개) 연달아 나오는 첫 자리. 목차 줄(…, ....)은 무시한다."""
    n = len(paragraphs)
    for i, p in enumerate(paragraphs):
        t = p.strip()
        if "…" in t or "...." in t:
            continue
        if _REFERENCES.match(t):
            return i
        if i >= n * 0.4 and _REF_INLINE.match(t):
            return i
    for i in range(int(n * 0.6), n):
        window = paragraphs[i:i + 3]  # 끝에 2개만 남았으면 2개로 본다
        if len(window) >= 2 and all(_CITATION.match(w.strip()) for w in window):
            return i
    return None


_ROMAN_START = re.compile(rf"^(?:[{ROMAN}]|(?:X|IX|IV|V?I{{1,3}}|VI{{0,3}})\.)")
_ARABIC_START = re.compile(r"^\d{1,2}[.)]?\s")


def heading_level(text: str, roman_top: bool = False) -> int:
    """1 = 절(섹션), 2 = 소절. 로마 숫자로 큰 절을 매기는 논문(Ⅰ. 서론 / 1. 표본)에서는 아라비아 숫자 제목이 소절이다."""
    t = text.strip()
    if re.match(r"^(\d{1,2}(?:\.\d{1,2})+)", t):
        return 2
    if roman_top and _ARABIC_START.match(t):
        return 2
    return 1


def role_of(heading: str) -> str:
    h = heading.lower()
    for role, words in ROLE_WORDS.items():
        if any(w in h for w in words):
            return role
    return "other"


def split_sections(paragraphs: list[str]) -> list[tuple[str, list[str]]]:
    """[(섹션 제목, [문단...])]. 첫 제목 이전(표지·초록)은 'front', 참고문헌부터는 버린다.
    소제목(1.1 등)은 상위 섹션에 남기되 문단 앞에 붙여 맥락을 유지한다."""
    sections: list[tuple[str, list[str]]] = [("front", [])]
    cut = references_start(paragraphs)
    expanded: list[str] = []
    for para in paragraphs[:cut]:
        pair = split_heading_prefix(para)
        expanded.extend(pair if pair else [para])
    roman_top = any(_ROMAN_START.match(p.strip()) and is_heading(p) for p in expanded)
    for para in expanded:
        t = para.strip()
        if not t:
            continue
        if is_heading(t):
            if heading_level(t, roman_top) == 1:
                sections.append((t, []))
            else:
                sections[-1][1].append(f"[{t}]")
            continue
        sections[-1][1].append(t)
    # 소제목 표시만 있고 본문 문단이 없는 섹션은 버린다
    return [(h, ps) for h, ps in sections if any(not (p.startswith("[") and p.endswith("]")) for p in ps)]


_SENT_END = re.compile(r"(?<=[.!?])\s+|(?<=다\.)\s*")


def split_long(text: str, max_chars: int, overlap: int = 0) -> list[str]:
    """문장 경계에서 max_chars 이하로 자른다. overlap 은 앞 조각 끝 문장을 다음 조각에 겹치는 글자 수 상한."""
    if len(text) <= max_chars:
        return [text]
    sents = [s for s in _SENT_END.split(text) if s and s.strip()]
    out, cur = [], ""
    for s in sents:
        s = s.strip()
        while len(s) > max_chars:  # 문장 하나가 너무 길면 강제로 자른다
            if cur:
                out.append(cur)
                cur = ""
            out.append(s[:max_chars])
            s = s[max_chars:]
        if cur and len(cur) + 1 + len(s) > max_chars:
            out.append(cur)
            tail = cur[-overlap:] if overlap else ""
            cur = (tail[tail.find(" ") + 1:] + " " if tail and " " in tail else "") + s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        out.append(cur)
    return out


def pack_paragraphs(paras: list[str], min_chars: int, max_chars: int) -> list[str]:
    """짧은 문단은 이웃과 합치고(min_chars 이상이 되도록), 긴 문단은 나눈다."""
    out, cur = [], ""
    for p in paras:
        for piece in split_long(p, max_chars):
            if cur and len(cur) + 1 + len(piece) > max_chars:
                out.append(cur)
                cur = piece
            else:
                cur = f"{cur}\n{piece}".strip()
            if len(cur) >= min_chars:
                out.append(cur)
                cur = ""
    if cur:
        if out and len(out[-1]) + 1 + len(cur) <= max_chars:
            out[-1] = f"{out[-1]}\n{cur}"
        else:
            out.append(cur)
    return out


def meta_text(paper, with_meta: bool = True) -> str:
    if not with_meta:
        return f"{paper.title}\n{paper.abstract}"
    head = paper.title
    extra = " · ".join(x for x in [getattr(paper, "venue", ""), str(paper.year or "") if getattr(paper, "year", None) else ""] if x)
    kw = ", ".join(getattr(paper, "keywords", [])[:10])
    lines = [head] + ([extra] if extra else []) + ([f"키워드: {kw}"] if kw else []) + [paper.abstract]
    return "\n".join(lines)


def chunk_paper(paper, fulltext: dict | None, mode: str, min_chars: int = 300, max_chars: int = 800,
                section_max_chars: int = 1500) -> list[Chunk]:
    if mode not in MODES:
        raise ValueError(f"알 수 없는 청킹 방식: {mode}")
    pid = paper.paper_id
    first = Chunk(f"{pid}#0", meta_text(paper, with_meta=mode != "abstract"), section="abstract", role="abstract")
    if mode in ("abstract", "meta") or not fulltext:
        return [first]
    paras = [p["text"] if isinstance(p, dict) else p for p in fulltext.get("paragraphs", [])]
    sections = [(h, ps) for h, ps in split_sections(paras) if h != "front"]
    if not sections:  # 제목을 못 찾으면 문단 묶음만이라도 쓴다
        sections = [("본문", split_sections(paras)[0][1] if split_sections(paras) else [])]
    chunks = [first]
    n = 1
    for heading, ps in sections:
        role = role_of(heading)
        prefix = f"{paper.title} > {heading}\n"  # 청크만 봐도 어느 논문·어느 절인지 알도록
        for group in group_paragraphs(ps, section_max_chars):
            parent = "\n".join(group)
            if mode == "section":
                chunks.append(Chunk(f"{pid}#{n}", prefix + parent, section=heading, role=role))
                n += 1
                continue
            for child in pack_paragraphs(group, min_chars, max_chars):
                chunks.append(Chunk(f"{pid}#{n}", prefix + child,
                                    parent_text=prefix + parent if mode == "parent_child" else "",
                                    section=heading, role=role))
                n += 1
    return chunks


def group_paragraphs(paras: list[str], max_chars: int) -> list[list[str]]:
    """섹션을 max_chars 이하 문단 묶음(부모 청크)으로 나눈다. 너무 긴 문단 하나는 문장 경계에서 쪼갠다."""
    groups: list[list[str]] = [[]]
    size = 0
    for p in paras:
        for piece in split_long(p, max_chars):
            if groups[-1] and size + len(piece) + 1 > max_chars:
                groups.append([])
                size = 0
            groups[-1].append(piece)
            size += len(piece) + 1
    return [g for g in groups if g]


def build_chunks(papers, load_fulltext, mode: str, **kw) -> list[Chunk]:
    out = []
    for p in papers:
        out.extend(chunk_paper(p, load_fulltext(p.paper_id) if mode not in ("abstract", "meta") else None, mode, **kw))
    return out


def collapse_to_papers(hits: list[tuple[str, float]], top_n: int) -> list[tuple[str, float]]:
    """청크 결과를 논문 단위로 합친다. 같은 논문은 가장 높은 순위의 청크 하나만 남긴다."""
    seen, out = set(), []
    for cid, score in hits:
        pid = paper_of(cid)
        if pid in seen:
            continue
        seen.add(pid)
        out.append((pid, score))
        if len(out) >= top_n:
            break
    return out
