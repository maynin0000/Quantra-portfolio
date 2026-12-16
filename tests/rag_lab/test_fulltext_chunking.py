"""본문 수집·파싱·청킹 테스트 (네트워크·임베딩 모델 없이)."""
import json

import pytest

from rag_lab.chunking import (build_chunks, chunk_paper, collapse_to_papers, is_heading, references_start,
                              split_heading_prefix, split_long, split_sections)
from rag_lab.collect_openalex import merge, reconstruct_abstract, work_to_paper
from rag_lab.corpus import Paper, load_corpus, save_corpus
from rag_lab.retrievers import BM25Retriever, PaperLevel

BODY = [
    "재무연구 제30권",
    "Ⅰ. 서론",
    "본 연구는 한국 주식시장에서 가격 모멘텀 전략의 수익성을 검증한다. 과거 12개월 수익률 상위 종목을 매수한다.",
    "Ⅱ. 자료 및 방법론",
    "1.1 표본",
    "표본 기간은 2000년 1월부터 2020년 12월까지이며 유가증권시장 상장 보통주를 대상으로 한다.",
    "리밸런싱은 매월 말에 수행하고 거래비용 0.3%를 반영한다.",
    "Ⅲ. 실증 결과",
    "모멘텀 포트폴리오의 월평균 초과수익률은 0.85%이고 t값은 2.41이다. 샤프 비율은 0.62이다.",
    "Ⅳ. 결론",
    "가격 모멘텀은 한국 시장에서도 유의한 초과수익을 낸다.",
    "참고문헌",
    "Jegadeesh, N., and S. Titman, 1993, Returns to buying winners and selling losers.",
]


def paper(pid="W1", **kw):
    return Paper(pid, "한국 주식시장의 가격 모멘텀", "모멘텀 효과를 분석한다.", keywords=["모멘텀", "초과수익률"],
                 venue="재무연구", year=2021, **kw)


def test_openalex_abstract_is_rebuilt_in_order():
    inv = {"momentum": [0, 4], "profits": [1], "are": [2], "large": [3]}
    assert reconstruct_abstract(inv) == "momentum profits are large momentum"
    assert reconstruct_abstract(None) == ""


def test_work_to_paper_keeps_metadata_and_oa_link():
    w = {"id": "https://openalex.org/W123", "display_name": "Value premium", "publication_year": 2020,
         "doi": "https://doi.org/10.1/x", "language": "en", "cited_by_count": 7,
         "primary_location": {"source": {"display_name": "J. Fin"}},
         "best_oa_location": {"pdf_url": "https://e.org/a.pdf", "landing_page_url": "https://e.org/a", "license": "cc-by"},
         "keywords": [{"display_name": "Value"}], "authorships": [{"author": {"display_name": "Kim"}}],
         "abstract_inverted_index": {"hello": [0]}}
    p = work_to_paper(w, "value premium")
    assert (p.paper_id, p.doi, p.venue, p.oa_pdf_url, p.oa_license) == ("W123", "10.1/x", "J. Fin", "https://e.org/a.pdf", "cc-by")
    by_id = {}
    merge(by_id, p)
    merge(by_id, work_to_paper(w, "book-to-market"))
    assert by_id["W123"].found_by == ["value premium", "book-to-market"]


def test_old_kci_snapshot_still_loads(tmp_path):
    f = tmp_path / "papers.jsonl"
    f.write_text(json.dumps({"paper_id": "A1", "title": "t", "abstract": "a", "found_by": ["q"]}) + "\n", encoding="utf-8")
    [p] = load_corpus(f)
    assert p.source == "kci" and p.keywords == []
    save_corpus([p, paper()], f)
    assert [x.paper_id for x in load_corpus(f)] == ["A1", "W1"]


def test_heading_detection():
    for h in ["Ⅰ. 서론", "Ⅲ. 실증 결과", "2. 자료", "III. Data", "1.1 표본", "결 론", "Introduction"]:
        assert is_heading(h), h
    for t in ["2000년 1월부터 2020년 12월까지 표본을 구성하였다.", "1. 본 연구는 모멘텀 전략의 수익성을 한국 시장에서 오랜 기간 검증하였다."]:
        assert not is_heading(t), t


def test_sections_drop_references_and_front_matter_kept_separately():
    secs = dict(split_sections(BODY))
    assert list(secs) == ["front", "Ⅰ. 서론", "Ⅱ. 자료 및 방법론", "Ⅲ. 실증 결과", "Ⅳ. 결론"]
    assert "[1.1 표본]" in secs["Ⅱ. 자료 및 방법론"]
    assert not any("Jegadeesh" in p for ps in secs.values() for p in ps)


def test_split_long_respects_limit_and_sentence_boundaries():
    text = " ".join(f"문장{i}은 초과수익률을 설명한다." for i in range(40))
    parts = split_long(text, 120)
    assert all(len(p) <= 120 for p in parts) and len(parts) > 1
    assert all(p.endswith("다.") for p in parts)


@pytest.mark.parametrize("mode", ["abstract", "meta", "paragraph", "section", "parent_child"])
def test_chunk_modes(mode):
    ft = {"paragraphs": [{"page": 1, "text": t} for t in BODY]}
    chunks = chunk_paper(paper(), ft, mode, min_chars=50, max_chars=200, section_max_chars=400)
    assert chunks[0].paper_id == "W1#0" and "모멘텀 효과" in chunks[0].text
    assert ("키워드: 모멘텀" in chunks[0].text) == (mode != "abstract")
    if mode in ("abstract", "meta"):
        assert len(chunks) == 1
        return
    body = chunks[1:]
    assert {c.role for c in body} == {"intro", "data", "results", "conclusion"}
    assert all(c.text.startswith("한국 주식시장의 가격 모멘텀 > ") for c in body)  # 맥락 머리말
    assert any("t값은 2.41" in c.text for c in body)
    assert not any("Jegadeesh" in c.text for c in body)
    if mode == "parent_child":
        data = [c for c in body if c.role == "data"]
        assert all("표본 기간" in c.parent_text and "리밸런싱" in c.parent_text for c in data)


def test_paper_without_fulltext_falls_back_to_abstract():
    chunks = build_chunks([paper("W1"), paper("W2")], lambda pid: None, "parent_child")
    assert [c.paper_id for c in chunks] == ["W1#0", "W2#0"]


def test_collapse_keeps_best_chunk_per_paper():
    hits = [("W1#3", 0.9), ("W1#0", 0.8), ("W2#1", 0.7), ("W1#2", 0.6), ("W3#0", 0.5)]
    assert collapse_to_papers(hits, 2) == [("W1", 0.9), ("W2", 0.7)]


def test_fulltext_chunk_finds_answer_abstract_cannot():
    """초록에 없는 내용(거래비용 0.3%)은 본문 청크로만 찾을 수 있다."""
    ft = {"paragraphs": [{"page": 1, "text": t} for t in BODY]}
    other = Paper("W2", "가치주 프리미엄", "저PBR 가치주의 초과수익률을 분석한다. 거래비용은 다루지 않는다.")
    filler = [Paper(f"F{i}", f"배당 연구 {i}", "배당수익률과 기업가치의 관계를 본다.") for i in range(4)]  # BM25 IDF 가 0 이 되지 않게
    papers = [paper("W1"), other, *filler]
    q = "거래비용 반영 리밸런싱"
    abstract_only = PaperLevel(BM25Retriever(build_chunks(papers, lambda pid: None, "abstract")), "abstract")
    full = PaperLevel(BM25Retriever(build_chunks(papers, lambda pid: ft if pid == "W1" else None, "paragraph")), "paragraph")
    assert abstract_only.search(q, 2)[0][0] == "W2"
    assert full.search(q, 2)[0][0] == "W1"


def test_pdf_parse_two_column_and_headers(tmp_path, monkeypatch):
    fitz = pytest.importorskip("fitz")
    from rag_lab import fulltext
    from rag_lab.fulltext import parse_pdf

    monkeypatch.setattr(fulltext, "MIN_CHARS", 500)

    doc = fitz.open()
    left = ("Ⅰ. 서론\n\n" + "본 연구는 모멘텀 전략을 검증한다. " * 8, "Ⅱ. 자료\n\n" + "표본 기간은 2000년부터 2020년까지이다. " * 8)
    right = ("Ⅲ. 결과\n\n" + "초과수익률은 월 0.85%이다. " * 8, "Ⅳ. 결론\n\n" + "모멘텀은 유의하다. " * 8)
    for i in range(4):
        page = doc.new_page(width=595, height=842)
        page.insert_textbox(fitz.Rect(40, 20, 555, 40), "재무연구 제30권 제1호", fontname="korea")
        page.insert_textbox(fitz.Rect(40, 60, 290, 780), left[i % 2], fontname="korea", fontsize=9)
        page.insert_textbox(fitz.Rect(305, 60, 555, 780), right[i % 2], fontname="korea", fontsize=9)
        page.insert_textbox(fitz.Rect(280, 800, 320, 820), str(i + 1), fontname="helv")
    pdf = tmp_path / "t.pdf"
    doc.save(pdf)
    out = parse_pdf(pdf)
    texts = [p["text"] for p in out["paragraphs"]]
    assert out["ok"], out["reason"]
    assert not any("재무연구 제30권" in t for t in texts)  # 반복 머리글 제거
    assert not any(t.strip().isdigit() for t in texts)  # 쪽 번호 제거
    first_page = [p["text"] for p in out["paragraphs"] if p["page"] == 1]
    assert first_page.index("Ⅰ. 서론") < first_page.index("Ⅲ. 결과")  # 왼쪽 단을 먼저 읽음


# 실제 OA PDF 샘플에서 본 모양들 (영어 논문)
FILLER = "Prior studies document the anomaly across many markets and sample periods in detail."


def test_english_headings_from_real_pdfs():
    for h in ["Materials and Methods", "Discussion", "LITERATURE REVIEW AND HYPOTHESES DEVELOPMENT", "EMPIRICAL RESULTS",
              "3 DESCRIPTION OF THE DATA", "2. Data and Econometric Methodology", "Acknowledgments"]:
        assert is_heading(h), h
    # 수식 조각, 쪽 머리글, 표 머리글, 문장 조각은 제목이 아니다
    for t in ["2 −𝛽2𝜎𝑚 2 .", "20 A.L. Gehris et al.", "1 (Low Vol) 3 5 7 10 (High Vol)", "2 is the idiosyncratic",
              "10 year benchmark", "1 ×  =", "Animals", "Relationship of Leverage Policy to Ownership"]:
        assert not is_heading(t), t


def test_numbered_heading_glued_to_first_paragraph_is_split():
    assert split_heading_prefix("2. Data and Econometric Methodology This study employed the daily closing values of five indices.") == (
        "2. Data and Econometric Methodology", "This study employed the daily closing values of five indices.")
    assert split_heading_prefix("1. Introduction The presence of calendar anomalies in stock returns has attracted researchers.")[0] == "1. Introduction"
    # 각주("1 Among others, ...")와 짧은 문단은 건드리지 않는다
    assert split_heading_prefix("1 Among others, Ho and Kok (1995), Hui (2005) employed the non-parametric methods here.") is None
    assert split_heading_prefix("3. Results Short.") is None


def test_references_found_when_glued_or_missing_heading():
    body = [FILLER] * 10
    glued = body + ["References Amihud, Yakov, and Ruslan Goyenko. 2013. Mutual fund R2 as predictor of performance."]
    assert references_start(glued) == 10
    toc = ["References……………………………………… 77"] + body  # 목차 줄은 참고문헌이 아니다
    assert references_start(toc) is None
    no_heading = body + ["Fajardo, J. and Ferreira, R. (2008) Seasonal Effect on the Bovespa Index, Brazilian Business Review.",
                         "Pena, J. I. (1995) Daily Seasonalities and Stock Market Reform in Spain, Applied Financial Economics."]
    assert references_start(no_heading) == 10
    secs = split_sections(["1. Introduction " + FILLER + " More text follows here."] + body + no_heading[10:])
    assert [h for h, _ in secs] == ["1. Introduction"]
    assert not any("Fajardo" in p for _, ps in secs for p in ps)


def test_formula_glyphs_do_not_discard_readable_korean_body(tmp_path, monkeypatch):
    """한국 학술지 PDF: 수식 글자만 PUA 로 나오고 본문은 멀쩡하면 본문을 살리고 PUA 글자만 지운다."""
    fitz = pytest.importorskip("pymupdf")
    from rag_lab import fulltext

    monkeypatch.setattr(fulltext, "MIN_CHARS", 300)
    sentence = "비기대이익과 주가이익비율의 상호작용항을 추가한 결과 회귀계수는 유의하지 않았다. "
    pua = "".join(chr(0xE003 + i) for i in range(8))
    doc = fitz.open()
    for _ in range(2):
        page = doc.new_page(width=595, height=842)
        page.insert_textbox(fitz.Rect(40, 60, 555, 780), sentence * 6, fontname="korea")
    pdf = tmp_path / "k.pdf"
    doc.save(pdf)
    out = fulltext.parse_pdf(pdf)
    assert out["ok"], out["reason"]
    # 직접 PUA 를 섞어 판정 함수도 확인: 5% 정도는 통과, 대부분 깨졌으면 실패
    assert fulltext._garbage_ratio(sentence * 3 + pua) < fulltext.GARBLED_RATIO
    assert fulltext._garbage_ratio(pua * 20 + sentence) > fulltext.GARBLED_RATIO


def test_arabic_numbers_are_subsections_when_paper_uses_roman_top_level():
    paras = ["Ⅰ. 서론", "서론 문단입니다. " * 5, "Ⅱ. 연구 방법", "1. 연구 대상", "대상 문단입니다. " * 5,
             "2. 측정 방법", "측정 문단입니다. " * 5, "Ⅲ. 결론", "결론 문단입니다. " * 5]
    secs = dict(split_sections(paras))
    assert list(secs) == ["Ⅰ. 서론", "Ⅱ. 연구 방법", "Ⅲ. 결론"]
    assert "[1. 연구 대상]" in secs["Ⅱ. 연구 방법"] and "[2. 측정 방법]" in secs["Ⅱ. 연구 방법"]
    # 로마 숫자가 없으면 "1. Introduction" 은 그대로 큰 절
    assert [h for h, _ in split_sections(["1. Introduction", "Text here. " * 5, "2. Data", "More text. " * 5])] == [
        "front", "1. Introduction", "2. Data"][1:]
