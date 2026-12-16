"""OpenAlex 공식 API 로 논문 메타데이터·초록·오픈액세스 PDF 링크를 모은다 (크롤링 없음).

사용 (저장소 루트에서):
    python -m rag_lab.collect_openalex --max-per-query 200
    python -m rag_lab.collect_openalex --dry-run          # 요청 수만 계산

- 키 없이 동작한다. 키 없는 요청은 하루 한도가 작으므로 한 번에 최대 200건(per_page=200)씩 받아 요청 수를 줄인다.
- OPENALEX_API_KEY(선택)가 있으면 붙인다. 키 값은 로그에 남기지 않는다.
- OPENALEX_MAILTO(선택)가 있으면 polite pool 용 mailto 를 붙인다.
- 기존 papers.jsonl 이 있으면 합친다 (같은 논문은 검색어만 추가).
"""
from __future__ import annotations

import argparse
import logging
import os
import time
from pathlib import Path

from rag_lab.corpus import DEFAULT_CORPUS, Paper, load_corpus, save_corpus
from rag_lab.source_constants import load_default_kci_queries

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)  # URL 에 키가 들어갈 수 있으므로 끈다
logger = logging.getLogger(__name__)

API = "https://api.openalex.org/works"
SELECT = ",".join([
    "id", "doi", "display_name", "publication_year", "language", "type", "primary_location",
    "best_oa_location", "open_access", "keywords", "cited_by_count", "authorships", "abstract_inverted_index",
])
DEFAULT_FILTER = "type:article,has_abstract:true"

# 한국어 검색어는 KCI 수집과 같은 운영 코드 목록을 쓰고, 결과가 적어 영어 검색어를 함께 쓴다.
ENGLISH_QUERIES = [
    "value premium stock returns", "book-to-market anomaly", "earnings yield stock returns",
    "profitability anomaly stock returns", "quality minus junk", "accruals anomaly",
    "price momentum stock returns", "short-term reversal stock returns", "earnings momentum post-earnings announcement drift",
    "low volatility anomaly", "idiosyncratic volatility puzzle", "betting against beta",
    "dividend yield return predictability", "size effect small firm", "investor sentiment stock returns",
    "factor investing", "smart beta", "Korean stock market anomaly", "Korea stock returns factor",
    "ESG stock returns", "tail risk stock returns", "financial distress risk stock returns",
]


def reconstruct_abstract(inverted: dict[str, list[int]] | None) -> str:
    """OpenAlex 는 저작권 때문에 초록을 '단어 -> 위치 목록' 으로 준다. 원래 문장으로 되돌린다."""
    if not inverted:
        return ""
    pos = {}
    for word, idxs in inverted.items():
        for i in idxs:
            pos[i] = word
    return " ".join(pos[i] for i in sorted(pos))


def work_to_paper(w: dict, query: str) -> Paper:
    best = w.get("best_oa_location") or {}
    oa = w.get("open_access") or {}
    venue = ((w.get("primary_location") or {}).get("source") or {}).get("display_name") or ""
    return Paper(
        paper_id=w["id"].rsplit("/", 1)[-1],  # 예: W2741809807
        title=(w.get("display_name") or "").strip(),
        abstract=reconstruct_abstract(w.get("abstract_inverted_index")).strip(),
        found_by=[query],
        source="openalex",
        year=w.get("publication_year"),
        venue=venue,
        doi=(w.get("doi") or "").replace("https://doi.org/", ""),
        language=w.get("language") or "",
        authors=[a["author"]["display_name"] for a in (w.get("authorships") or [])[:10] if a.get("author")],
        keywords=[k["display_name"] for k in (w.get("keywords") or []) if k.get("display_name")],
        cited_by=w.get("cited_by_count"),
        oa_pdf_url=best.get("pdf_url") or "",
        oa_landing_url=best.get("landing_page_url") or oa.get("oa_url") or "",
        oa_license=best.get("license") or "",
    )


def merge(by_id: dict[str, Paper], paper: Paper) -> None:
    old = by_id.get(paper.paper_id)
    if old is None:
        by_id[paper.paper_id] = paper
    else:
        old.found_by.extend(q for q in paper.found_by if q not in old.found_by)


def fetch_query(client, query: str, max_results: int, flt: str, params_extra: dict) -> list[dict]:
    """cursor 페이지네이션으로 최대 max_results 건. 요청 수를 돌려주려고 결과와 함께 센다."""
    out, cursor = [], "*"
    while cursor and len(out) < max_results:
        params = {"search": query, "filter": flt, "per_page": min(200, max_results - len(out)),
                  "cursor": cursor, "select": SELECT, **params_extra}
        r = client.get(API, params=params)
        if r.status_code != 200:
            raise SystemExit(f"OpenAlex 응답 {r.status_code}: {r.text[:300]}")
        data = r.json()
        fetch_query.requests += 1
        out.extend(data.get("results", []))
        cursor = data.get("meta", {}).get("next_cursor") if data.get("results") else None
    return out


fetch_query.requests = 0


def main() -> None:
    from dotenv import load_dotenv

    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-per-query", type=int, default=200)
    parser.add_argument("--lang", choices=["ko", "en", "both"], default="both")
    parser.add_argument("--filter", default=DEFAULT_FILTER)
    parser.add_argument("--out", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--pause", type=float, default=0.2)
    parser.add_argument("--fresh", action="store_true", help="기존 papers.jsonl 과 합치지 않고 새로 만든다")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    queries = (load_default_kci_queries() if args.lang in ("ko", "both") else []) + \
              (ENGLISH_QUERIES if args.lang in ("en", "both") else [])
    max_req = len(queries) * -(-args.max_per_query // 200)
    logger.info("검색어 %d개, 최대 요청 %d회 (키 없는 하루 한도 약 100회)", len(queries), max_req)
    if args.dry_run:
        return

    import httpx

    extra = {}
    if os.getenv("OPENALEX_API_KEY"):
        extra["api_key"] = os.getenv("OPENALEX_API_KEY")
    if os.getenv("OPENALEX_MAILTO"):
        extra["mailto"] = os.getenv("OPENALEX_MAILTO")

    by_id: dict[str, Paper] = {}
    if args.out.exists() and not args.fresh:
        for p in load_corpus(args.out):
            by_id[p.paper_id] = p
        logger.info("기존 %d편과 합칩니다", len(by_id))

    with httpx.Client(timeout=30, headers={"User-Agent": "rag-lab-research/0.1"}) as client:
        for i, q in enumerate(queries, 1):
            works = fetch_query(client, q, args.max_per_query, args.filter, extra)
            for w in works:
                p = work_to_paper(w, q)
                if p.title and p.abstract:
                    merge(by_id, p)
            logger.info("[%d/%d] '%s' -> %d건, 누적 %d편, 요청 %d회", i, len(queries), q, len(works),
                        len(by_id), fetch_query.requests)
            time.sleep(args.pause)

    papers = sorted(by_id.values(), key=lambda p: p.paper_id)
    save_corpus(papers, args.out)
    n_pdf = sum(bool(p.oa_pdf_url) for p in papers)
    logger.info("저장: %s (%d편, OA PDF 링크 %d편 = %.0f%%)", args.out, len(papers), n_pdf,
                100 * n_pdf / max(1, len(papers)))


if __name__ == "__main__":
    main()
