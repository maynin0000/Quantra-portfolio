"""KCI 논문 초록을 다시 모아 JSONL 스냅숏으로 저장한다 (LLM·벡터DB 호출 없음).

사용:
    python -m rag_lab.collect_kci --per-query 20
환경변수 KCI_API_KEY 가 필요하다 (.env 지원). 키 값은 로그에 남기지 않는다.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import os
from pathlib import Path

from dotenv import load_dotenv

from data_pipeline.collectors.paper_collector import KciCollector
from rag_lab.corpus import DEFAULT_CORPUS, Paper, save_corpus
from rag_lab.source_constants import load_default_kci_queries

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
# httpx INFO 로그에는 API 키가 들어간 URL 이 찍히므로 끈다.
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)


async def collect(per_query: int, queries: list[str], pause: float) -> list[Paper]:
    api_key = os.getenv("KCI_API_KEY")
    if not api_key:
        raise SystemExit("KCI_API_KEY 가 없습니다. .env 에 넣어 주세요.")
    collector = KciCollector(api_key=api_key)
    by_id: dict[str, Paper] = {}
    for i, query in enumerate(queries, 1):
        rows = await collector.search_quant_papers(query=query, limit=per_query)
        for row in rows:
            pid = str(row["paper_id"])
            if pid not in by_id:
                by_id[pid] = Paper(pid, row["title"].strip(), row["abstract"].strip(), [])
            by_id[pid].found_by.append(query)
        logger.info("[%d/%d] '%s' -> %d건, 누적 고유 %d편", i, len(queries), query, len(rows), len(by_id))
        await asyncio.sleep(pause)
    return sorted(by_id.values(), key=lambda p: p.paper_id)


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-query", type=int, default=20)
    parser.add_argument("--out", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--pause", type=float, default=0.5, help="요청 사이 대기(초)")
    args = parser.parse_args()
    papers = asyncio.run(collect(args.per_query, load_default_kci_queries(), args.pause))
    save_corpus(papers, args.out)
    logger.info("저장: %s (%d편)", args.out, len(papers))


if __name__ == "__main__":
    main()
