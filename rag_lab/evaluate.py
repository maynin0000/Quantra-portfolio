"""같은 코퍼스·같은 질문 세트로 검색 방식들을 비교 측정한다.

사용 (저장소 루트에서):
    python -m rag_lab.evaluate --runs 3
결과: results/rag_lab/<시각>.json, .md
"""
from __future__ import annotations

import argparse
import json
import logging
import platform
import statistics
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from rag_lab.chunking import MODES, build_chunks
from rag_lab.corpus import DEFAULT_CORPUS, corpus_fingerprint, load_corpus
from rag_lab.fulltext import TEXT_DIR, load_fulltext
from rag_lab.metrics import ndcg_at_k, percentile, recall_at_k, reciprocal_rank
from rag_lab.source_constants import load_factor_synonyms

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)
DEFAULT_EVAL = Path("data/rag_lab/eval_set.jsonl")


@dataclass
class Question:
    qid: str
    query: str
    relevant: list[str]
    answerable: bool
    factor: str = ""
    style: str = ""  # term(용어형) / casual(구어체)
    scope: str = ""  # abstract(초록만 봐도 답 나옴) / body(본문에만 근거) / none(답 없음)


def load_questions(path: Path) -> list[Question]:
    with Path(path).open(encoding="utf-8") as f:
        return [Question(**json.loads(line)) for line in f if line.strip()]


def choose_threshold(pairs: list[tuple[float, bool]]) -> float:
    """1등 점수 >= 문턱이면 답하고, 아니면 '근거 부족'. 균형 정확도가 최대인 문턱을 고른다."""
    pos = [s for s, a in pairs if a]
    neg = [s for s, a in pairs if not a]
    if not pos or not neg:
        return float("-inf")
    best, best_t = -1.0, float("-inf")
    for t in sorted({s for s, _ in pairs}):
        tpr = sum(s >= t for s in pos) / len(pos)  # 답이 있는 질문에 답한 비율
        tnr = sum(s < t for s in neg) / len(neg)  # 답이 없는 질문을 거절한 비율
        if (tpr + tnr) / 2 > best:
            best, best_t = (tpr + tnr) / 2, t
    return best_t


def abstention_cv(top1: dict[str, float], questions: list[Question]) -> dict:
    """2-겹 교차검증: 한쪽 절반으로 문턱을 정하고 다른 절반에서 잰다 (같은 데이터로 정하고 재지 않기)."""
    folds = [questions[0::2], questions[1::2]]
    correct_abstain = wrong_abstain = n_neg = n_pos = 0
    thresholds = []
    for i in (0, 1):
        dev, test = folds[i], folds[1 - i]
        t = choose_threshold([(top1[q.qid], q.answerable) for q in dev])
        thresholds.append(t)
        for q in test:
            abstain = top1[q.qid] < t
            if q.answerable:
                n_pos += 1
                wrong_abstain += abstain
            else:
                n_neg += 1
                correct_abstain += abstain
    return {
        "thresholds": thresholds,
        "unanswerable_rejected": correct_abstain / n_neg if n_neg else None,
        "answerable_wrongly_rejected": wrong_abstain / n_pos if n_pos else None,
    }


def evaluate(retriever, questions: list[Question], runs: int, top_n: int = 10) -> dict:
    latencies: dict[str, list[float]] = {q.qid: [] for q in questions}
    rankings: dict[str, list[tuple[str, float]]] = {}
    retriever.search(questions[0].query, top_n)  # 워밍업 (첫 호출의 지연 제외)
    for _ in range(runs):
        for q in questions:
            t0 = time.perf_counter()
            hits = retriever.search(q.query, top_n)
            latencies[q.qid].append((time.perf_counter() - t0) * 1000)
            rankings[q.qid] = hits
    answerable = [q for q in questions if q.answerable]
    ranked = {qid: [pid for pid, _ in hits] for qid, hits in rankings.items()}
    per_query_ms = [statistics.median(v) for v in latencies.values()]
    top1 = {qid: (hits[0][1] if hits else float("-inf")) for qid, hits in rankings.items()}
    return {
        "name": retriever.name,
        "n_answerable": len(answerable),
        "recall@1": statistics.mean(recall_at_k(ranked[q.qid], q.relevant, 1) for q in answerable),
        "recall@5": statistics.mean(recall_at_k(ranked[q.qid], q.relevant, 5) for q in answerable),
        "recall@10": statistics.mean(recall_at_k(ranked[q.qid], q.relevant, 10) for q in answerable),
        "mrr@10": statistics.mean(reciprocal_rank(ranked[q.qid], q.relevant, 10) for q in answerable),
        "ndcg@5": statistics.mean(ndcg_at_k(ranked[q.qid], q.relevant, 5) for q in answerable),
        "latency_ms_p50": percentile(per_query_ms, 50),
        "latency_ms_p95": percentile(per_query_ms, 95),
        "recall@5_by_scope": {
            scope: statistics.mean(recall_at_k(ranked[q.qid], q.relevant, 5) for q in answerable if q.scope == scope)
            for scope in sorted({q.scope for q in answerable if q.scope})
        },
        "abstention": abstention_cv(top1, questions) if any(not q.answerable for q in questions) else None,
        "rankings": {qid: hits for qid, hits in rankings.items()},
    }


def build(names: list[str], papers, args, mode: str = "abstract"):
    """papers 자리에 청크 목록이 들어온다 (abstract 방식이면 논문당 청크 1개)."""
    from rag_lab import retrievers as R

    built, cache = [], {}

    def dense():
        if "dense" not in cache:
            if args.dense_model.startswith("openai:"):
                cache["dense"] = R.OpenAIDenseRetriever(papers, args.dense_model, tpm=args.openai_tpm)
            else:
                cache["dense"] = R.DenseRetriever(papers, args.dense_model, device=args.device)
        return cache["dense"]

    def bm25():
        if "bm25" not in cache:
            cache["bm25"] = R.BM25Retriever(papers)
        return cache["bm25"]

    for name in names:
        if name == "current":
            if mode not in ("abstract", "meta"):
                logger.info("current 는 초록 방식에서만 잽니다 (%s 건너뜀)", mode)
                continue
            built.append(R.CurrentLogicRetriever(papers, dense(), load_factor_synonyms()))
        elif name == "dense":
            built.append(dense())
        elif name == "bm25":
            built.append(bm25())
        elif name == "hybrid":
            built.append(R.HybridRetriever(dense(), bm25()))
        elif name == "hybrid+rerank":
            built.append(R.RerankRetriever(R.HybridRetriever(dense(), bm25()), papers, args.reranker, args.rerank_candidates,
                                         device=args.rerank_device))
        elif name == "dense+rerank":
            built.append(R.RerankRetriever(dense(), papers, args.reranker, args.rerank_candidates, device=args.rerank_device))
        else:
            raise SystemExit(f"알 수 없는 방식: {name}")
    return [R.PaperLevel(r, mode) for r in built]


def to_markdown(report: dict) -> str:
    lines = [
        f"# RAG 검색 비교 ({report['timestamp']})",
        "",
        f"- 코퍼스: {report['corpus']['n_papers']}편 (fingerprint {report['corpus']['fingerprint']}), "
        f"본문 추출 성공 {report['corpus'].get('n_fulltext', 0)}편",
        "- 청킹별 문서 수: " + ", ".join(f"{m} {n}개" for m, n in report.get("chunks", {}).items()),
        f"- 질문: 답 있는 질문 {report['questions']['answerable']}개, 답 없는 질문 {report['questions']['unanswerable']}개",
        f"- 반복: {report['runs']}회, 지연은 질문별 중앙값의 백분위수 ({report['env'].get('device', 'cpu').upper()}, 모델 로딩·코퍼스 임베딩 제외)",
        f"- 환경: {report['env']['platform']}, Python {report['env']['python']}",
        "",
        "| 방식 | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@5 | p50 ms | p95 ms | 답 없는 질문 거절 | 답 있는 질문 오거절 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in report["results"]:
        ab = r["abstention"] or {}
        fmt = lambda v: "-" if v is None else f"{v:.0%}"
        lines.append(
            f"| {r['name']} | {r['recall@1']:.3f} | {r['recall@5']:.3f} | {r['recall@10']:.3f} | {r['mrr@10']:.3f} | "
            f"{r['ndcg@5']:.3f} | {r['latency_ms_p50']:.1f} | {r['latency_ms_p95']:.1f} | "
            f"{fmt(ab.get('unanswerable_rejected'))} | {fmt(ab.get('answerable_wrongly_rejected'))} |"
        )
    scopes = sorted({s for r in report["results"] for s in r.get("recall@5_by_scope", {})})
    if scopes:
        lines += ["", "질문 종류별 Recall@5 (abstract: 초록에 근거가 있는 질문, body: 본문에만 근거가 있는 질문)", "",
                  "| 방식 | " + " | ".join(scopes) + " |", "| --- |" + " --- |" * len(scopes)]
        for r in report["results"]:
            by = r.get("recall@5_by_scope", {})
            lines.append(f"| {r['name']} | " + " | ".join(f"{by[s]:.3f}" if s in by else "-" for s in scopes) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--eval", type=Path, default=DEFAULT_EVAL)
    parser.add_argument("--configs", nargs="+",
                        default=["current", "dense", "bm25", "hybrid", "dense+rerank", "hybrid+rerank"])
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--dense-model", default="BAAI/bge-m3",
                        help="openai:text-embedding-3-small 처럼 쓰면 OpenAI 임베딩 (유료, .env 의 OPENAI_API_KEY)")
    parser.add_argument("--openai-tpm", type=int, default=900_000, help="OpenAI 분당 토큰 한도 (계정 한도보다 약간 낮게)")
    parser.add_argument("--reranker", default="BAAI/bge-reranker-v2-m3")
    parser.add_argument("--rerank-candidates", type=int, default=30)
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda (auto: GPU 가 있으면 cuda)")
    parser.add_argument("--rerank-device", default=None, help="리랭커만 다른 장치에 (기본: --device 와 같음)")
    parser.add_argument("--fp16", action="store_true", help="GPU 에서 fp16 (VRAM 절약, GPU 에 따라 더 느릴 수 있음)")
    parser.add_argument("--out-dir", type=Path, default=Path("results/rag_lab"))
    parser.add_argument("--chunking", nargs="+", default=["abstract"], choices=list(MODES),
                        help="여러 개 주면 같은 질문으로 차례로 잰다")
    parser.add_argument("--fulltext-dir", type=Path, default=TEXT_DIR)
    parser.add_argument("--child-chars", type=int, default=800)
    parser.add_argument("--parent-chars", type=int, default=1500)
    args = parser.parse_args()

    if args.device == "auto":
        import torch

        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    args.rerank_device = args.rerank_device or args.device
    if args.fp16:
        from rag_lab import retrievers

        retrievers.HALF_ON_GPU = True
    papers = load_corpus(args.corpus)
    questions = load_questions(args.eval)
    known = {p.paper_id for p in papers}
    missing = sorted({pid for q in questions for pid in q.relevant} - known)
    if missing:
        raise SystemExit(f"평가 세트의 정답 논문이 코퍼스에 없습니다: {missing[:5]}...")

    results, chunk_counts = [], {}
    loader = lambda pid: load_fulltext(pid, args.fulltext_dir)
    n_fulltext = sum(loader(p.paper_id) is not None for p in papers)
    for mode in args.chunking:
        chunks = build_chunks(papers, loader, mode, max_chars=args.child_chars, section_max_chars=args.parent_chars)
        chunk_counts[mode] = len(chunks)
        logger.info("청킹 %s: 문서 %d개", mode, len(chunks))
        for retriever in build(args.configs, chunks, args, mode):
            logger.info("측정: %s", retriever.name)
            results.append(evaluate(retriever, questions, args.runs))

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    report = {
        "timestamp": stamp,
        "corpus": {"path": str(args.corpus), "n_papers": len(papers), "fingerprint": corpus_fingerprint(papers),
                   "n_fulltext": n_fulltext},
        "chunks": chunk_counts,
        "chunk_chars": {"child": args.child_chars, "parent": args.parent_chars},
        "questions": {"answerable": sum(q.answerable for q in questions),
                      "unanswerable": sum(not q.answerable for q in questions)},
        "runs": args.runs,
        "models": {"dense": args.dense_model, "reranker": args.reranker},
        "env": {"platform": platform.platform(), "python": platform.python_version(), "cpu": platform.processor(), "device": args.device,
                "rerank_device": args.rerank_device, "fp16": args.fp16},
        "results": results,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"{stamp}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    md = to_markdown(report)
    (args.out_dir / f"{stamp}.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
