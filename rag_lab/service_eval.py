"""실행 중인 추천 API(/ai/recommend/stream)에 평가 질문을 보내 서비스 경로 그대로 측정한다.

측정 항목
  - Recall@5 (근거 논문 기준): 답이 있는 질문에서, 응답의 근거 논문 5편 안에 정답 논문이 있는 비율.
      * served   : 실제로 화면에 나가는 근거(근거 부족이면 0편)로 계산
      * retrieved: 근거 부족으로 숨긴 후보까지 포함해 검색 자체의 성능으로 계산
  - 근거 부족 판단: 답 없는 질문을 '근거 부족'으로 거른 비율, 답 있는 질문을 잘못 거른 비율
  - 엔드투엔드 응답 시간 p50/p95 (요청 전송 → 마지막 'complete' 이벤트 수신)

LLM 설명 단계 포함 여부는 서버 쪽 설정(LLM_EXPLANATION=on/off)으로 정하고, --label 로 기록만 한다.

사용:
    python -m rag_lab.service_eval --url http://127.0.0.1:8000 --label llm-off
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from datetime import datetime
from pathlib import Path

import httpx

from rag_lab.evaluate import load_questions

EVAL_SET = Path("data/rag_lab/eval_set.jsonl")
OUT_DIR = Path("results/rag_lab")


def ask(client: httpx.Client, url: str, query: str, top_n: int) -> tuple[dict, float]:
    t0 = time.perf_counter()
    final: dict = {}
    with client.stream("POST", f"{url}/ai/recommend/stream", json={"user_input": query, "top_n": top_n}) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith("data: "):
                continue
            event = json.loads(line[6:])
            if event.get("status") in ("complete", "error"):
                final = event
    return final, (time.perf_counter() - t0) * 1000


def pct(values: list[float], q: float) -> float:
    values = sorted(values)
    if not values:
        return float("nan")
    k = (len(values) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--questions", type=Path, default=EVAL_SET)
    ap.add_argument("--label", default="llm-off")
    ap.add_argument("--top-n", type=int, default=5, help="요청의 추천 종목 수")
    ap.add_argument("--warmup", type=int, default=2, help="측정 전에 버리는 요청 수 (모델 첫 호출 지연 제외)")
    args = ap.parse_args(argv)

    questions = load_questions(args.questions)
    rows = []
    with httpx.Client(timeout=300) as client:
        for q in questions[: args.warmup]:
            ask(client, args.url, q.query, args.top_n)
        for q in questions:
            final, ms = ask(client, args.url, q.query, args.top_n)
            ev = final.get("evidence") or {}
            served = [p["paper_id"] for p in ev.get("papers", [])][:5]
            retrieved = (served or [p["paper_id"] for p in ev.get("candidates", [])])[:5]
            rows.append({
                "qid": q.qid, "scope": q.scope, "style": q.style, "answerable": q.answerable,
                "status": final.get("status"), "evidence_status": ev.get("status"),
                "top_score": ev.get("top_score"), "served": served, "retrieved": retrieved,
                "hit_served": bool(set(served) & set(q.relevant)),
                "hit_retrieved": bool(set(retrieved) & set(q.relevant)),
                "n_stocks": len(final.get("data") or []), "ms": round(ms, 1),
            })
            print(f"{q.qid} {ev.get('status')!s:12} top={ev.get('top_score')} hit={rows[-1]['hit_served']} {ms:.0f}ms")

    ans = [r for r in rows if r["answerable"]]
    none = [r for r in rows if not r["answerable"]]
    lat = [r["ms"] for r in rows]
    summary = {
        "label": args.label,
        "n_questions": len(rows),
        "n_answerable": len(ans),
        "recall@5_served": sum(r["hit_served"] for r in ans) / len(ans),
        "recall@5_retrieved": sum(r["hit_retrieved"] for r in ans) / len(ans),
        "recall@5_retrieved_by_scope": {
            s: round(sum(r["hit_retrieved"] for r in ans if r["scope"] == s) / max(1, sum(r["scope"] == s for r in ans)), 3)
            for s in ("abstract", "body")
        },
        "unanswerable_rejected": sum(r["evidence_status"] == "insufficient" for r in none) / max(1, len(none)),
        "answerable_wrongly_rejected": sum(r["evidence_status"] == "insufficient" for r in ans) / len(ans),
        "status_counts": {s: sum(r["evidence_status"] == s for r in rows) for s in {r["evidence_status"] for r in rows}},
        "errors": sum(r["status"] != "complete" for r in rows),
        "latency_ms_p50": round(statistics.median(lat), 1),
        "latency_ms_p95": round(pct(lat, 0.95), 1),
    }
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"service-{stamp}-{args.label}.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print(f"저장: {out}")


if __name__ == "__main__":
    main()
