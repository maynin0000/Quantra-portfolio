"""오픈액세스 논문 PDF 를 내려받아 문단 텍스트로 바꾼다.

사용 (저장소 루트에서):
    python -m rag_lab.fulltext download --limit 10   # OpenAlex 가 알려 준 OA PDF 링크만, robots.txt 준수
    python -m rag_lab.fulltext parse                 # data/rag_lab/fulltext/<id>.json 생성
    python -m rag_lab.fulltext report                # 파싱 성공률·분량 요약

원칙
- 검색 결과 페이지를 긁지 않는다. OpenAlex 메타데이터의 oa_pdf_url 만 받는다.
- robots.txt 가 막은 주소는 받지 않고, 같은 사이트에는 --delay 초 간격을 둔다.
- PDF 와 추출 텍스트는 data/rag_lab/ 아래에만 둔다 (.gitignore). 저장소에는 올리지 않는다.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import statistics
import time
from pathlib import Path
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

from rag_lab.corpus import DEFAULT_CORPUS, load_corpus

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

PDF_DIR = Path("data/rag_lab/pdf")
TEXT_DIR = Path("data/rag_lab/fulltext")
USER_AGENT = "rag-lab-research/0.1 (personal non-commercial research; open-access PDFs only)"
MAX_BYTES = 30 * 1024 * 1024
MIN_CHARS = 3000  # 이보다 짧으면 본문 추출 실패로 보고 초록으로 대체


# ---------------------------------------------------------------- 내려받기
class PoliteFetcher:
    def __init__(self, client, delay: float):
        self.client, self.delay = client, delay
        self.robots: dict[str, RobotFileParser | None] = {}
        self.last_hit: dict[str, float] = {}

    def allowed(self, url: str) -> bool:
        host = urlparse(url).scheme + "://" + urlparse(url).netloc
        if host not in self.robots:
            rp = RobotFileParser()
            try:
                r = self.client.get(host + "/robots.txt", timeout=15)
                rp.parse(r.text.splitlines() if r.status_code == 200 else [])
            except Exception:  # robots.txt 를 못 읽으면 보수적으로 막는다
                rp = None
            self.robots[host] = rp
        rp = self.robots[host]
        return rp is not None and rp.can_fetch(USER_AGENT, url)

    def get(self, url: str):
        host = urlparse(url).netloc
        wait = self.delay - (time.monotonic() - self.last_hit.get(host, 0))
        if wait > 0:
            time.sleep(wait)
        self.last_hit[host] = time.monotonic()
        return self.client.get(url, timeout=60, follow_redirects=True)


def download(papers, limit: int | None, delay: float, workers: int = 8) -> dict:
    """사이트별로 묶어 사이트 안에서는 순서대로(delay 초 간격), 서로 다른 사이트는 workers 개까지 동시에 받는다."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    import httpx

    PDF_DIR.mkdir(parents=True, exist_ok=True)
    stats = {"tried": 0, "ok": 0, "cached": 0, "robots": 0, "not_pdf": 0, "too_big": 0, "error": 0}
    targets = [p for p in papers if p.oa_pdf_url]
    if limit:
        targets = targets[:limit]
    by_host: dict[str, list] = {}
    for p in targets:
        by_host.setdefault(urlparse(p.oa_pdf_url).netloc, []).append(p)
    lock = threading.Lock()
    done = [0]

    def bump(key: str) -> None:
        with lock:
            stats[key] += 1

    def one_host(client, group) -> None:
        f = PoliteFetcher(client, delay)  # 사이트마다 따로: robots.txt 캐시와 요청 간격이 섞이지 않게
        for p in group:
            dest = PDF_DIR / f"{p.paper_id}.pdf"
            if dest.exists():
                bump("cached")
            else:
                bump("tried")
                try:
                    if not f.allowed(p.oa_pdf_url):
                        bump("robots")
                    else:
                        r = f.get(p.oa_pdf_url)
                        body = r.content
                        if r.status_code != 200 or not body.startswith(b"%PDF"):
                            bump("not_pdf")
                        elif len(body) > MAX_BYTES:
                            bump("too_big")
                        else:
                            tmp = dest.with_suffix(".part")
                            tmp.write_bytes(body)
                            tmp.replace(dest)  # 중간에 끊겨도 반쯤 쓴 PDF 가 남지 않게
                            bump("ok")
                except Exception as e:  # 한 편 실패가 전체를 멈추지 않게
                    logger.warning("%s 실패: %s", p.paper_id, type(e).__name__)
                    bump("error")
            with lock:
                done[0] += 1
                if done[0] % 50 == 0:
                    logger.info("[%d/%d] %s", done[0], len(targets), stats)

    logger.info("대상 %d편, 사이트 %d곳, 동시 %d곳", len(targets), len(by_host), workers)
    # 논문이 많은 사이트부터 시작해야 전체가 빨리 끝난다
    groups = sorted(by_host.values(), key=len, reverse=True)
    with httpx.Client(headers={"User-Agent": USER_AGENT}) as client, ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda g: one_host(client, g), groups))
    return stats


# ---------------------------------------------------------------- PDF -> 문단
def _order_blocks(blocks: list[tuple], width: float) -> list[tuple]:
    """2단 편집 페이지는 왼쪽 단을 다 읽고 오른쪽 단을 읽는다. 양쪽에 걸친 블록(제목·표)은 y 순서로 끼운다."""
    mid = width / 2
    left = [b for b in blocks if b[2] <= mid + 10]
    right = [b for b in blocks if b[0] >= mid - 10]
    if len(left) < 2 or len(right) < 2:
        return sorted(blocks, key=lambda b: (round(b[1]), b[0]))
    full = [b for b in blocks if b not in left and b not in right]
    col_top = min(b[1] for b in left + right)
    above = [b for b in full if b[1] < col_top]
    below = [b for b in full if b[1] >= col_top]
    by_y = lambda bs: sorted(bs, key=lambda b: b[1])
    return by_y(above) + by_y(left) + by_y(right) + by_y(below)


def _clean_block(text: str) -> str:
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # 영어 줄끝 하이픈
    text = re.sub(r"(?<=[가-힣])\n(?=[가-힣])", " ", text)
    text = re.sub(r"\s*\n\s*", " ", text)
    return re.sub(r"\s{2,}", " ", text).strip()


_PUA = re.compile(r"[-�]")
# 깨진 글자 비율이 이보다 크면 본문을 버린다. 한국 학술지 PDF 는 수식만 PUA 글자라 2~7% 가 흔해서 2% 는 너무 엄격했다.
GARBLED_RATIO = 0.15


def _garbage_ratio(text: str) -> float:
    if not text:
        return 1.0
    bad = sum(1 for c in text if c == "�" or 0xE000 <= ord(c) <= 0xF8FF)
    return bad / len(text)


def parse_pdf(path: Path) -> dict:
    import pymupdf as fitz  # PyMuPDF (옛 이름 fitz 는 경고를 낸다)

    doc = fitz.open(path)
    pages = []
    for page in doc:
        blocks = [b for b in page.get_text("blocks") if b[6] == 0 and b[4].strip()]  # 6: 0=텍스트 블록
        pages.append([(_clean_block(b[4]), b) for b in _order_blocks(blocks, page.rect.width)])
    # 머리글·바닥글: 여러 쪽에 똑같이 나오는 짧은 줄, 쪽 번호
    counts: dict[str, int] = {}
    for blocks in pages:
        for t in {re.sub(r"\d+", "#", t) for t, _ in blocks if len(t) < 120}:
            counts[t] = counts.get(t, 0) + 1
    repeated = {t for t, c in counts.items() if len(pages) >= 4 and c >= max(3, len(pages) * 0.3)}
    paragraphs = []
    for pno, blocks in enumerate(pages, 1):
        for t, _ in blocks:
            if not t or re.fullmatch(r"[-–\s\d]+", t) or re.sub(r"\d+", "#", t) in repeated:
                continue
            paragraphs.append({"page": pno, "text": t})
    garbage = _garbage_ratio(" ".join(p["text"] for p in paragraphs))
    # 수식 글꼴은 사용자 정의 영역(PUA) 글자로 나오는 일이 많다. 본문 글자는 멀쩡하므로 그 글자만 지운다.
    for p in paragraphs:
        p["text"] = re.sub(r"\s{2,}", " ", _PUA.sub(" ", p["text"])).strip()
    paragraphs = [p for p in paragraphs if p["text"]]
    body = " ".join(p["text"] for p in paragraphs)
    ok, reason = True, ""
    if len(body) < MIN_CHARS:
        ok, reason = False, f"too_short({len(body)})"  # 스캔본이거나 텍스트 레이어 없음
    elif garbage > GARBLED_RATIO:
        ok, reason = False, f"garbled({garbage:.1%})"  # 글꼴 인코딩 깨짐
    return {"n_pages": len(pages), "n_chars": len(body), "ok": ok, "reason": reason, "parser": f"pymupdf {fitz.VersionBind}",
            "paragraphs": paragraphs}


def parse_all(papers) -> None:
    TEXT_DIR.mkdir(parents=True, exist_ok=True)
    for p in papers:
        pdf = PDF_DIR / f"{p.paper_id}.pdf"
        if not pdf.exists():
            continue
        try:
            out = parse_pdf(pdf)
        except Exception as e:
            out = {"ok": False, "reason": f"error({type(e).__name__})", "paragraphs": []}
        out["paper_id"] = p.paper_id
        out["pdf_sha1"] = hashlib.sha1(pdf.read_bytes()).hexdigest()
        out["license"] = p.oa_license
        (TEXT_DIR / f"{p.paper_id}.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")


def load_fulltext(paper_id: str, text_dir: Path = TEXT_DIR) -> dict | None:
    f = Path(text_dir) / f"{paper_id}.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text(encoding="utf-8"))
    return d if d.get("ok") else None


def report(papers) -> dict:
    with_link = [p for p in papers if p.oa_pdf_url]
    pdfs = [p for p in with_link if (PDF_DIR / f"{p.paper_id}.pdf").exists()]
    parsed = [json.loads((TEXT_DIR / f"{p.paper_id}.json").read_text(encoding="utf-8"))
              for p in pdfs if (TEXT_DIR / f"{p.paper_id}.json").exists()]
    ok = [d for d in parsed if d.get("ok")]
    reasons: dict[str, int] = {}
    for d in parsed:
        if not d.get("ok"):
            key = d.get("reason", "?").split("(")[0]
            reasons[key] = reasons.get(key, 0) + 1
    abs_len = [len(p.abstract) for p in papers if p.abstract]
    return {
        "papers": len(papers), "oa_pdf_link": len(with_link), "pdf_downloaded": len(pdfs),
        "parsed_ok": len(ok), "parse_fail_reasons": reasons,
        "median_abstract_chars": statistics.median(abs_len) if abs_len else 0,
        "median_fulltext_chars": statistics.median([d["n_chars"] for d in ok]) if ok else 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["download", "parse", "report"])
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--delay", type=float, default=3.0, help="같은 사이트 요청 간격(초)")
    parser.add_argument("--workers", type=int, default=8, help="동시에 받는 사이트 수 (한 사이트 안에서는 순서대로)")
    args = parser.parse_args()
    papers = load_corpus(args.corpus)
    if args.step == "download":
        logger.info("결과: %s", download(papers, args.limit, args.delay, args.workers))
    elif args.step == "parse":
        parse_all(papers)
    print(json.dumps(report(papers), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
