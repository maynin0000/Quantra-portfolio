"""논문 코퍼스 스냅숏(JSONL) 읽기·쓰기."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_CORPUS = Path("data/rag_lab/papers.jsonl")


@dataclass
class Paper:
    paper_id: str
    title: str
    abstract: str
    found_by: list[str] = field(default_factory=list)  # 이 논문을 찾아 준 검색어들
    # 아래는 OpenAlex 수집 시 채우는 메타데이터 (KCI 스냅숏에는 없을 수 있음)
    source: str = "kci"
    year: int | None = None
    venue: str = ""
    doi: str = ""
    language: str = ""
    authors: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    cited_by: int | None = None
    oa_pdf_url: str = ""
    oa_landing_url: str = ""
    oa_license: str = ""

    @property
    def text(self) -> str:
        """검색 대상 텍스트: 제목 + 초록."""
        return f"{self.title}\n{self.abstract}"


def load_corpus(path: Path = DEFAULT_CORPUS) -> list[Paper]:
    papers = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                papers.append(Paper(**json.loads(line)))
    return papers


def save_corpus(papers: list[Paper], path: Path = DEFAULT_CORPUS) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for p in papers:
            f.write(json.dumps(p.__dict__, ensure_ascii=False) + "\n")


def corpus_fingerprint(papers: list[Paper]) -> str:
    """임베딩 캐시 키. 코퍼스 내용이 바뀌면 값이 바뀐다."""
    h = hashlib.sha1()
    for p in papers:
        h.update(p.paper_id.encode())
        h.update(p.text.encode("utf-8"))
    return h.hexdigest()[:12]
