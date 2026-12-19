"""Cortes rastreáveis para a demonstração Busca com evidências."""

import argparse
from pathlib import Path
from typing import TypedDict

from chunking_study.chunkers import build_chunker
from chunking_study.corpus import load_eval_corpus, load_eval_queries
from chunking_study.errors import ConfigError

STRATEGIES = {"fixed": "fixed", "sentence": "sentence_paragraph"}


class Passage(TypedDict):
    id: str
    doc_id: str
    start: int
    end: int
    text: str


def build_index(root: Path, *, strategy: str, size: int = 320) -> list[Passage]:
    """Devolve os trechos em ordem de documento e posição, sem ler o gabarito.

    O identificador numera os trechos de cada documento dentro de uma configuração.
    Para comparar cortes diferentes, use doc_id e o intervalo [start, end).
    """
    if strategy not in STRATEGIES:
        raise ConfigError("Use 'fixed' ou 'sentence' como estratégia.")
    chunker = build_chunker(STRATEGIES[strategy], size=size, overlap=0, unit="chars")
    return [
        {
            "id": f"{chunk.doc_id}-{chunk.index + 1:02d}",
            "doc_id": chunk.doc_id,
            "start": chunk.start,
            "end": chunk.end,
            "text": chunk.text,
        }
        for doc in load_eval_corpus(root)
        if Path(doc.source).suffix.lower() == ".txt"
        for chunk in chunker.chunk(doc)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare as passagens antes da busca.")
    parser.add_argument("--query", default="v1-q01", help="ID da pergunta no gabarito v1")
    parser.add_argument("--size", type=int, default=320, help="limite em caracteres")
    args = parser.parse_args()
    root = Path("data/eval/v1")
    try:
        docs = load_eval_corpus(root)
        queries = load_eval_queries(root / "queries.jsonl", docs)
        query = next((q for q in queries if q.query_id == args.query), None)
        if query is None:
            parser.error(f"Pergunta desconhecida: {args.query}")
        print(query.question)
        for strategy in STRATEGIES:
            index = build_index(root, strategy=strategy, size=args.size)
            print(f"\n{strategy} · {len(index)} trechos no índice")
            for span in query.gold_spans:
                hits = [
                    row["id"]
                    for row in index
                    if row["doc_id"] == span.doc_id
                    and row["start"] < span.end
                    and row["end"] > span.start
                ]
                status = "inteira" if len(hits) == 1 else "dividida"
                print(f"  {span.doc_id} [{span.start}, {span.end}) · {status} em {', '.join(hits)}")
    except ConfigError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
