import sys
from pathlib import Path

import pytest

from chunking_study.corpus import load_eval_corpus, load_eval_queries
from chunking_study.errors import ConfigError
from chunking_study.evidence import build_index, main

ROOT = Path(__file__).resolve().parents[1] / "data" / "eval" / "v1"


@pytest.mark.parametrize("strategy", ["fixed", "sentence"])
def test_index_reconstructs_every_document_with_exact_offsets(strategy: str) -> None:
    rows = build_index(ROOT, strategy=strategy)
    assert rows == build_index(ROOT, strategy=strategy)
    assert len({r["id"] for r in rows}) == len(rows)
    docs = load_eval_corpus(ROOT)
    assert list(dict.fromkeys(r["doc_id"] for r in rows)) == [doc.doc_id for doc in docs]
    for doc in docs:
        cursor = 0
        for row in (r for r in rows if r["doc_id"] == doc.doc_id):
            assert set(row) == {"id", "doc_id", "start", "end", "text"}
            assert row["start"] == cursor
            assert 0 < row["end"] - cursor <= 320
            assert row["text"] == doc.text[cursor : row["end"]]
            cursor = row["end"]
        assert cursor == len(doc.text)


def test_loan_term_is_split_by_fixed_window_only() -> None:
    queries = load_eval_queries(ROOT / "queries.jsonl", load_eval_corpus(ROOT))
    term, fine = next(q for q in queries if q.query_id == "v1-q01").gold_spans
    fixed = build_index(ROOT, strategy="fixed")
    sentence = build_index(ROOT, strategy="sentence")
    assert term.start < fixed[0]["end"] == fixed[1]["start"] < term.end
    assert fixed[1]["start"] <= fine.start < fine.end <= fixed[1]["end"]
    assert sentence[1]["id"] == "acervo-02"
    assert sentence[1]["start"] <= term.start < fine.end <= sentence[1]["end"]


def test_custom_size_without_questions_or_external_providers(tmp_path: Path) -> None:
    (tmp_path / "livro.txt").write_bytes("Ação.\r\nFim.".encode())
    (tmp_path / "README.md").write_text("Observações", encoding="utf-8")
    fixed = build_index(tmp_path, strategy="fixed", size=7)
    sentence = build_index(tmp_path, strategy="sentence", size=7)
    assert [row["text"] for row in fixed] == ["Ação.\nF", "im."]
    assert [row["text"] for row in sentence] == ["Ação.\n", "Fim."]
    assert sentence[1]["start"] == 6


def test_invalid_configuration_fails_before_reading_documents(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="fixed"):
        build_index(tmp_path, strategy="semantic")
    with pytest.raises(ConfigError, match="CHUNK_SIZE"):
        build_index(tmp_path, strategy="fixed", size=0)


def test_cli_distinguishes_one_chunk_from_two(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(ROOT.parents[2])
    monkeypatch.setattr(sys, "argv", ["evidence", "--query", "v1-q01"])
    main()
    output = capsys.readouterr().out
    assert "[264, 332) · dividida em acervo-01, acervo-02" in output
    assert "[264, 332) · inteira em acervo-02" in output
