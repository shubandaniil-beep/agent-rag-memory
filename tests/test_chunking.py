import pytest

from agentmem import chunk_text


def test_short_text_single_chunk():
    assert chunk_text("  hello world  ") == ["hello world"]


def test_empty():
    assert chunk_text("   ") == []


def test_chunks_respect_max_and_cover_text():
    paras = [f"Paragraph {i}. " + "word " * 40 for i in range(20)]
    text = "\n\n".join(paras)
    chunks = chunk_text(text, max_chars=300, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 300 for c in chunks)
    for i in range(20):
        assert any(f"Paragraph {i}." in c for c in chunks)


def test_overlap_carries_context():
    sents = " ".join(f"Sentence number {i} is here." for i in range(50))
    chunks = chunk_text(sents, max_chars=200, overlap=60)
    for a, b in zip(chunks, chunks[1:]):
        tail_words = a.split()[-3:]
        assert " ".join(tail_words) in b


def test_hard_split_of_giant_token():
    chunks = chunk_text("x" * 2500, max_chars=1000, overlap=0)
    assert [len(c) for c in chunks] == [1000, 1000, 500]


def test_bad_args():
    with pytest.raises(ValueError):
        chunk_text("abc", max_chars=10, overlap=10)
