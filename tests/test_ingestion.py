import pytest
from src.ingestion import chunk_text, process_document

def test_short_text_single_chunk():
    text = "Short sentence example."
    chunks = chunk_text(text, chunk_size=10, overlap=2)
    assert len(chunks) == 1
    assert chunks[0]["chunk_index"] == 0
    assert chunks[0]["content"] == text

def test_sliding_window_overlap():
    text = "one two three four five six seven eight nine ten"
    chunks = chunk_text(text, chunk_size=5, overlap=2)
    # Chunk 0: one two three four five
    # Chunk 1: four five six seven eight
    # Chunk 2: seven eight nine ten
    assert len(chunks) == 3
    assert "four five" in chunks[0]["content"]
    assert "four five" in chunks[1]["content"]

def test_invalid_parameters():
    with pytest.raises(ValueError, match="chunk_size must be a positive integer"):
        chunk_text("Sample text", chunk_size=0, overlap=0)

    with pytest.raises(ValueError, match="overlap must be >= 0 and less than chunk_size"):
        chunk_text("Sample text", chunk_size=5, overlap=5)