"""Unit tests for QA generation prompt construction and citation extraction."""

from generation.qa_chain import build_prompt, extract_citations


def test_build_prompt():
    chunks = [
        {
            "title": "Machine Learning Notes",
            "source_type": "pdf",
            "location_identifier": "Page 3",
            "text": "Gradient descent minimizes the cost function."
        }
    ]
    prompt = build_prompt("What does gradient descent do?", chunks)
    assert "Machine Learning Notes" in prompt
    assert "Gradient descent minimizes the cost function" in prompt
    assert "[1]" in prompt


def test_extract_citations():
    chunks = [
        {"title": "Doc A", "location_identifier": "Page 1", "text": "Content A"},
        {"title": "Doc B", "location_identifier": "Page 2", "text": "Content B"},
    ]
    llm_answer = "According to [1], Content A is primary. However, [2] adds details."
    cited = extract_citations(llm_answer, chunks)
    assert len(cited) == 2
    assert cited[0]["title"] == "Doc A"
    assert cited[1]["title"] == "Doc B"
