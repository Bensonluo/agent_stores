"""The post-deploy knowledge-base smoke check names the failing leg."""

from scripts.kb_smoke import verdict


def test_all_legs_passing_has_no_failure():
    rows = [
        {"leg": "vector", "hits": 3, "ok": True},
        {"leg": "keyword", "indexed_chunks": 40, "hits": 3, "ok": True},
        {"leg": "published", "hits": 3, "ok": True},
    ]
    assert verdict(rows) is None


def test_empty_vector_leg_is_reported():
    rows = [
        {"leg": "vector", "hits": 0, "ok": False, "error": "404"},
        {"leg": "keyword", "hits": 0, "ok": False},
        {"leg": "published", "hits": 0, "ok": False},
    ]
    text = verdict(rows)
    assert text is not None
    assert text.startswith("vector leg failed (0 hits): vector store unreachable")
    assert "404" in text
    assert "re-seed the knowledge base" in text
    assert "publication guard" in text


def test_published_leg_alone_names_the_documents_table():
    rows = [
        {"leg": "vector", "hits": 3, "ok": True},
        {"leg": "keyword", "indexed_chunks": 40, "hits": 3, "ok": True},
        {"leg": "published", "hits": 0, "ok": False},
    ]
    text = verdict(rows)
    assert text is not None
    assert (
        text
        == "published leg failed (0 hits): evidence is dropped by the publication guard: documents table mismatch"
    )


def test_keyword_leg_requires_published_chunks():
    rows = [
        {"leg": "vector", "hits": 3, "ok": True},
        {"leg": "keyword", "indexed_chunks": 0, "hits": 0, "ok": False},
        {"leg": "published", "hits": 0, "ok": False},
    ]
    text = verdict(rows)
    assert text is not None
    assert text.count("leg failed") == 2
