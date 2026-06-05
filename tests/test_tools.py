from research.tools import CorpusSearch


def test_corpus_loads_passages():
    search = CorpusSearch("corpus")
    assert len(search) > 0


def test_search_ranks_relevant_passages_first():
    search = CorpusSearch("corpus")
    results = search.search("how does a vector database rank nearest neighbours", k=3)
    assert results
    assert results[0].score >= results[-1].score
    assert any("vector" in r.source for r in results)


def test_search_with_no_matches_returns_empty():
    search = CorpusSearch("corpus")
    assert search.search("zzzqqq nonexistenttoken", k=3) == []


def test_missing_corpus_dir_is_empty_not_error():
    search = CorpusSearch("/tmp/does-not-exist-xyz")
    assert len(search) == 0
    assert search.search("anything", k=3) == []
