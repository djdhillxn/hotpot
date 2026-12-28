import bz2
import io
import json
import tarfile
from concurrent.futures import ThreadPoolExecutor

import pytest

from retrieval import corpus
from retrieval.corpus import iter_hotpot_intro_records, normalize_intro_record
from retrieval.fullwiki_retriever import (
    FullWikiSearchBackend,
    FullWikiSession,
    reciprocal_rank_fusion,
)


def _hit(doc_id, title, sentences, rank=1):
    return {
        "doc_id": str(doc_id),
        "title": title,
        "rank": int(rank),
        "bm25_rank": int(rank),
        "bm25_score": float(20 - rank),
        "dense_rank": int(rank),
        "dense_score": 1.0 / rank,
        "fused_score": 1.0 / (60 + rank),
        "sentences": list(sentences),
    }


def test_normalize_intro_record_preserves_sentence_ids_and_title():
    record = {
        "id": 12,
        "title": "Anarchism",
        "url": "https://en.wikipedia.org/wiki?curid=12",
        "text": [
            "Anarchism is a political philosophy.",
            " It advocates self-governed societies.",
        ],
    }
    normalized = normalize_intro_record(record)
    assert normalized["id"] == "12"
    assert normalized["title"] == "Anarchism"
    assert normalized["sentences"][1] == " It advocates self-governed societies."
    assert normalized["contents"].startswith("Anarchism\n")

    with_blank = normalize_intro_record({
        "id": 13,
        "title": "Sentence IDs",
        "text": ["Sentence zero.", "", "Sentence two."],
    })
    assert with_blank["sentences"] == ["Sentence zero.", "", "Sentence two."]


def test_archive_reader_handles_bzip2_shards_inside_tar_bz2(tmp_path):
    source_rows = [
        {"id": 1, "title": "A", "text": ["A sentence."]},
        {"id": 2, "title": "B", "text": ["B sentence."]},
    ]
    payload = "".join(json.dumps(row) + "\n" for row in source_rows).encode("utf-8")
    compressed_payload = bz2.compress(payload)
    archive_path = tmp_path / "wiki.tar.bz2"

    with tarfile.open(archive_path, "w:bz2") as tar:
        info = tarfile.TarInfo("AA/wiki_00.bz2")
        info.size = len(compressed_payload)
        tar.addfile(info, io.BytesIO(compressed_payload))

    rows = list(iter_hotpot_intro_records(archive_path))
    assert [row["title"] for row in rows] == ["A", "B"]


def test_reciprocal_rank_fusion_combines_sparse_and_dense_rankings():
    sparse = [
        {"doc_id": "1", "score": 10.0},
        {"doc_id": "2", "score": 9.0},
    ]
    dense = [
        {"doc_id": "2", "score": 0.9},
        {"doc_id": "3", "score": 0.8},
    ]
    fused = reciprocal_rank_fusion(sparse, dense, rrf_k=60)
    assert fused[0]["doc_id"] == "2"
    assert fused[0]["bm25_rank"] == 2
    assert fused[0]["dense_rank"] == 1
    assert fused[1]["doc_id"] == "1"


class RecordingReranker:
    def __init__(self):
        self.max_length = 512
        self.calls = []

    def score_pairs(self, pairs):
        pairs = list(pairs)
        self.calls.append(pairs)
        return [float(index + 1) for index in range(len(pairs))], 0.001

    def describe(self):
        return {"model": "recording-reranker", "device": "cpu"}


def test_backend_scores_each_page_once_on_its_full_intro():
    backend = FullWikiSearchBackend.__new__(FullWikiSearchBackend)
    backend.local_reranker = RecordingReranker()

    documents = [
        _hit("1", "First", ["Opening.", "", "Middle.", "Final evidence."], rank=1),
        _hit("2", "Second", ["Only sentence."], rank=2),
    ]
    page_scores, _, _ = backend.score_page_documents("Question context", documents)

    assert len(page_scores) == 2
    page_pairs = backend.local_reranker.calls[0]
    assert len(page_pairs) == 2
    assert "Opening. Middle. Final evidence." in page_pairs[0][1]
    assert page_pairs[0][1].startswith("First\n")


def test_shared_backend_hybrid_search_hydrates_only_requested_top_k():
    backend = FullWikiSearchBackend.__new__(FullWikiSearchBackend)
    backend.mode = "hybrid"
    backend.candidate_k = 3
    backend.rrf_k = 60
    backend._hybrid_executor = ThreadPoolExecutor(max_workers=1)
    backend._bm25_search = lambda query, k: (
        [{"doc_id": "1", "score": 10.0}, {"doc_id": "2", "score": 9.0}],
        0.001,
    )
    backend._dense_search = lambda query, k: (
        [{"doc_id": "2", "score": 0.9}, {"doc_id": "3", "score": 0.8}],
        0.002,
    )
    docs = {
        "1": {"id": "1", "title": "A", "sentences": ["a"]},
        "2": {"id": "2", "title": "B", "sentences": ["b"]},
        "3": {"id": "3", "title": "C", "sentences": ["c"]},
    }
    backend._parse_lucene_doc = lambda doc_id: dict(docs[doc_id])

    try:
        result = backend.search("query", top_k=2)
    finally:
        backend._hybrid_executor.shutdown(wait=True)

    assert [hit["doc_id"] for hit in result["hits"]] == ["2", "1"]
    assert result["hits"][0]["bm25_rank"] == 2
    assert result["hits"][0]["dense_rank"] == 1
    assert result["candidate_k"] == 3
    assert result["top_k"] == 2


class PageBackend:
    """First-stage results, reranker scores, titles and links from small tables."""

    def __init__(self, searches, page_scores, exact_docs=None, links=None):
        self.searches = searches
        self.page_scores = page_scores  # {(what the reranker was asked, doc_id): score}
        self.exact_docs = {str(title).lower(): dict(doc) for title, doc in (exact_docs or {}).items()}
        self.links = links or {}
        self.calls = []
        self.page_stage_calls = []
        self.local_reranker = RecordingReranker()

    def search(self, query, top_k=1):
        self.calls.append(query)
        return {
            "query": query,
            "mode": "hybrid",
            "candidate_k": 50,
            "top_k": top_k,
            "hits": [dict(hit) for hit in self.searches[query]][:top_k],
            "latency_ms": {"bm25": 1.0, "dense": 2.0, "fusion": 0.1, "total": 2.1},
        }

    def get_doc_by_title(self, title):
        doc = self.exact_docs.get(str(title).strip().lower())
        return dict(doc) if doc else None

    def get_outgoing_edges(self, title):
        return [
            {"source_title": title, "source_sent_id": 0, "anchor_text": target, "target_title": target}
            for target in self.links.get(title, [])
        ]

    def get_target_outdegree(self, title):
        return 1

    def score_page_documents(self, query_context, documents):
        documents = list(documents)
        self.page_stage_calls.append((query_context, [doc["doc_id"] for doc in documents]))
        return [float(self.page_scores[(query_context, doc["doc_id"])]) for doc in documents], 0.001, 0


def _context(question, search):
    return f"Question: {question}\nCurrent search: {search}"


def _numbered_pages(count):
    return [_hit(i, f"Doc {i}", [f"Doc {i} opening.", "", f"Doc {i} ending."], i) for i in range(1, count + 1)]


def test_the_questions_own_search_gives_both_systems_the_same_whole_pages():
    question = "Which pages answer the question?"
    backend = PageBackend(
        {question: _numbered_pages(20)}, {(question, str(i)): float(i) for i in range(1, 21)}
    )
    baseline = FullWikiSession(backend, question, rerank_top_k=15, question_top_k=7, pages_per_search=0)
    agent = FullWikiSession(backend, question, rerank_top_k=15, question_top_k=7, pages_per_search=3)
    baseline_text, agent_text = baseline.search(question), agent.search(question)

    # 15 candidates scored once each against the question alone; the best 7 shown whole.
    expected_call = (question, [str(i) for i in range(1, 16)])
    assert backend.page_stage_calls == [expected_call, expected_call]
    best = [f"Doc {i}" for i in range(15, 8, -1)]
    assert baseline.visited_pages == agent.visited_pages == best
    assert baseline.last_result["hits"] == agent.last_result["hits"]
    assert baseline.last_result["local_page_pair_count"] == 15
    assert [page["title"] for page in baseline.last_result["local_reranked_hits"]][:2] == ["Doc 15", "Doc 14"]

    # Same page text under different headers. A blank sentence is skipped but keeps its ID.
    header, _, pages = baseline_text.partition("\n")
    assert header == "Observation: Single-pass FullWiki context with 7 page-reranked documents."
    assert agent_text == f"Observation: The best pages for the question itself:\n{pages}"
    assert pages.startswith(
        "Retrieved document 1: Doc 15\n[Doc 15 | sent 0] Doc 15 opening.\n[Doc 15 | sent 2] Doc 15 ending."
        "\n\nRetrieved document 2: Doc 14\n"
    )
    assert "Doc 8" not in pages


def test_later_searches_show_only_their_best_new_pages():
    question = "Who connects the two facts?"
    context = _context(question, "second bridge")
    backend = PageBackend(
        {
            question: [_hit(1, "Old Winner", ["Old."], 1), _hit(2, "Other", ["Other."], 2)],
            "second bridge": [
                _hit(1, "Old Winner", ["Old."], 1), _hit(3, "Third", ["Third."], 2),
                _hit(4, "New Winner", ["New."], 3), _hit(5, "Fifth", ["Fifth."], 4),
            ],
        },
        {
            (question, "1"): 100.0, (question, "2"): 1.0,
            (context, "1"): 7.0, (context, "3"): 6.0, (context, "4"): 9.0, (context, "5"): 5.0,
        },
    )
    session = FullWikiSession(backend, question, question_top_k=2, pages_per_search=2)
    session.search(question)
    text = session.search("second bridge")

    # A later search is scored against the question and the search together, and scores from
    # an earlier search (Old Winner's 100) never carry over.
    assert backend.page_stage_calls[1] == (context, ["1", "3", "4", "5"])
    assert session.current_page_title == "New Winner"
    assert session.visited_pages == ["Old Winner", "Other", "New Winner", "Third"]
    assert text == (
        "Observation: New pages for 'second bridge' (already shown above: Old Winner):\n"
        "Retrieved document 3: New Winner\n[New Winner | sent 0] New.\n\n"
        "Retrieved document 4: Third\n[Third | sent 0] Third."
    )
    result = session.last_result
    assert [hit["title"] for hit in result["hits"]] == ["New Winner", "Third"]
    assert result["shown_before"] == ["Old Winner"]
    assert result["current_page_is_exact_title"] is False

    # Asked again, the same search would go on to its next page, then have nothing new.
    assert session.search("second bridge").startswith("Observation: New pages for 'second bridge'")
    assert session.visited_pages[-1] == "Fifth"
    assert session.search("second bridge") == (
        "Observation: No new pages for 'second bridge'; already shown above: New Winner; Old Winner."
    )
    assert session.last_result["hits"] == [] and session.last_result["status"] == "loaded"


def test_the_page_with_the_searched_title_comes_first_within_the_pair_budget():
    question = "Question"
    context = _context(question, '"Exact" Page')
    exact = {"doc_id": "99", "title": '"Exact" Page', "sentences": ["Exact sentence."]}
    scores = {(context, str(i)): float(20 - i) for i in range(1, 16)}
    scores[(context, "99")] = -100.0

    # Not among the candidates: it takes the last one's place, so 15 pairs stay 15.
    backend = PageBackend({'Exact" Page': _numbered_pages(15)}, {}, exact_docs={'Exact" Page': exact})
    backend.page_scores = {(_context(question, 'Exact" Page'), doc): s for (_, doc), s in scores.items()}
    session = FullWikiSession(backend, question, rerank_top_k=15, pages_per_search=2)
    session.search('"Exact" Page')
    assert backend.page_stage_calls[0][1] == [str(i) for i in range(1, 15)] + ["99"]
    assert session.last_result["exact_title_injected"] is True
    assert session.last_result["local_page_pair_count"] == 15
    assert session.last_result["current_page_is_exact_title"] is True
    assert session.visited_pages == ['"Exact" Page', "Doc 1"]
    assert session.last_result["local_reranked_hits"][-1]["title"] == '"Exact" Page'  # its rank is unchanged

    # Already among the candidates: nothing is injected.
    backend.searches['Exact" Page'] = [_hit(1, "Doc 1", ["One."], 1), _hit(99, '"Exact" Page', ["Exact."], 2)]
    session.reset()
    session.search('"Exact" Page')
    assert session.last_result["exact_title_injected"] is False
    assert session.visited_pages == ['"Exact" Page', "Doc 1"]


def test_empty_and_fruitless_searches():
    backend = PageBackend({"nothing": []}, {})
    session = FullWikiSession(backend, "Question")
    assert session.search("nothing") == "Observation: FullWiki retrieval found no document for 'nothing'."
    assert session.last_result["status"] == "not_found" and session.last_result["hits"] == []
    assert session.search(" '' ") == "Observation: Search query cannot be empty."
    assert session.last_result is None and backend.calls == ["nothing"]


def test_sessions_return_full_intros_of_pages_for_the_citation_step():
    question = 'Who did "Weird Al" Yankovic parody?'
    backend = PageBackend(
        {question: [_hit(1, '"Weird Al" Yankovic', ["Alfred Yankovic is a musician.", "", "He parodies songs."])]},
        {(question, "1"): 2.0},
        exact_docs={"Michael Jackson": {"doc_id": "7", "title": "Michael Jackson", "sentences": ["He sang."]}},
    )
    session = FullWikiSession(backend, question)
    session.search(question)
    # A blank sentence keeps its slot, so list positions stay HotpotQA sent_ids.
    assert session.page_sentences('"Weird Al" Yankovic') == ["Alfred Yankovic is a musician.", "", "He parodies songs."]
    assert session.page_sentences("Michael Jackson") == ["He sang."]  # not shown: title lookup
    assert session.page_sentences("No such page") is None
    assert session.find_page("michael jackson") == {"title": "Michael Jackson", "sentences": ["He sang."]}
    assert session.find_page("No such page") is None
    session.reset()
    assert session.page_sentences('"Weird Al" Yankovic') is None and session.visited_pages == []


def test_graph_expansion_offers_pages_linked_from_the_pages_in_focus():
    question = "Where was the director of Sinister born?"
    search = "director of Sinister"
    derrickson = {"doc_id": "50", "title": "Scott Derrickson", "sentences": ["He was born in Denver."]}
    backend = PageBackend(
        {question: [_hit(1, "Sinister (film)", ["Scott Derrickson directed it."])], search: _numbered_pages(4)[1:]},
        {
            (question, "1"): 1.0, (_context(question, search), "50"): 9.0,
            **{(_context(question, search), str(i)): 1.0 for i in range(2, 5)},
        },
        exact_docs={"Scott Derrickson": derrickson},
        links={"Sinister (film)": ["Scott Derrickson", "Sinister (film)", "No such page"]},
    )
    session = FullWikiSession(
        backend, question, rerank_top_k=3, question_top_k=1, pages_per_search=1, use_graph_expansion=True
    )
    session.search(question)
    assert session.last_result["graph_expansion_info"] == []  # the question's own search stays the same
    session.search(search)
    assert backend.page_stage_calls[1][1] == ["2", "3", "50"]  # in place of the last candidate
    assert session.visited_pages == ["Sinister (film)", "Scott Derrickson"]
    assert [link["target_title"] for link in session.last_result["graph_expansion_info"]] == ["Scott Derrickson"]


def test_session_settings_are_checked():
    backend = PageBackend({}, {})
    with pytest.raises(ValueError, match="question_top_k"):
        FullWikiSession(backend, "Question", rerank_top_k=5, question_top_k=7)
    with pytest.raises(ValueError, match="pages_per_search"):
        FullWikiSession(backend, "Question", pages_per_search=-1)
    backend.local_reranker = None
    with pytest.raises(RuntimeError, match="page reranker"):
        FullWikiSession(backend, "Question")


def _unreachable(*args, **kwargs):
    import requests

    raise requests.ConnectionError("No route to host")


def test_a_failed_download_says_where_to_put_a_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(corpus.requests, "get", _unreachable)
    target = tmp_path / "archive.tar.bz2"
    with pytest.raises(RuntimeError) as failure:
        corpus.download_file("https://example.invalid/archive.tar.bz2", target, expected_md5="0123abcd")
    message = str(failure.value)
    assert "No route to host" in message and str(target) in message and "0123abcd" in message
    assert not target.exists() and not (tmp_path / "archive.tar.bz2.part").exists()


def test_a_copy_already_in_place_is_used_without_the_server(tmp_path, monkeypatch):
    monkeypatch.setattr(corpus.requests, "get", _unreachable)
    target = tmp_path / "archive.tar.bz2"
    target.write_bytes(b"the official archive")
    md5 = corpus.file_md5(target)
    assert corpus.download_file("https://example.invalid/archive.tar.bz2", target, expected_md5=md5) == str(target)
    with pytest.raises(RuntimeError, match="checksum mismatch"):  # a wrong copy is refused
        corpus.download_file("https://example.invalid/archive.tar.bz2", target, expected_md5="0" * 32)


def _official_record(page_id, title, sentences):
    """A record as the official archive stores it (and the Hugging Face copy repacks it)."""
    return {
        "id": page_id, "url": f"https://en.wikipedia.org/wiki?curid={page_id}", "title": title,
        "text": sentences, "charoffset": [], "text_with_links": sentences, "charoffset_with_links": [],
    }


_RECORDS = [
    _official_record(12, "Anarchism", ["Anarchism is a political philosophy.", " It rejects the state."]),
    _official_record(25, "Autism", ["Autism is a neurodevelopmental disorder."]),
    _official_record(39, "Albedo", ["Albedo is a measure for reflectance.", " It is dimensionless."]),
]


def _json_lines_copy(path, records=_RECORDS, compress=False):
    data = "".join(json.dumps(r) + "\n" for r in records).encode("utf-8")
    path.write_bytes(bz2.compress(data) if compress else data)
    return path


def test_the_reader_takes_a_json_lines_copy_of_the_archive(tmp_path):
    for compress in (False, True):
        path = _json_lines_copy(tmp_path / f"copy-{compress}.jsonl", compress=compress)
        records = list(iter_hotpot_intro_records(path))
        assert [r["title"] for r in records] == ["Anarchism", "Autism", "Albedo"]
        assert normalize_intro_record(records[0])["sentences"] == _RECORDS[0]["text"]


def _prepared_copy(tmp_path, records=_RECORDS):
    corpus_dir = tmp_path / "corpus"
    manifest = corpus.prepare_jsonl_corpus(_json_lines_copy(tmp_path / "copy.jsonl", records), corpus_dir)
    return manifest, corpus_dir


def test_a_copy_is_kept_only_if_it_gives_the_official_corpus(tmp_path, monkeypatch):
    manifest, corpus_dir = _prepared_copy(tmp_path)
    monkeypatch.setattr(corpus, "FULLWIKI_CORPUS_DOCUMENTS", 3)
    monkeypatch.setattr(corpus, "FULLWIKI_CORPUS_SHA256", manifest["corpus_sha256"])
    dev = {"Anarchism": list(_RECORDS[0]["text"]), "Albedo": list(_RECORDS[2]["text"])}

    checked = corpus.verify_copy(dict(manifest), corpus_dir, pages=dev)
    assert checked["verified_against_official"] == {
        "document_count": 3, "hotpotqa_dev_paragraphs_identical": 2, "corpus_sha256_matches_v1": True,
    }
    saved = json.loads((corpus_dir / "corpus_manifest.json").read_text())
    assert saved["verified_against_official"]["corpus_sha256_matches_v1"] is True

    # The same documents in another order: kept, and the fingerprint is reported as different
    monkeypatch.setattr(corpus, "FULLWIKI_CORPUS_SHA256", "0" * 64)
    assert corpus.verify_copy(dict(manifest), corpus_dir, pages=dev)["verified_against_official"][
        "corpus_sha256_matches_v1"] is False

    refusals = [
        ({**dev, "Albedo": ["Albedo is a measure for reflectance.", "It is dimensionless."]}, "1 differ"),
        ({**dev, "Ed Wood": ["Ed Wood was a filmmaker."]}, "1 are missing"),
    ]
    for pages, reason in refusals:
        with pytest.raises(RuntimeError, match=reason):
            corpus.verify_copy(dict(manifest), corpus_dir, pages=pages)
        assert not (corpus_dir / "corpus_manifest.json").exists()  # a later build cannot reuse it
        manifest, corpus_dir = _prepared_copy(tmp_path)

    monkeypatch.setattr(corpus, "FULLWIKI_CORPUS_DOCUMENTS", 4)
    with pytest.raises(RuntimeError, match="3 documents instead of 4"):
        corpus.verify_copy(dict(manifest), corpus_dir, pages=dev)


def test_the_mirror_build_checks_what_it_downloaded(tmp_path, monkeypatch):
    copy = _json_lines_copy(tmp_path / "copy.jsonl")
    monkeypatch.setattr(corpus, "download_mirror", lambda data_dir: str(copy))
    monkeypatch.setattr(corpus, "dev_paragraphs", lambda: {"Autism": list(_RECORDS[1]["text"])})
    monkeypatch.setattr(corpus, "FULLWIKI_CORPUS_DOCUMENTS", 3)
    manifest = corpus.ensure_mirror_corpus(tmp_path / "corpus", tmp_path)
    assert manifest["source"].startswith("huggingface.co/datasets/LovinYou/")
    assert manifest["verified_against_official"]["hotpotqa_dev_paragraphs_identical"] == 1
    assert manifest["document_count"] == 3
