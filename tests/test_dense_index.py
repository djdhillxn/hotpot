"""Exact dense search, the stored embeddings it reads, and the title map."""

import json
import sys
import threading
import types
from pathlib import Path

import numpy as np
import pytest

from retrieval.build_fullwiki_index import build_dense_index, build_title_map
from retrieval.fullwiki_retriever import ExactDenseIndex, FullWikiSearchBackend

DIMENSION = 8


class OneHotModel:
    """Stands in for SentenceTransformer: a text ending in digit n becomes unit vector n."""

    def __init__(self, name, device=None):
        pass

    def half(self):
        return self

    def get_sentence_embedding_dimension(self):
        return DIMENSION

    def encode(self, texts, **kwargs):
        vectors = np.zeros((len(texts), DIMENSION), dtype=np.float32)
        for row, text in enumerate(texts):
            vectors[row, int(text.split()[-1]) % DIMENSION] = 1.0
        return vectors


class CountingIndex:
    is_trained = False
    ntotal = 0
    nprobe = 1

    def train(self, vectors):
        self.is_trained = True

    def add_with_ids(self, vectors, ids):
        self.ntotal += len(ids)


def _store(tmp_path, matrix, ids):
    np.save(tmp_path / "dense_embeddings.npy", np.asarray(matrix, dtype=np.float16))
    np.save(tmp_path / "dense_ids.npy", np.asarray(ids, dtype=np.int64))
    return tmp_path / "dense_embeddings.npy", tmp_path / "dense_ids.npy"


def test_exact_search_on_cpu_returns_the_top_k_rows_in_score_order(tmp_path):
    matrix = [[1, 0, 0], [0.6, 0.8, 0], [0, 1, 0], [0, 0, 1]]
    index = ExactDenseIndex(*_store(tmp_path, matrix, [7, 8, 9, 10]))
    scores, ids = index.search(np.array([[0.8, 0.6, 0]]), 3)
    assert ids.tolist() == [[8, 7, 9]]
    np.testing.assert_allclose(scores, [[0.96, 0.8, 0.6]], atol=1e-3)
    assert index.search(np.array([[0, 0, 1]]), 10)[1].shape == (1, 4)  # k is capped at the corpus size


def test_exact_search_on_gpu_matches_cpu(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    rng = np.random.default_rng(0)
    matrix = rng.normal(size=(1000, 16))
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    paths = _store(tmp_path, matrix, np.arange(1000) + 100)
    queries = matrix[:4] + 0.01
    cpu = ExactDenseIndex(*paths).search(queries, 5)
    gpu = ExactDenseIndex(*paths, device="cuda", chunk_rows=300).search(queries, 5)
    assert gpu[1][:, 0].tolist() == cpu[1][:, 0].tolist() == [100, 101, 102, 103]
    np.testing.assert_allclose(gpu[0], cpu[0], atol=2e-3)


def test_title_map_lowercases_titles_and_the_later_page_wins(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    rows = [{"id": "1", "title": "Ed Wood"}, {"id": "2", "title": "ed wood"}, {"id": "3", "title": ""},
            {"id": "4", "title": "Kiss and Tell (1945 film)"}]
    (corpus / "part-00000.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n")

    path = tmp_path / "title_to_doc_id.json"
    assert build_title_map(corpus, path) == {"file": "title_to_doc_id.json", "title_count": 2}
    assert json.loads(path.read_text()) == {"ed wood": "2", "kiss and tell (1945 film)": "4"}
    assert build_title_map(corpus, path)["title_count"] == 2  # an existing map is kept


def test_dense_build_stores_every_vector_for_exact_search_in_the_backend(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    rows = [{"id": str(10 + n), "title": f"Page {n}", "contents": f"Page {n}\nParagraph {n}"} for n in range(5)]
    (corpus / "part-00000.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    fake_faiss = types.SimpleNamespace(
        METRIC_INNER_PRODUCT=0,
        index_factory=lambda dimension, factory, metric: CountingIndex(),
        write_index=lambda index, path: Path(path).write_bytes(b"ivfpq"),
    )
    monkeypatch.setitem(sys.modules, "faiss", fake_faiss)
    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=OneHotModel))

    index_dir = tmp_path / "index"
    metadata = build_dense_index(corpus, index_dir / "dense.faiss", model_name="one-hot", train_size=3,
                                 device="cpu", encode_chunk_size=2)
    assert (metadata["document_count"], metadata["nprobe"]) == (5, 64)
    stored = np.load(index_dir / "dense_embeddings.npy")
    assert stored.dtype == np.float16 and stored.shape == (5, DIMENSION)
    assert np.load(index_dir / "dense_ids.npy").tolist() == [10, 11, 12, 13, 14]
    assert stored[3].tolist() == [0, 0, 0, 1, 0, 0, 0, 0]

    backend = FullWikiSearchBackend.__new__(FullWikiSearchBackend)
    backend.__dict__.update(
        mode="dense", candidate_k=5, rrf_k=60, bm25_index_dir=str(tmp_path), local_reranker=None,
        dense_search="exact", dense_index_path=str(index_dir / "dense.faiss"), dense_query_device="cpu",
        dense_nprobe=None, manifest={"dense": metadata},
        _dense_lock=threading.Lock(), _embed_cache_lock=threading.Lock(), _query_embed_cache={},
    )
    backend._load_dense_backend()
    hits, _ = backend._dense_search("which page is paragraph 3", 2)
    assert hits[0] == {"doc_id": "13", "score": 1.0}
    assert (backend.describe()["dense_search"], backend.describe()["dense_nprobe"]) == ("exact", None)
