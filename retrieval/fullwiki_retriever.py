import json
import math
import os
import queue
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from config import (
    DENSE_QUERY_DEVICE,
    FULLWIKI_BM25_INDEX_DIR,
    FULLWIKI_DENSE_INDEX_PATH,
    FULLWIKI_INDEX_MANIFEST,
    FULLWIKI_RRF_K,
    FULLWIKI_SEARCH_CANDIDATES,
)

from retrieval.reranker import CrossEncoderReranker

BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
DENSE_SEARCHES = ("ivfpq", "exact")


class ExactDenseIndex:
    """Exact inner-product search over every stored document embedding.

    The IVF-PQ index (dense.faiss) compresses each vector to 96 bytes and searches only
    nprobe of its 4096 clusters; this searches all 5.2M full vectors instead. On a GPU
    the rows sit in fp16 (5.2M x 768 is 8 GB) and one search reads them all, a few
    milliseconds on an A100; on CPU they are float32 in RAM (16 GB). search() matches
    faiss: (scores, ids) arrays of shape (queries, k).
    """

    def __init__(self, embeddings_path, ids_path, device="cpu", chunk_rows=1 << 20):
        rows = np.load(embeddings_path, mmap_mode="r")
        self.ids = np.load(ids_path)
        if rows.ndim != 2 or len(self.ids) != rows.shape[0]:
            raise ValueError(f"{embeddings_path} and {ids_path} do not describe the same documents.")
        self.ntotal = int(rows.shape[0])
        self.device = str(device)
        self._lock = threading.Lock()
        self._torch = None
        if self.device.startswith("cuda"):
            import torch

            self._torch = torch
            self.matrix = torch.empty(rows.shape, dtype=torch.float16, device=self.device)
            for start in range(0, self.ntotal, chunk_rows):  # copy in slices: no 8 GB host copy
                block = np.ascontiguousarray(rows[start : start + chunk_rows], dtype=np.float16)
                self.matrix[start : start + len(block)].copy_(torch.from_numpy(block))
        else:
            self.matrix = np.asarray(rows, dtype=np.float32)

    def search(self, queries, k):
        k = min(int(k), self.ntotal)
        queries = np.ascontiguousarray(queries, dtype=np.float32)
        if self._torch is None:
            scores = queries @ self.matrix.T
            top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
            top_scores = np.take_along_axis(scores, top, axis=1)
            order = np.argsort(-top_scores, axis=1, kind="stable")
            return np.take_along_axis(top_scores, order, axis=1), self.ids[np.take_along_axis(top, order, axis=1)]
        torch = self._torch
        with self._lock, torch.inference_mode():
            query_rows = torch.from_numpy(queries).to(self.device, dtype=torch.float16)
            scores, top = torch.topk(query_rows @ self.matrix.T, k, dim=1)
            return scores.float().cpu().numpy(), self.ids[top.cpu().numpy()]


def reciprocal_rank_fusion(sparse_hits, dense_hits, rrf_k=60):
    scores = defaultdict(float)
    metadata = {}

    for rank, hit in enumerate(sparse_hits, 1):
        doc_id = str(hit["doc_id"])
        scores[doc_id] += 1.0 / (rrf_k + rank)
        metadata.setdefault(doc_id, {})
        metadata[doc_id].update({
            "bm25_rank": rank,
            "bm25_score": float(hit["score"]),
        })

    for rank, hit in enumerate(dense_hits, 1):
        doc_id = str(hit["doc_id"])
        scores[doc_id] += 1.0 / (rrf_k + rank)
        metadata.setdefault(doc_id, {})
        metadata[doc_id].update({
            "dense_rank": rank,
            "dense_score": float(hit["score"]),
        })

    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    output = []
    for rank, (doc_id, fused_score) in enumerate(ranked, 1):
        row = {
            "doc_id": doc_id,
            "rank": rank,
            "fused_score": float(fused_score),
            "bm25_rank": None,
            "bm25_score": None,
            "dense_rank": None,
            "dense_score": None,
        }
        row.update(metadata[doc_id])
        output.append(row)
    return output


class FullWikiSearchBackend:
    """Shared read-only global retrieval backend.

    Load this once per benchmark process. Per-question state lives in lightweight
    FullWikiSession objects created via create_session().
    """

    def __init__(
        self,
        bm25_index_dir=FULLWIKI_BM25_INDEX_DIR,
        dense_index_path=FULLWIKI_DENSE_INDEX_PATH,
        manifest_path=FULLWIKI_INDEX_MANIFEST,
        mode="hybrid",
        candidate_k=FULLWIKI_SEARCH_CANDIDATES,
        rrf_k=FULLWIKI_RRF_K,
        dense_query_device=DENSE_QUERY_DEVICE,
        dense_nprobe=None,
        dense_search="ivfpq",
        local_reranker_model=None,
        local_reranker_device="cpu",
        local_reranker_max_length=512,
        local_reranker_batch_size=16,
    ):
        if mode not in {"bm25", "dense", "hybrid"}:
            raise ValueError("mode must be one of: bm25, dense, hybrid")
        if dense_search not in DENSE_SEARCHES:
            raise ValueError(f"dense_search must be one of: {', '.join(DENSE_SEARCHES)}")
        self.dense_search = dense_search

        self.mode = mode
        self.candidate_k = int(candidate_k)
        self.rrf_k = int(rrf_k)
        self.dense_query_device = dense_query_device
        self._requested_dense_nprobe = dense_nprobe
        self.bm25_index_dir = str(bm25_index_dir)
        self.dense_index_path = str(dense_index_path)
        self.manifest_path = str(manifest_path)
        self.manifest = self._load_manifest()
        self._dense_lock = threading.Lock()
        self._hybrid_executor = ThreadPoolExecutor(max_workers=32, thread_name_prefix="hybrid_retrieval")

        # Thread-safe retrieval caches
        self._doc_id_cache = {}
        self._doc_cache_lock = threading.Lock()

        self._title_doc_cache = {}
        self._title_cache_lock = threading.Lock()

        self._query_embed_cache = {}
        self._embed_cache_lock = threading.Lock()
        self._dense_queue = None
        self._dense_worker_thread = None

        try:
            os.environ.setdefault("OPENAI_API_KEY", "EMPTY")
            from pyserini.search.lucene import LuceneSearcher
        except ImportError as exc:
            raise RuntimeError(
                "Pyserini is required for FullWiki retrieval. Install the project environment first."
            ) from exc

        if not os.path.isdir(self.bm25_index_dir):
            raise FileNotFoundError(
                f"BM25 index not found at {self.bm25_index_dir}. Run retrieval/build_fullwiki_index.py first."
            )
        self.lucene = LuceneSearcher(self.bm25_index_dir)

        self.faiss = None
        self.dense_index = None
        self.encoder = None
        self.dense_model_name = None
        self.dense_nprobe = None
        if self.mode in {"dense", "hybrid"}:
            self._load_dense_backend()

        # Query-local cross-encoder, shared by both systems' sessions.
        self.local_reranker = None
        if local_reranker_model:
            self.local_reranker = CrossEncoderReranker(
                local_reranker_model,
                device=local_reranker_device,
                max_length=local_reranker_max_length,
                batch_size=local_reranker_batch_size,
            )

        self.db_path = os.path.join(os.path.dirname(self.manifest_path), "hyperlink_graph.db")
        alt_db_path = os.path.join("data", "fullwiki", "hyperlink_graph.db")
        if not os.path.isfile(self.db_path) and os.path.isfile(alt_db_path):
            self.db_path = alt_db_path

        self.title_graph_path = os.path.join(os.path.dirname(self.manifest_path), "title_graph.json")
        alt_graph_path = os.path.join("data", "fullwiki", "title_graph.json")
        if not os.path.isfile(self.title_graph_path) and os.path.isfile(alt_graph_path):
            self.title_graph_path = alt_graph_path
        self.title_graph = self._load_title_graph()

        self.title_to_doc_id_path = os.path.join(os.path.dirname(self.manifest_path), "title_to_doc_id.json")
        alt_title_path = os.path.join("data", "fullwiki", "title_to_doc_id.json")
        if not os.path.isfile(self.title_to_doc_id_path) and os.path.isfile(alt_title_path):
            self.title_to_doc_id_path = alt_title_path
        self.title_to_doc_id = self._load_title_to_doc_id()

    def _load_title_graph(self):
        import logging
        logger = logging.getLogger("fullwiki_retriever")
        if os.path.isfile(self.title_graph_path):
            try:
                with open(self.title_graph_path, encoding="utf-8") as f:
                    return json.load(f)
            except Exception as exc:
                logger.warning(f"Failed to load title_graph at {self.title_graph_path}: {exc}")
                return {}
        else:
            logger.warning(f"title_graph.json not found at {self.title_graph_path}")
        return {}

    def _load_title_to_doc_id(self):
        import logging
        logger = logging.getLogger("fullwiki_retriever")
        if os.path.isfile(self.title_to_doc_id_path):
            try:
                with open(self.title_to_doc_id_path, encoding="utf-8") as f:
                    return json.load(f)
            except Exception as exc:
                logger.warning(f"Failed to load title_to_doc_id at {self.title_to_doc_id_path}: {exc}")
                return {}
        return {}

    def get_outgoing_links(self, title):
        if not title or not self.title_graph:
            return []
        norm = str(title).strip().lower()
        if title in self.title_graph:
            return self.title_graph[title]
        for t, links in self.title_graph.items():
            if t.lower() == norm:
                return links
        return []

    def _get_db_conn(self):
        if not hasattr(self, "_db_conn") or self._db_conn is None:
            if hasattr(self, "db_path") and os.path.isfile(self.db_path):
                try:
                    import sqlite3
                    self._db_conn = sqlite3.connect(
                        f"file:{self.db_path}?mode=ro",
                        uri=True,
                        check_same_thread=False,
                    )
                except Exception:
                    self._db_conn = None
            else:
                self._db_conn = None
        return self._db_conn

    def get_outgoing_edges(self, title):
        if not title:
            return []
        conn = self._get_db_conn()
        if conn:
            try:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT source_title, source_doc_id, source_sent_id, anchor_text, target_title, target_doc_id "
                    "FROM edges WHERE source_title = ? COLLATE NOCASE",
                    (title,)
                )
                rows = cursor.fetchall()
                return [
                    {
                        "source_title": r[0],
                        "source_doc_id": r[1],
                        "source_sent_id": r[2],
                        "anchor_text": r[3],
                        "target_title": r[4],
                        "target_doc_id": r[5],
                    }
                    for r in rows
                ]
            except Exception:
                pass

        links = self.get_outgoing_links(title)
        return [
            {
                "source_title": title,
                "source_doc_id": "",
                "source_sent_id": 0,
                "anchor_text": target,
                "target_title": target,
                "target_doc_id": "",
            }
            for target in links
        ]

    def get_target_outdegree(self, target_title):
        if not target_title:
            return 1
        conn = self._get_db_conn()
        if conn:
            try:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT count FROM outdegree WHERE target_title = ?",
                    (target_title.strip().lower(),)
                )
                row = cursor.fetchone()
                if row:
                    return row[0]
            except Exception:
                pass
        return 1

    def _load_manifest(self):
        if not os.path.isfile(self.manifest_path):
            raise FileNotFoundError(
                f"FullWiki index manifest not found at {self.manifest_path}. "
                "Run retrieval/build_fullwiki_index.py first."
            )
        with open(self.manifest_path, encoding="utf-8") as f:
            return json.load(f)

    def _load_dense_backend(self):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("Dense FullWiki retrieval requires sentence-transformers.") from exc

        dense_manifest = self.manifest.get("dense", {})
        self.dense_model_name = dense_manifest.get("model", "BAAI/bge-base-en-v1.5")
        if self.dense_search == "exact":
            index_dir = os.path.dirname(os.path.abspath(self.dense_index_path))
            embeddings_path = os.path.join(index_dir, dense_manifest.get("embeddings_file", "dense_embeddings.npy"))
            ids_path = os.path.join(index_dir, dense_manifest.get("ids_file", "dense_ids.npy"))
            if not (os.path.isfile(embeddings_path) and os.path.isfile(ids_path)):
                raise FileNotFoundError(
                    f"Exact dense search needs {embeddings_path} and {ids_path}, which "
                    "retrieval/build_fullwiki_index.py writes; use dense_search=ivfpq with an older index."
                )
            self.dense_index = ExactDenseIndex(embeddings_path, ids_path, device=self.dense_query_device)
        else:
            try:
                import faiss
            except ImportError as exc:
                raise RuntimeError("IVF-PQ dense search requires faiss-cpu.") from exc
            if not os.path.isfile(self.dense_index_path):
                raise FileNotFoundError(
                    f"Dense index not found at {self.dense_index_path}. Run retrieval/build_fullwiki_index.py first."
                )
            nprobe = self._requested_dense_nprobe
            if nprobe is None:
                nprobe = dense_manifest.get("nprobe", 16)
            self.dense_nprobe = int(nprobe)
            self.faiss = faiss

            # Set FAISS OpenMP threads explicitly to prevent CPU oversubscription across 64 workers
            faiss_omp_threads = int(os.getenv("FAISS_OMP_NUM_THREADS", "1"))
            faiss.omp_set_num_threads(faiss_omp_threads)

            self.dense_index = faiss.read_index(self.dense_index_path)
            if hasattr(self.dense_index, "nprobe"):
                self.dense_index.nprobe = self.dense_nprobe
        self.encoder = SentenceTransformer(self.dense_model_name, device=self.dense_query_device)

        # Central Dense Query Batching Queue & Worker
        self._dense_queue = queue.Queue()
        self._dense_worker_thread = threading.Thread(target=self._dense_batch_worker_loop, daemon=True)
        self._dense_worker_thread.start()

    def _dense_batch_worker_loop(self):
        while True:
            try:
                first_item = self._dense_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            gathered_items = [first_item]
            max_batch = 32
            start_wait = time.perf_counter()

            while len(gathered_items) < max_batch and (time.perf_counter() - start_wait) < 0.002:
                try:
                    item = self._dense_queue.get_nowait()
                    gathered_items.append(item)
                except queue.Empty:
                    break

            if not gathered_items:
                continue

            unique_queries = []
            query_to_indices = {}
            for idx, item in enumerate(gathered_items):
                q = item["query"]
                if q not in query_to_indices:
                    query_to_indices[q] = []
                    unique_queries.append(q)
                query_to_indices[q].append(idx)

            formatted_queries = [BGE_QUERY_INSTRUCTION + q for q in unique_queries]

            try:
                with self._dense_lock:
                    embeddings = self.encoder.encode(
                        formatted_queries,
                        batch_size=min(32, len(formatted_queries)),
                        normalize_embeddings=True,
                        convert_to_numpy=True,
                        show_progress_bar=False,
                    ).astype("float32")

                with self._embed_cache_lock:
                    for q, emb in zip(unique_queries, embeddings):
                        norm_q = q.strip().lower()
                        if len(self._query_embed_cache) < 50000:
                            self._query_embed_cache[norm_q] = emb

                for q, emb in zip(unique_queries, embeddings):
                    for idx in query_to_indices[q]:
                        item = gathered_items[idx]
                        item["embedding"] = emb
                        item["event"].set()

            except Exception as exc:
                for item in gathered_items:
                    item["exception"] = exc
                    item["event"].set()

            for _ in range(len(gathered_items)):
                self._dense_queue.task_done()

    def _encode_query_batched(self, query):
        norm_q = query.strip().lower()
        with self._embed_cache_lock:
            cached_encoded = self._query_embed_cache.get(norm_q)

        if cached_encoded is not None:
            return cached_encoded

        if self._dense_queue is None:
            with self._dense_lock:
                if self._dense_queue is None:
                    self._load_dense_backend()

        event = threading.Event()
        item = {
            "query": query,
            "event": event,
            "embedding": None,
            "exception": None,
        }
        self._dense_queue.put(item)
        signaled = event.wait(timeout=60.0)
        if not signaled:
            raise TimeoutError("Dense query batch worker timed out.")
        if item["exception"] is not None:
            raise item["exception"]

        return item["embedding"]

    def _parse_lucene_doc(self, doc_id):
        doc_id_str = str(doc_id)
        with self._doc_cache_lock:
            if doc_id_str in self._doc_id_cache:
                return dict(self._doc_id_cache[doc_id_str])

        doc = self.lucene.doc(doc_id_str)
        if doc is None:
            return None
        raw = doc.raw()
        if raw is None:
            return None
        data = json.loads(raw)
        data["id"] = str(data.get("id", doc_id))
        data["doc_id"] = data["id"]
        data["sentences"] = [str(sentence) for sentence in data.get("sentences", [])]

        with self._doc_cache_lock:
            if len(self._doc_id_cache) < 200000:
                self._doc_id_cache[doc_id_str] = data
        return dict(data)

    def get_doc_by_title(self, title):
        title = str(title or "").strip().strip("'\"")
        if not title:
            return None
        norm_target = title.lower()
        with self._title_cache_lock:
            if norm_target in self._title_doc_cache:
                res = self._title_doc_cache[norm_target]
                return dict(res) if res else None

        found_doc = None
        if self.title_to_doc_id and norm_target in self.title_to_doc_id:
            doc_id = self.title_to_doc_id[norm_target]
            found_doc = self._parse_lucene_doc(doc_id)

        if not found_doc:
            escaped_title = title.replace('"', '\\"')
            hits = self.lucene.search(f'"{escaped_title}"', k=10)
            for hit in hits:
                doc = self._parse_lucene_doc(str(hit.docid))
                if doc and str(doc.get("title", "")).strip().lower() == norm_target:
                    found_doc = doc
                    break

        with self._title_cache_lock:
            if len(self._title_doc_cache) < 100000:
                self._title_doc_cache[norm_target] = found_doc

        return dict(found_doc) if found_doc else None

    def _bm25_search(self, query, k):
        started = time.perf_counter()
        hits = self.lucene.search(query, k=k)
        rows = [{"doc_id": str(hit.docid), "score": float(hit.score)} for hit in hits]
        return rows, time.perf_counter() - started

    def _dense_search(self, query, k):
        started = time.perf_counter()
        encoded = self._encode_query_batched(query)

        if encoded.ndim == 1:
            encoded_mat = np.expand_dims(encoded, axis=0)
        else:
            encoded_mat = encoded

        scores, ids = self.dense_index.search(encoded_mat, int(k))

        rows = []
        for doc_id, score in zip(ids[0], scores[0]):
            if int(doc_id) < 0:
                continue
            rows.append({"doc_id": str(int(doc_id)), "score": float(score)})
        return rows, time.perf_counter() - started

    def search(self, query, top_k=1, mode=None):
        query = str(query).strip().strip("'\"")
        if not query:
            return {"query": query, "mode": mode or self.mode, "hits": [], "latency_ms": {}}

        mode = mode or self.mode
        candidate_k = max(int(top_k), self.candidate_k)
        sparse_hits = []
        dense_hits = []
        bm25_latency = 0.0
        dense_latency = 0.0

        if mode == "hybrid":
            f_bm25 = self._hybrid_executor.submit(self._bm25_search, query, candidate_k)
            dense_hits, dense_latency = self._dense_search(query, candidate_k)
            sparse_hits, bm25_latency = f_bm25.result()
        elif mode == "bm25":
            sparse_hits, bm25_latency = self._bm25_search(query, candidate_k)
        elif mode == "dense":
            dense_hits, dense_latency = self._dense_search(query, candidate_k)

        fuse_started = time.perf_counter()
        if mode == "bm25":
            ranking = [
                {
                    "doc_id": hit["doc_id"],
                    "rank": rank,
                    "fused_score": None,
                    "bm25_rank": rank,
                    "bm25_score": hit["score"],
                    "dense_rank": None,
                    "dense_score": None,
                }
                for rank, hit in enumerate(sparse_hits, 1)
            ]
        elif mode == "dense":
            ranking = [
                {
                    "doc_id": hit["doc_id"],
                    "rank": rank,
                    "fused_score": None,
                    "bm25_rank": None,
                    "bm25_score": None,
                    "dense_rank": rank,
                    "dense_score": hit["score"],
                }
                for rank, hit in enumerate(dense_hits, 1)
            ]
        else:
            ranking = reciprocal_rank_fusion(sparse_hits, dense_hits, self.rrf_k)
        fusion_latency = time.perf_counter() - fuse_started

        hydrated = []
        for row in ranking[: int(top_k)]:
            document = self._parse_lucene_doc(row["doc_id"])
            if document is None:
                continue
            document.update(row)
            hydrated.append(document)

        search_wall_clock = max(bm25_latency, dense_latency) if mode == "hybrid" else (bm25_latency + dense_latency)
        total_search_latency = search_wall_clock + fusion_latency

        return {
            "query": query,
            "mode": mode,
            "candidate_k": candidate_k,
            "top_k": int(top_k),
            "hits": hydrated,
            "latency_ms": {
                "bm25": round(bm25_latency * 1000, 3),
                "dense": round(dense_latency * 1000, 3),
                "fusion": round(fusion_latency * 1000, 3),
                "total": round(total_search_latency * 1000, 3),
            },
        }

    @staticmethod
    def _page_reranker_passage(document):
        title = str(document.get("title", "")).strip()
        sentences = [
            str(text).strip()
            for text in document.get("sentences", [])
            if str(text).strip()
        ]
        body = " ".join(sentences).strip()
        return f"{title}\n{body}".strip() if body else title

    def score_page_documents(self, query_context, documents):
        """Score exactly one full-intro passage per document for the current search."""
        if self.local_reranker is None:
            raise RuntimeError("Local reranker is not configured on this FullWiki backend.")
        documents = list(documents or [])
        passages = [self._page_reranker_passage(doc) for doc in documents]
        pairs = [(str(query_context), passage) for passage in passages]
        if not pairs:
            return [], 0.0, 0

        # Cheap telemetry only. The model itself still owns exact tokenizer truncation.
        max_length = int(getattr(self.local_reranker, "max_length", 512))
        estimated_truncated = sum(
            1
            for q, p in pairs
            if len(q.split()) + len(p.split()) + 3 > max_length
        )
        scores, latency = self.local_reranker.score_pairs(pairs)
        return [float(score) for score in scores], latency, estimated_truncated

    def create_session(self, question, **options):
        """One question's FullWikiSession; options are its settings."""
        return FullWikiSession(self, question, **options)

    def describe(self):
        return {
            "backend": "fullwiki",
            "retriever": self.mode,
            "candidate_k": self.candidate_k,
            "rrf_k": self.rrf_k if self.mode == "hybrid" else None,
            "bm25_index_dir": os.path.abspath(self.bm25_index_dir),
            "dense_index_path": os.path.abspath(self.dense_index_path) if self.mode in {"dense", "hybrid"} else None,
            "dense_model": self.dense_model_name,
            "dense_query_device": self.dense_query_device if self.mode in {"dense", "hybrid"} else None,
            "dense_search": self.dense_search if self.mode in {"dense", "hybrid"} else None,
            "dense_nprobe": self.dense_nprobe,
            "local_reranker": (
                self.local_reranker.describe() if self.local_reranker is not None else None
            ),
            "index_manifest": self.manifest,
        }


class FullWikiSession:
    """One question's searches over the shared backend, and the pages they showed.

    Both systems open with search(question), which shows the question's own question_top_k
    best pages, scored against the question alone. The single-pass baseline
    (pages_per_search=0) stops there. Every later search, made only by the ReAct agent, is
    scored against the question and the search together and shows its pages_per_search best
    pages that are not shown yet; a page whose title is exactly the search comes first.

    A page is always shown whole, each sentence with its HotpotQA sentence ID, so the
    session's memory is simply the list of pages it has shown.
    """

    def __init__(
        self,
        backend,
        question,
        rerank_top_k=50,
        question_top_k=7,
        pages_per_search=3,
        use_graph_expansion=False,
        graph_focus_doc_count=2,
        graph_candidate_quota=10,
        graph_weight_anchor_overlap=1.5,
        graph_weight_title_overlap=1.0,
        graph_weight_outdegree_penalty=0.3,
    ):
        self.backend = backend
        self.question = str(question).strip()
        self.rerank_top_k = int(rerank_top_k)
        self.question_top_k = int(question_top_k)
        self.pages_per_search = int(pages_per_search)
        self.use_graph_expansion = bool(use_graph_expansion)
        self.graph_focus_doc_count = int(graph_focus_doc_count)
        self.graph_candidate_quota = int(graph_candidate_quota)
        self.graph_w_anchor = float(graph_weight_anchor_overlap)
        self.graph_w_title = float(graph_weight_title_overlap)
        self.graph_w_outdegree = float(graph_weight_outdegree_penalty)
        if not 1 <= self.question_top_k <= self.rerank_top_k:
            raise ValueError("question_top_k must be between 1 and rerank_top_k")
        if not 0 <= self.pages_per_search <= self.rerank_top_k:
            raise ValueError("pages_per_search must be between 0 and rerank_top_k")
        if getattr(backend, "local_reranker", None) is None:
            raise RuntimeError("FullWiki sessions need the backend's page reranker.")
        self.reset()

    def reset(self):
        self.shown = []  # every page shown so far, in the order it was shown
        self.current_page_title = None  # the best page of the latest search
        self.last_result = None

    @property
    def visited_pages(self):
        return [page["title"] for page in self.shown]

    def page_sentences(self, title):
        """A page's full intro, indexed by HotpotQA sent_id (None if unknown).

        Pages already shown come first because get_doc_by_title cleans up model-written
        queries (it strips quotes), which can miss real titles such as '"Weird Al" Yankovic'.
        """
        for page in self.shown:
            if page["title"] == title:
                return list(page["sentences"])
        page = self.backend.get_doc_by_title(title)
        return list(page.get("sentences") or []) if page else None

    def find_page(self, title):
        """The page whose title is exactly `title` (any case), as {"title", "sentences"}, or None."""
        page = self.backend.get_doc_by_title(title)
        if not page or not page.get("sentences"):
            return None
        return {"title": page["title"], "sentences": list(page["sentences"])}

    @staticmethod
    def _normalize(text):
        return " ".join(str(text).strip().strip("'\"").lower().split())

    def _add_exact_title_page(self, query, hits):
        """Make sure the page titled exactly like the search is a candidate. It takes the last
        candidate's place, so the reranker never scores more than rerank_top_k pages."""
        wanted = self._normalize(query)
        if any(self._normalize(hit["title"]) == wanted for hit in hits):
            return hits, False
        page = self.backend.get_doc_by_title(query)
        if not page or page["doc_id"] in {hit["doc_id"] for hit in hits}:
            return hits, False
        page = {**page, "rank": max((hit["rank"] for hit in hits), default=0) + 1}
        return hits[: self.rerank_top_k - 1] + [page], True

    def _add_linked_pages(self, query, hits):
        """Graph expansion: the best pages linked from the pages in focus (the latest search's
        best page and the first ones shown) take the place of the last candidates."""
        focus = [self.current_page_title] + self.visited_pages[: self.graph_focus_doc_count]
        focus = [title for title in dict.fromkeys(focus) if title]
        query_words = set(f"{self._normalize(self.question)} {self._normalize(query)}".split())
        shown = {self._normalize(title) for title in self.visited_pages}

        best_by_target = {}
        for source in focus:
            for edge in self.backend.get_outgoing_edges(source):
                target = edge["target_title"]
                if self._normalize(target) in shown:
                    continue
                score = (
                    self.graph_w_anchor * len(query_words & set(self._normalize(edge["anchor_text"]).split()))
                    + self.graph_w_title * len(query_words & set(self._normalize(target).split()))
                    - self.graph_w_outdegree * math.log1p(self.backend.get_target_outdegree(target))
                )
                if target not in best_by_target or score > best_by_target[target][0]:
                    best_by_target[target] = (score, edge)

        linked, log = [], []
        have = {hit["doc_id"] for hit in hits}
        for score, edge in sorted(best_by_target.values(), key=lambda row: row[0], reverse=True):
            if len(linked) >= min(self.graph_candidate_quota, self.rerank_top_k):
                break
            page = self.backend.get_doc_by_title(edge["target_title"])
            if not page or page["doc_id"] in have:
                continue
            have.add(page["doc_id"])
            linked.append({**page, "rank": len(hits) + len(linked) + 1, "graph_candidate": True})
            log.append({
                "source_title": edge["source_title"],
                "source_sent_id": edge["source_sent_id"],
                "anchor_text": edge["anchor_text"],
                "target_title": edge["target_title"],
                "score": round(score, 4),
            })
        return hits[: self.rerank_top_k - len(linked)] + linked, log

    def _rank_pages(self, context, hits):
        """The candidates by reranker score, each page scored once on its full intro."""
        scores, latency, truncated = self.backend.score_page_documents(context, hits)
        ranked = [
            {**hit, "retrieval_rank": hit["rank"], "local_rerank_score": float(score)}
            for hit, score in zip(hits, scores, strict=True)
        ]
        ranked.sort(key=lambda page: (-page["local_rerank_score"], page["retrieval_rank"], page["doc_id"]))
        for rank, page in enumerate(ranked, 1):
            page["local_rerank_rank"] = rank
        return ranked, latency, truncated

    def _show(self, page):
        """Add a page to the ones shown; returns its text and its visible sentences."""
        self.shown.append(page)
        sentences = [
            {"sent_id": sent_id, "text": str(text).strip()}
            for sent_id, text in enumerate(page["sentences"])
            if str(text).strip()
        ]
        lines = [f"Retrieved document {len(self.shown)}: {page['title']}"]
        lines += [f"[{page['title']} | sent {item['sent_id']}] {item['text']}" for item in sentences]
        return "\n".join(lines), sentences

    def search(self, query):
        self.last_result = None
        query = str(query).strip().strip("'\"")
        if not query:
            return "Observation: Search query cannot be empty."
        own_search = self._normalize(query) == self._normalize(self.question)

        result = self.backend.search(query, top_k=self.rerank_top_k)
        hits, exact_title_injected, links = list(result["hits"]), False, []
        if not own_search:  # the question's own search gives both systems the same pages
            hits, exact_title_injected = self._add_exact_title_page(query, hits)
            if self.use_graph_expansion and hits:
                hits, links = self._add_linked_pages(query, hits)
        context = query if own_search else f"Question: {self.question}\nCurrent search: {query}"
        ranked, rerank_latency, truncated = self._rank_pages(context, hits)

        wanted = None if own_search else self._normalize(query)
        best = sorted(ranked, key=lambda page: self._normalize(page["title"]) != wanted)
        limit = self.question_top_k if own_search else self.pages_per_search
        already = {page["doc_id"] for page in self.shown}
        new_pages = [page for page in best if page["doc_id"] not in already][:limit]
        shown_before = [page["title"] for page in best[:limit] if page["doc_id"] in already]
        self.current_page_title = best[0]["title"] if best else None

        blocks, shown_hits = [], []
        for page in new_pages:
            text, sentences = self._show(page)
            blocks.append(text)
            shown_hits.append({
                "doc_id": page["doc_id"],
                "title": page["title"],
                "local_rerank_rank": page["local_rerank_rank"],
                "sentences": sentences,
            })

        latency_ms = dict(result["latency_ms"])
        latency_ms["local_page_reranker"] = round(rerank_latency * 1000, 3)
        self.last_result = {
            "action": "search",
            "query": query,
            "status": "loaded" if best else "not_found",
            "retriever": result["mode"],
            "candidate_k": result["candidate_k"],
            "rerank_top_k": self.rerank_top_k,
            "hits": shown_hits,
            "shown_before": shown_before,
            "current_page": self.current_page_title,
            "current_page_is_exact_title": bool(best) and self._normalize(best[0]["title"]) == wanted,
            "exact_title_injected": exact_title_injected,
            "local_reranked_hits": ranked,
            "local_page_pair_count": len(hits),
            "page_pair_estimated_truncations": truncated,
            "graph_expansion_info": links,
            "latency_ms": latency_ms,
        }

        if not best:
            return f"Observation: FullWiki retrieval found no document for '{query}'."
        if self.pages_per_search == 0:
            header = f"Single-pass FullWiki context with {len(new_pages)} page-reranked documents."
        elif own_search:
            header = "The best pages for the question itself:"
        else:
            before = f"already shown above: {'; '.join(shown_before)}" if shown_before else ""
            if new_pages:
                header = f"New pages for '{query}'{f' ({before})' if before else ''}:"
            else:
                header = f"No new pages for '{query}'{f'; {before}' if before else ''}."
        return "\n".join([f"Observation: {header}", "\n\n".join(blocks)]).rstrip("\n")
