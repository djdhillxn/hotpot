"""Project constants.

Experiment settings (model, retrieval and agent knobs) are chosen in config/*.yaml
and resolved by eval/run_eval.py; the constants below are only their code defaults.
Environment variables, optionally loaded from a .env file, are read only for
machine-specific values: the inference server address, the API key, data and index
paths, and the Wikipedia User-Agent. They never change an experiment setting.
"""

import os

import yaml
from dotenv import load_dotenv

load_dotenv()


def load_eval_config(config_path):
    """Load an experiment YAML file. A missing file is an error, not an empty config."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


# Machine-specific: where the OpenAI-compatible inference server (vLLM) runs.
OPENAI_API_BASE = os.getenv("OPENAI_API_BASE", "http://localhost:8000/v1")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "EMPTY")

# Prevent Pyserini / OpenAI SDK top-level import error when running local models without OpenAI key
os.environ.setdefault("OPENAI_API_KEY", OPENAI_API_KEY if OPENAI_API_KEY else "EMPTY")

# Reader
LLM_MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"

# ReAct agent
MAX_AGENT_HOPS = 7
REACT_SEARCH_TOP_K = 15
REACT_LOCAL_RERANK_PAGE_COUNT = 4
REACT_MAX_EVIDENCE_SNIPPETS = 12
REACT_MAX_EVIDENCE_CHARS = 6000
REACT_MAX_OBSERVATION_CHARS = 6000
USE_GRAPH_EXPANSION = False
GRAPH_FOCUS_DOC_COUNT = 2
GRAPH_CANDIDATE_QUOTA = 10
GRAPH_WEIGHT_SOURCE_SENT_SCORE = 2.0
GRAPH_WEIGHT_ANCHOR_OVERLAP = 1.5
GRAPH_WEIGHT_TITLE_OVERLAP = 1.0
GRAPH_WEIGHT_OUTDEGREE_PENALTY = 0.3

# Query-local cross-encoder reranker shared by ReAct and the baseline
REACT_LOCAL_RERANKER_MODEL = "BAAI/bge-reranker-base"
REACT_LOCAL_RERANKER_DEVICE = "cuda"
REACT_LOCAL_RERANKER_MAX_LENGTH = 512
REACT_LOCAL_RERANKER_BATCH_SIZE = 32

# Single-pass RAG baseline
BASELINE_SEARCH_TOP_K = 7
BASELINE_RERANK_TOP_K = 15

# Machine/user-specific: identifies this client to the live Wikipedia API.
WIKIPEDIA_USER_AGENT = os.getenv(
    "USER_AGENT", "HotpotQAReActAgent/1.0 (https://github.com/example/hotpot)"
)

HOTPOT_DATA_URLS = {
    "validation": "http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_fullwiki_v1.json",
    "test": "http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_test_fullwiki_v1.json",
}

# HotpotQA global FullWiki retrieval (official October 1, 2017 intro-paragraph corpus)
FULLWIKI_ARCHIVE_URL = os.getenv(
    "FULLWIKI_ARCHIVE_URL",
    "https://nlp.stanford.edu/projects/hotpotqa/enwiki-20171001-pages-meta-current-withlinks-abstracts.tar.bz2",
)
FULLWIKI_ARCHIVE_MD5 = "01edf64cd120ecc03a2745352779514c"
FULLWIKI_DATA_DIR = os.getenv("FULLWIKI_DATA_DIR", "data/fullwiki")
FULLWIKI_ARCHIVE_PATH = os.getenv(
    "FULLWIKI_ARCHIVE_PATH",
    os.path.join(FULLWIKI_DATA_DIR, "enwiki-20171001-pages-meta-current-withlinks-abstracts.tar.bz2"),
)
FULLWIKI_CORPUS_DIR = os.getenv(
    "FULLWIKI_CORPUS_DIR", os.path.join(FULLWIKI_DATA_DIR, "corpus")
)
# The corpus the official archive yields (v1's index manifest, August 2026). A corpus built from
# a copy of the archive's records must have exactly this many documents and match every HotpotQA
# dev paragraph; its fingerprint matches too if the copy keeps the archive's order.
FULLWIKI_CORPUS_DOCUMENTS = 5233235
FULLWIKI_CORPUS_SHA256 = "871838a975c3f96b07630627d9320be4e859d471ebbf278d52dc07145ef1cd3b"
# The archive's only official host, nlp.stanford.edu, was down in December 2026. This Hugging Face
# dataset holds the archive's records unmodified, as one JSON-lines file sorted by page id.
FULLWIKI_MIRROR_REPO = "LovinYou/enwiki-20171001-pages-meta-current-withlinks-abstracts"
FULLWIKI_MIRROR_FILE = "enwiki-20171001-pages-meta-current-withlinks-abstracts.tsv"  # JSON lines, despite .tsv
FULLWIKI_MIRROR_REVISION = "dd8699459339f9a9c9fd4e4d47d181fb70392ce6"
# HotpotQA's FullWiki dev set: its 66,573 context paragraphs come from the same archive
HOTPOT_DEV_REPO = "hotpotqa/hotpot_qa"
HOTPOT_DEV_FILE = "fullwiki/validation-00000-of-00001.parquet"
HOTPOT_DEV_REVISION = "1908d6afbbead072334abe2965f91bd2709910ab"
FULLWIKI_INDEX_DIR = os.getenv("FULLWIKI_INDEX_DIR", "indexes/fullwiki")
FULLWIKI_BM25_INDEX_DIR = os.path.join(FULLWIKI_INDEX_DIR, "bm25")
FULLWIKI_DENSE_INDEX_PATH = os.path.join(FULLWIKI_INDEX_DIR, "dense.faiss")
FULLWIKI_INDEX_MANIFEST = os.path.join(FULLWIKI_INDEX_DIR, "manifest.json")

# Index construction defaults (retrieval/build_fullwiki_index.py) and first-stage search
DENSE_EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
DENSE_QUERY_DEVICE = "cpu"
FULLWIKI_FAISS_FACTORY = "IVF4096,PQ96x8"
FULLWIKI_DENSE_TRAIN_SIZE = 200000
FULLWIKI_DENSE_NPROBE = 64  # written into the index manifest at build time (v1 indexes used 32)
FULLWIKI_SEARCH_CANDIDATES = 50
FULLWIKI_RRF_K = 60
