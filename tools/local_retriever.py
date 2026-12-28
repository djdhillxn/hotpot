class LocalHotpotRetriever:
    """Offline toolset over one question's own HotpotQA paragraphs, for tests and demos.

    A search opens the one paragraph that matches best and shows it whole.
    """

    def __init__(self, context_paragraphs=None):
        self.corpus = {}
        if context_paragraphs:
            self.load_context(context_paragraphs)
        self.reset()

    def reset(self):
        self.current_page_title = None
        self.last_result = None

    def page_sentences(self, title):
        """All sentences of a context page, indexed by HotpotQA sent_id (None if unknown)."""
        page = self.corpus.get(str(title).lower())
        return list(page["sentences"]) if page else None

    def find_page(self, title):
        """The context page whose title is exactly `title` (any case), or None."""
        page = self.corpus.get(str(title).strip().lower())
        return {"title": page["title"], "sentences": list(page["sentences"])} if page else None

    def load_context(self, paragraphs):
        self.corpus.clear()
        if not paragraphs:
            return

        # HuggingFace Parquet dict-of-lists format.
        if isinstance(paragraphs, dict) and "title" in paragraphs and "sentences" in paragraphs:
            titles = paragraphs["title"]
            sentences_groups = paragraphs["sentences"]
            for title, sentence_group in zip(titles, sentences_groups):
                if title:
                    self._store_paragraph(title, sentence_group)
            return

        # List of dicts or [title, sentences] pairs.
        if isinstance(paragraphs, list):
            for paragraph in paragraphs:
                title = ""
                sentences = []
                if isinstance(paragraph, dict):
                    title = paragraph.get("title", "")
                    sentences = paragraph.get("sentences", [])
                elif isinstance(paragraph, (list, tuple)) and len(paragraph) >= 2:
                    title = str(paragraph[0])
                    sentences = paragraph[1]

                if title:
                    self._store_paragraph(title, sentences)

    def _store_paragraph(self, title, sentences):
        if isinstance(sentences, list):
            sentence_list = [str(sentence) for sentence in sentences]
        else:
            sentence_list = [str(sentences)]

        self.corpus[title.lower()] = {
            "title": title,
            "sentences": sentence_list,
        }

    def _load_page(self, page, query, match_type):
        title = page["title"]
        self.current_page_title = title
        self.last_result = {
            "action": "search",
            "query": query,
            "status": "loaded",
            "match_type": match_type,
            "hits": [{
                "title": title,
                "sentences": [{"sent_id": i, "text": text} for i, text in enumerate(page["sentences"])],
            }],
        }
        lines = [f"[{title} | sent {i}] {text}" for i, text in enumerate(page["sentences"])]
        return f"Observation: Loaded [{title}].\n" + "\n".join(lines or ["(no sentence text available)"])

    def search(self, query):
        query_clean = query.strip().strip("'\"").lower()

        if query_clean in self.corpus:
            return self._load_page(self.corpus[query_clean], query, "exact_title")

        for key, page in self.corpus.items():
            if query_clean in key or key in query_clean:
                return self._load_page(page, query, "title_substring")

        for page in self.corpus.values():
            joined = " ".join(page["sentences"])
            if query_clean in joined.lower():
                return self._load_page(page, query, "text_substring")

        available_titles = [page["title"] for page in self.corpus.values()][:5]
        self.last_result = {
            "action": "search",
            "query": query,
            "status": "not_found",
            "match_type": None,
            "hits": [],
            "available_titles": available_titles,
        }
        return f"Observation: Could not find page for '{query}'. Available documents: {available_titles}"
