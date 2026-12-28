"""The agent's memory is its history: every page it is shown stays, whole, in every later prompt."""

from agent.engine import run_react_agent


class PagesTool:
    """Shows the next pages of a fixed list: two for the first search, then one per search."""

    PAGES = [
        ("Inception", ["Inception is a film by Christopher Nolan.", "", "It was released in 2010."]),
        ("Hans Zimmer", ["Hans Zimmer composed its score."]),
        ("Christopher Nolan", ["Christopher Nolan is a film director.", "He was born in London."]),
        ("London", ["London is the capital of England."]),
    ]

    def reset(self):
        self.position = 0
        self.current_page_title = None
        self.last_result = None

    def search(self, query):
        pages = self.PAGES[self.position : self.position + (1 if self.position else 2)]
        self.position += len(pages)
        self.current_page_title = pages[0][0]
        hits = [
            {"title": title, "sentences": [{"sent_id": i, "text": text} for i, text in enumerate(texts) if text]}
            for title, texts in pages
        ]
        self.last_result = {"action": "search", "query": query, "hits": hits}
        lines = [f"[{hit['title']} | sent {s['sent_id']}] {s['text']}" for hit in hits for s in hit["sentences"]]
        return "Observation: New pages:\n" + "\n".join(lines)


class RecordingLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def bind(self, **kwargs):
        self.bound = kwargs
        return self

    def invoke(self, messages):
        self.prompts.append(messages[1].content)
        return type("Reply", (), {"content": self.replies[len(self.prompts) - 1]})()


def test_the_history_only_grows_and_keeps_every_page():
    question = "In which city was the director of Inception born?"
    llm = RecordingLLM([
        "Christopher Nolan directed it, but no page says where he was born.\nAction: search[Christopher Nolan]",
        "Thought: He was born in London.\nAction: search[London]",
        'Thought: Done.\nAction: finish[London]\nSupport: [["Inception", 0], ["Christopher Nolan", 1]]',
    ])
    state = run_react_agent(question=question, llm=llm, toolset=PagesTool(), max_hops=5)

    # The first prompt already holds the pages of the question's own search.
    tail = f"\n(The question again: {question})\nThought: "
    assert llm.prompts[0] == (
        f"Question: {question}\n"
        "Observation: New pages:\n"
        "[Inception | sent 0] Inception is a film by Christopher Nolan.\n"
        "[Inception | sent 2] It was released in 2010.\n"
        "[Hans Zimmer | sent 0] Hans Zimmer composed its score.\n" + tail
    )
    # Each prompt continues the one before it, so the server can reuse the shared start.
    for earlier, later in zip(llm.prompts, llm.prompts[1:]):
        assert earlier.endswith(tail) and later.endswith(tail)
        assert later.startswith(earlier.removesuffix(tail))
    assert (
        "Thought: Christopher Nolan directed it, but no page says where he was born.\n"
        "Action: search[Christopher Nolan]\nObservation: New pages:\n"
    ) in llm.prompts[1]
    assert all(f"| sent {i}] {text}" in llm.prompts[-1]
               for _, texts in PagesTool.PAGES for i, text in enumerate(texts) if text)

    assert state["visited_pages"] == ["Inception", "Hans Zimmer", "Christopher Nolan", "London"]
    assert state["observed_supporting_facts"] == [
        ["Inception", 0], ["Inception", 2], ["Hans Zimmer", 0],
        ["Christopher Nolan", 0], ["Christopher Nolan", 1], ["London", 0],
    ]
    assert state["predicted_supporting_facts"] == [["Inception", 0], ["Christopher Nolan", 1]]
    assert [(edge["source"], edge["target"]) for edge in state["evidence_graph"]] == [
        ("Question", "Inception"), ("Question", "Hans Zimmer"),
        ("Inception", "Christopher Nolan"), ("Christopher Nolan", "London"),
    ]
    assert state["step_count"] == 2 and "Observation:" in llm.bound["stop"]
