"""Separate citation step: pick the supporting sentences once the answer is known.

The ReAct agent and the single-pass baseline answer first. One more model call then
reads the full intro of every page the system was shown, as numbered sentences, and
picks the evidence for that answer; code maps the numbers back to HotpotQA
(title, sent_id) pairs. Predicting supporting facts after the answer, conditioned on
it, follows Quark (Groeneveld et al., EMNLP 2020), and a dedicated supporting-fact
predictor is also how the original HotpotQA baseline works.
"""

import html
import json
import re
import time

from agent.parser import parse_llm_usage

CITATION_PROMPT = """You choose the supporting evidence for the answer to a multi-hop question. You get the question, its answer, and numbered sentences from the Wikipedia pages that were read while answering it.

Pick the sentences a reader needs to get from the question to the answer:
- Use exactly two different pages. For a bridge question, one page links the question to an intermediate entity, and that entity's own page gives the fact that answers it. For a comparison question, use one page for each of the two things compared.
- On each page, pick the one sentence that states the needed fact. Add a second sentence from the same page only when the fact is split across two sentences.
- Use only numbers that appear in the list.

Reply with JSON only, in this form: {"sentences": [3, 8]}

Example (bridge question)
Question: The Eiffel Tower is named after an engineer who contributed to building which monument in New York?
Answer: Statue of Liberty
Page: Eiffel Tower
[1] The Eiffel Tower is a wrought-iron lattice tower in Paris, named after the engineer Gustave Eiffel, whose company designed and built it.
[2] It was built for the 1889 World's Fair.
Page: Champ de Mars
[3] The Champ de Mars is a large public green space in Paris, France.
Page: Gustave Eiffel
[4] Gustave Eiffel was a French civil engineer.
[5] He is best known for the Eiffel Tower and for his contribution to building the Statue of Liberty in New York.
Reply: {"sentences": [1, 5]}

Example (comparison question)
Question: Which magazine was founded first, Rolling Stone or Mother Jones?
Answer: Rolling Stone
Page: Rolling Stone
[1] Rolling Stone is an American monthly magazine founded in San Francisco in 1967 by Jann Wenner and Ralph J. Gleason.
[2] It was first known for its coverage of rock music and for political reporting by Hunter S. Thompson.
Page: Jann Wenner
[3] Jann Simon Wenner is an American magazine publisher who co-founded Rolling Stone.
Page: Mother Jones (magazine)
[4] Mother Jones is an American progressive magazine founded in 1976 that focuses on news, commentary and investigative reporting.
Reply: {"sentences": [1, 4]}"""


def format_citation_request(question, answer, pages):
    """The user message, and a map from each displayed number to [title, sent_id].

    pages: [(title, [sentence, ...]), ...], each page's full intro in HotpotQA order
    (list index = sent_id). HTML entities from the corpus are decoded for display only.
    """
    lines = [f"Question: {question}", f"Answer: {answer}"]
    numbered = {}
    for title, sentences in pages:
        lines.append(f"Page: {html.unescape(str(title))}")
        for sent_id, sentence in enumerate(sentences):
            text = html.unescape(str(sentence)).strip()
            if text:
                numbered[len(numbered) + 1] = [title, sent_id]
                lines.append(f"[{len(numbered)}] {text}")
    return "\n".join(lines), numbered


def parse_citation_output(text, numbered):
    """Map the model's sentence numbers to [title, sent_id] pairs; unknown numbers are ignored."""
    numbers = None
    for candidate in re.findall(r"\{[^{}]*\}", text or ""):
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and isinstance(payload.get("sentences"), list):
            numbers = payload["sentences"]
            break
    if numbers is None:  # tolerate a bare list such as "[3, 8]"
        match = re.search(r"\[([\d,\s]*)\]", text or "")
        numbers = re.findall(r"\d+", match.group(1)) if match else []

    facts = []
    for number in numbers:
        try:
            fact = numbered.get(int(number))
        except (TypeError, ValueError):
            continue
        if fact and fact not in facts:
            facts.append(fact)
    return facts


def cite_supporting_facts(question, answer, pages, llm):
    """One model call that picks the supporting sentences for a given answer."""
    request, numbered = format_citation_request(question, answer, pages)
    started = time.perf_counter()
    response = llm.invoke([("system", CITATION_PROMPT), ("human", request)])
    latency = time.perf_counter() - started
    text = response.content if hasattr(response, "content") else str(response)
    return {
        "supporting_facts": parse_citation_output(text, numbered),
        "raw_model_output": text,
        "llm_latency_seconds": round(latency, 6),
        "llm_usage": parse_llm_usage(response),
        "candidate_pages": len(pages),
        "candidate_sentences": len(numbered),
        "shown_facts": list(numbered.values()),
    }


def add_citation_step(state, llm, toolset):
    """Re-cite a finished run's answer with the citation step.

    The candidates are the pages whose sentences the system was shown, in the order it
    first saw them, each with its full intro from toolset.page_sentences(title); those
    sentences join observed_supporting_facts, since this call shows them. The system's
    own citations move to state["agent_supporting_facts"]; the step's choice becomes
    predicted_supporting_facts unless it returns nothing usable, in which case the
    system's own citations stand. Skipped when there is no answer or the toolset cannot
    return full pages (live Wikipedia).
    """
    page_sentences = getattr(toolset, "page_sentences", None)
    answer = state.get("final_answer")
    titles = list(dict.fromkeys(fact[0] for fact in state.get("observed_supporting_facts") or []))
    if page_sentences is None or not answer or not titles:
        return state
    pages = [(title, page_sentences(title)) for title in titles]
    pages = [(title, sentences) for title, sentences in pages if sentences]
    if not pages:
        return state

    citation = cite_supporting_facts(state["question"], answer, pages, llm)
    observed = list(state.get("observed_supporting_facts") or [])
    state["observed_supporting_facts"] = observed + [
        fact for fact in citation.pop("shown_facts") if fact not in observed
    ]
    state["agent_supporting_facts"] = list(state.get("predicted_supporting_facts") or [])
    state["citation"] = citation
    if citation["supporting_facts"]:
        state["predicted_supporting_facts"] = citation["supporting_facts"]
    return state
