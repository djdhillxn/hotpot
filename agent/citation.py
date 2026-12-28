"""Supporting facts: a system's own citations, or a separate citation step.

The ReAct agent and the single-pass baseline cite sentences along with their answer. Every
HotpotQA question has evidence on exactly two pages, so citations that name two pages stand
as they are: on v2's dev runs they beat the citation step (Joint F1 59.5 against 51.5 for
ReAct, 44.7 against 44.2 for the baseline).

For all other answers one more model call reads the full intro of every page the system was
shown, as numbered sentences, and picks the evidence for that answer; code maps the numbers
back to HotpotQA (title, sent_id) pairs. Predicting supporting facts after the answer,
conditioned on it, follows Quark (Groeneveld et al., EMNLP 2020), and a dedicated
supporting-fact predictor is also how the original HotpotQA baseline works.

Pages whose title is exactly the answer or a multi-word name in the question ("Scott
Derrickson", "Ed Wood") join the candidates even if the system never opened them. On
v1's runs this raises the share of questions whose two gold pages both reach this step
from 65.3% to 71.5% for ReAct and from 57.8% to 64.4% for the baseline.
"""

import html
import json
import re
import time

from agent.parser import parse_llm_usage

MAX_ADDED_PAGES = 4  # pages found by exact title, on top of the pages the system was shown

# Lower-case words allowed inside a capitalized name ("Pride and Prejudice", "Leonardo da Vinci").
_NAME_CONNECTORS = frozenset("of the de du la le von van der del da di y for in on at upon to a an and &".split())
# A capitalized first word that starts the question rather than a name.
_QUESTION_OPENERS = frozenset(
    "is are was were am do does did can could has have had will would shall should may might must "
    "which what who whom whose when where why how in on at the a an for of from by with name".split()
)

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


def _title_key(title):
    """A title without the differences models make when they copy one: case, commas,
    periods, outer quotes and HTML entities."""
    text = html.unescape(str(title)).strip().strip("'\"").lower()
    return " ".join(text.replace(",", "").replace(".", "").split())


def split_citations(facts, shown_facts):
    """Split a system's own [title, sent_id] citations into those that name a sentence it
    was shown, with the page's exact title, and those that do not."""
    shown = {(_title_key(title), sent_id): [title, sent_id] for title, sent_id in shown_facts}
    valid, invalid = [], []
    for title, sent_id in facts:
        fact = shown.get((_title_key(title), sent_id))
        if fact is None:
            invalid.append([title, sent_id])
        elif fact not in valid:
            valid.append(fact)
    return valid, invalid


def number_sentences(pages):
    """Pages as numbered sentences, and a map from each number to [title, sent_id].

    pages: [(title, [sentence, ...]), ...], each page's full intro in HotpotQA order
    (list index = sent_id). HTML entities from the corpus are decoded for display only.
    """
    lines, numbered = [], {}
    for title, sentences in pages:
        lines.append(f"Page: {html.unescape(str(title))}")
        for sent_id, sentence in enumerate(sentences):
            text = html.unescape(str(sentence)).strip()
            if text:
                numbered[len(numbered) + 1] = [title, sent_id]
                lines.append(f"[{len(numbered)}] {text}")
    return "\n".join(lines), numbered


def format_citation_request(question, answer, pages):
    """The user message, and number_sentences()'s map."""
    text, numbered = number_sentences(pages)
    return f"Question: {question}\nAnswer: {answer}\n{text}", numbered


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


def shown_pages(state, toolset):
    """Every page whose sentences the system was shown, in first-seen order, as
    (title, full intro) pairs; empty when the toolset cannot return full pages."""
    page_sentences = getattr(toolset, "page_sentences", None)
    if page_sentences is None:
        return []
    titles = dict.fromkeys(fact[0] for fact in state.get("observed_supporting_facts") or [])
    pages = [(title, page_sentences(title)) for title in titles]
    return [(title, sentences) for title, sentences in pages if sentences]


def title_candidates(question, answer):
    """Strings that may be a page's exact title: the answer, then quoted and
    capitalized phrases of the question ("Scott Derrickson and Ed Wood" also yields
    "Scott Derrickson" and "Ed Wood", but "Kiss and Tell" stays whole).

    On v1's dev runs, numbers, yes/no answers and unquoted one-word names from the
    question almost never named a missing gold page, so they are left out.
    """
    answer = str(answer or "").strip()
    found = [answer] if answer.lower() not in {"yes", "no"} else []
    found += [a or b for a, b in re.findall(r'"([^"]{2,80})"|“([^”]{2,80})”', question)]
    runs, run = [], []
    for position, token in enumerate(re.findall(r"[A-Za-z0-9][\w'’.\-]*|&", question)):
        word = token.rstrip(".,")
        if position == 0 and word.lower() in _QUESTION_OPENERS:
            word = word.lower()
        if word[:1].isdigit() and run and run[-1].lower() in _NAME_CONNECTORS:
            runs.append(run)  # "released in 2003": the year starts a new run
            run = [word]
        elif word[:1].isupper() or word[:1].isdigit():  # "Apollo 11", "2003 Cricket World Cup"
            run.append(word)
        elif run and word.lower() in _NAME_CONNECTORS:
            run.append(word)
        elif run:
            runs.append(run)
            run = []
    runs.append(run)
    for run in runs:
        while run and run[-1].lower() in _NAME_CONNECTORS:
            run = run[:-1]
        if len(run) < 2:
            continue
        name = " ".join(run)
        found.append(name)
        parts = name.split(" and ")
        if len(parts) > 1 and all(len(part.split()) >= 2 for part in parts):
            found += parts
    names = {}
    for name in found:
        name = re.sub(r"(?:'s|’s)$", "", name.strip()).strip(" ,.")
        if len(name) >= 2 and not name.replace(" ", "").isdigit():
            names.setdefault(name.lower(), name)
    return list(names.values())


def add_title_pages(pages, toolset, question, answer, limit=MAX_ADDED_PAGES):
    """Add up to `limit` pages whose exact title is the answer or a name in the question."""
    find_page = getattr(toolset, "find_page", None)
    if find_page is None:
        return pages, []
    have = {str(title).lower() for title, _ in pages}
    added = []
    for name in title_candidates(question, answer):
        if len(added) >= limit:
            break
        page = find_page(name)
        if page and page["sentences"] and page["title"].lower() not in have:
            have.add(page["title"].lower())
            added.append((page["title"], page["sentences"]))
    return pages + added, [title for title, _ in added]


def add_citation_step(state, llm, toolset):
    """Give a finished run its supporting facts, with one more model call where needed.

    The system's own citations stand, and no call is made, when they name exactly two pages.
    Otherwise the step chooses among the pages whose sentences the system was shown, in the
    order it first saw them, each with its full intro from toolset.page_sentences(title),
    plus up to MAX_ADDED_PAGES pages named exactly by the answer or the question (when the
    toolset can find pages by title). Those sentences join observed_supporting_facts, since
    this call shows them. The system's own citations move to state["agent_supporting_facts"];
    the step's choice becomes predicted_supporting_facts unless it returns nothing usable, in
    which case the system's own citations stand. Skipped when there is no answer or the
    toolset cannot return full pages (live Wikipedia).
    """
    answer = state.get("final_answer")
    own = list(state.get("predicted_supporting_facts") or [])
    if len({title for title, _ in own}) == 2 or not answer:
        return state
    if getattr(toolset, "page_sentences", None) is None:
        return state
    pages, added = add_title_pages(shown_pages(state, toolset), toolset, state["question"], answer)
    if not pages:
        return state

    citation = cite_supporting_facts(state["question"], answer, pages, llm)
    citation["added_pages"] = added
    observed = list(state.get("observed_supporting_facts") or [])
    state["observed_supporting_facts"] = observed + [
        fact for fact in citation.pop("shown_facts") if fact not in observed
    ]
    state["agent_supporting_facts"] = own
    state["citation"] = citation
    if citation["supporting_facts"]:
        state["predicted_supporting_facts"] = citation["supporting_facts"]
    return state
