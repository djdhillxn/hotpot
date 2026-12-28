"""Voting reader: sampled answers vote on the evidence, then on the answer.

`voting: true` switches it on, for either system, in place of the fallback reader, the
answer checks and the citation step. It follows SVote-2S (Findings of EMNLP 2026,
https://aclanthology.org/2026.findings-emnlp.1741/), which took this model from 48.9 to
56.5 Answer EM on HotpotQA questions that come with ten given paragraphs:

1. A few samples read every page the system was shown, each in its own page order. Each one
   reasons, cites the sentences that prove its answer, and answers. A page's score is the
   sum, over the samples that cite it, of the share of samples with the same answer.
2. More samples read only the two to four best pages.
3. The answer that most samples of both rounds gave wins. Its citations are the sentences
   cited most by the samples that gave it, on two pages.

Simpler than the paper: fewer samples in the first round, votes for pages instead of
sentences, one vote per sample, and no extra calls that ask the model how sure it is.
"""

import random
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from agent.answer_checks import _KIND_HINTS, answer_problem, drop_title_disambiguator, question_kind
from agent.citation import add_title_pages, number_sentences, shown_pages
from agent.parser import _canonical_answer_text, parse_llm_usage
from agent.prompt import ANSWER_RULES
from eval.metrics import normalize_answer

TEMPERATURE, TOP_P = 0.7, 0.95  # the paper's
MAX_TOKENS = 384
THIRD_PAGE_SHARE = 0.3  # a third or fourth page needs this share of the best page's score

VOTE_PROMPT = """You answer a multi-hop question from the numbered sentences of Wikipedia pages, and cite the sentences that prove the answer. Most of the pages do not matter for the question.

Reply with exactly these three fields, in this order, and nothing else:
<reason>At most five short sentences that lead from the question to the answer, each with the number of the sentence it uses, such as [3].</reason>
<support>Only the numbers of the sentences that prove the answer, such as [3], [8].</support>
<answer>Only the answer.</answer>

SUPPORT RULES:
- Cite exactly two different pages. For a bridge question, one page links the question to an intermediate entity, and that entity's own page gives the fact that answers it. For a comparison question, use one page for each of the two things compared.
- On each page, cite the one sentence that states the needed fact. Add a second sentence from the same page only when the fact is split across two sentences.

""" + ANSWER_RULES + """
- Always give your best answer, even when the pages do not settle the question.

Example (bridge question)
Question: The Eiffel Tower is named after an engineer who contributed to building which monument in New York?
Page: Champ de Mars
[1] The Champ de Mars is a large public green space in Paris, France.
Page: Gustave Eiffel
[2] Gustave Eiffel was a French civil engineer.
[3] He is best known for the Eiffel Tower and for his contribution to building the Statue of Liberty in New York.
Page: Eiffel Tower
[4] The Eiffel Tower is a wrought-iron lattice tower in Paris, named after the engineer Gustave Eiffel, whose company designed and built it.
[5] It was built for the 1889 World's Fair.
<reason>The Eiffel Tower is named after the engineer Gustave Eiffel [4]. Eiffel contributed to building the Statue of Liberty in New York [3].</reason>
<support>[4], [3]</support>
<answer>Statue of Liberty</answer>

Example (comparison question)
Question: Which magazine was founded first, Rolling Stone or Mother Jones?
Page: Mother Jones (magazine)
[1] Mother Jones is an American progressive magazine founded in 1976 that focuses on news, commentary and investigative reporting.
Page: Jann Wenner
[2] Jann Simon Wenner is an American magazine publisher who co-founded Rolling Stone.
Page: Rolling Stone
[3] Rolling Stone is an American monthly magazine founded in San Francisco in 1967 by Jann Wenner and Ralph J. Gleason.
[4] It was first known for its coverage of rock music and for political reporting by Hunter S. Thompson.
<reason>Rolling Stone was founded in 1967 [3]. Mother Jones was founded in 1976 [1]. 1967 comes before 1976.</reason>
<support>[3], [1]</support>
<answer>Rolling Stone</answer>"""


def parse_sample(text, numbered):
    """A sample's answer and the [title, sent_id] facts it cites; unknown numbers are ignored."""
    def field(name):  # up to the next tag, so a missing closing tag does no harm
        match = re.search(rf"<{name}>([^<]*)", text or "", re.IGNORECASE)
        return match.group(1).strip() if match else ""

    cited = dict.fromkeys(int(number) for number in re.findall(r"\d+", field("support")))
    return _canonical_answer_text(field("answer")), [numbered[n] for n in cited if n in numbered]


def read_pages(question, pages, llm, seeds, shuffle):
    """One sampled reading of the pages per seed, all at once."""
    titles = [title for title, _ in pages]

    def read(seed):
        order = list(pages)
        if shuffle:
            random.Random(f"{question}|{seed}").shuffle(order)
        text, numbered = number_sentences(order)
        request = (
            f"Question: {question}\n{text}\n\nQuestion: {question}\n{_KIND_HINTS[question_kind(question)]}\n"
            "Reply with <reason>, <support> and <answer>."
        )
        started = time.perf_counter()
        response = llm.bind(seed=seed, max_tokens=MAX_TOKENS).invoke([("system", VOTE_PROMPT), ("human", request)])
        latency = time.perf_counter() - started
        raw = response.content if hasattr(response, "content") else str(response)
        answer, facts = parse_sample(raw, numbered)
        return {
            "seed": seed,
            "pages": len(pages),
            "answer": drop_title_disambiguator(answer, titles),
            "supporting_facts": facts,
            "raw_model_output": raw,
            "llm_latency_seconds": round(latency, 6),
            "llm_usage": parse_llm_usage(response),
        }

    with ThreadPoolExecutor(max_workers=len(seeds)) as pool:
        return list(pool.map(read, seeds))


def _key(sample):
    return normalize_answer(sample["answer"])  # answers are compared as the official evaluator does


def _cited_pages(sample):
    return dict.fromkeys(title for title, _ in sample["supporting_facts"])


def usable_samples(question, samples):
    """The samples with an answer of the right type (yes/no or not), or else with any answer."""
    answered = [sample for sample in samples if _key(sample)]
    return [s for s in answered if answer_problem(question, s["answer"]) is None] or answered


def best_pages(pages, samples):
    """The two pages with the highest scores, and up to two more that score close enough.
    Pages with equal scores keep the order in which the system first saw them."""
    votes = Counter(map(_key, samples))
    scores = Counter()
    for sample in samples:
        for title in _cited_pages(sample):
            scores[title] += votes[_key(sample)] / len(samples)
    ranked = sorted(pages, key=lambda page: -scores[page[0]])
    cutoff = THIRD_PAGE_SHARE * scores[ranked[0][0]]
    return ranked[:2] + [page for page in ranked[2:4] if 0 < cutoff <= scores[page[0]]]


def majority(samples, own_answer):
    """The answer most samples gave and the facts they cite for it. The system's own answer
    wins a tie it is part of; otherwise the answer sampled first does."""
    votes = Counter(map(_key, samples))
    tied = [key for key, count in votes.items() if count == max(votes.values())]
    own = normalize_answer(own_answer)
    winner = own if own in tied else tied[0]
    behind = [sample for sample in samples if _key(sample) == winner]
    answer = Counter(sample["answer"] for sample in behind).most_common(1)[0][0]

    facts = []
    page_votes = Counter(title for sample in behind for title in _cited_pages(sample))
    for title, count in page_votes.most_common(2):  # HotpotQA evidence is always on two pages
        sentences = Counter(i for sample in behind for page, i in sample["supporting_facts"] if page == title)
        top = sentences.most_common(1)[0][0]
        facts += [[title, i] for i in sorted(sentences) if i == top or 2 * sentences[i] >= count]
    return answer, facts


def vote_on_answer(state, toolset, llm, samples, final_samples, shuffle=True):
    """Replace a finished run's answer and supporting facts with the vote's.

    The samples read the pages the system was shown plus those the citation step would add
    (exact title matches). The system's own output moves to state["agent_answer"] and
    state["agent_supporting_facts"]; state["vote"] keeps every sample, so that other ways of
    counting can be tried on a saved run. Returns False, with the state untouched, when there
    is no full page to read (live Wikipedia, or a search that found nothing).
    """
    question = state["question"]
    own_answer = state.get("final_answer") or ""
    own_facts = list(state.get("predicted_supporting_facts") or [])
    pages, added = add_title_pages(shown_pages(state, toolset), toolset, question, own_answer)
    if not pages:
        return False

    first = read_pages(question, pages, llm, range(samples), shuffle)
    kept = best_pages(pages, usable_samples(question, first))
    final = read_pages(question, kept, llm, range(samples, samples + final_samples), shuffle)
    voters = usable_samples(question, first + final)
    answer, facts = majority(voters, own_answer) if voters else (own_answer, [])

    observed = state["observed_supporting_facts"]
    read = [[title, i] for title, sentences in pages for i, text in enumerate(sentences) if str(text).strip()]
    state["observed_supporting_facts"] = observed + [fact for fact in read if fact not in observed]
    state["agent_answer"], state["agent_supporting_facts"] = own_answer, own_facts
    state["final_answer"] = answer
    state["predicted_supporting_facts"] = facts or own_facts
    state["vote"] = {
        "added_pages": added,
        "kept_pages": [title for title, _ in kept],
        "samples": first + final,
    }
    return True
