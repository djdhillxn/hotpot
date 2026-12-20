"""Answer checks shared by both systems, and the fallback reader behind them.

The fallback reader is one model call over the full intro of every page a system was
shown, with brief reasoning before the answer. ReAct calls it when its step budget runs
out, backing off from the agent to a reader as the ReAct paper does (Yao et al., 2023).
The checks then run on every finished answer:

- Answer type. A question that starts like "Is/Was/Did ..." and names no options joined
  by "or" is a yes/no question. A yes/no question needs a yes/no answer, and any other
  question must not get one. On v1's dev runs these rules held for 97.4% and 99.8% of
  gold answers, and ReAct's 391 answers that broke them scored 2.8% EM. An answer that
  fails gets one fallback reader call.
- A copied page title loses its disambiguator: "Tea Moderna (magazine)" becomes
  "Tea Moderna".
"""

import html
import re
import time

from agent.citation import shown_pages
from agent.parser import _canonical_answer_text, parse_llm_usage
from agent.prompt import READER_PROMPT

READER_MAX_TOKENS = 256

_AUXILIARY_VERBS = frozenset(
    "is are was were am do does did can could has have had will would shall should may might must".split()
)
_DISAMBIGUATOR = re.compile(r"\s*\([^()]*\)\s*$")
_KIND_HINTS = {
    "yesno": "This is a yes/no question: answer yes or no.",
    "choice": 'If the question asks you to choose between options joined by "or", answer with the option you choose.',
    "open": "This is not a yes/no question, so do not answer yes or no.",
}


def question_kind(question):
    """'choice' if the question joins options with "or", 'yesno' if it starts with an
    auxiliary verb ("Is ...", "Did ..."), otherwise 'open'."""
    text = str(question or "").strip()
    if re.search(r"\bor\b", text, re.IGNORECASE):
        return "choice"
    first_word = re.match(r"[A-Za-z]+", text)
    if first_word and first_word.group(0).lower() in _AUXILIARY_VERBS:
        return "yesno"
    return "open"


def is_yes_no(answer):
    return re.sub(r"[^a-z]", "", str(answer or "").lower()) in {"yes", "no"}


def answer_problem(question, answer):
    """Why an answer fails the type check, or None if it passes."""
    if not str(answer or "").strip():
        return "no answer"
    kind = question_kind(question)
    if kind == "yesno" and not is_yes_no(answer):
        return "yes/no question without a yes/no answer"
    if kind != "yesno" and is_yes_no(answer):
        return "yes/no answer to a question that is not yes/no"
    return None


def render_pages(pages):
    """Pages as plain paragraphs for the reader, HTML entities decoded."""
    blocks = []
    for title, sentences in pages:
        text = " ".join(html.unescape(str(s)).strip() for s in sentences if str(s).strip())
        blocks.append(f"Page: {html.unescape(str(title))}\n{text}")
    return "\n\n".join(blocks)


def reader_evidence(state, toolset):
    """What the fallback reader reads: the full intro of every page the system was shown,
    or, when the toolset cannot return full pages (live Wikipedia), the observations."""
    pages = shown_pages(state, toolset)
    if pages:
        return render_pages(pages)
    parts = [state.get("active_evidence_context") or ""]
    parts += [step.get("observation") or "" for step in state.get("steps") or []]
    return "\n".join(part for part in parts if part.strip()) or "(No pages were found.)"


_ANSWER_LINE = re.compile(r"(?im)^[\s*#_>-]*(?:final\s+)?answer[\s*_]*:[\s*_]*(.+?)[\s*_]*$")


def parse_reader_output(text):
    """The answer on the reader's last 'Answer: ...' line (markdown bold allowed), else
    its last line that still has an answer after canonicalization."""
    matches = _ANSWER_LINE.findall(text or "")
    if matches:
        return _canonical_answer_text(matches[-1])
    for line in reversed((text or "").splitlines()):
        answer = _canonical_answer_text(line)
        if answer:
            return answer
    return ""


def reader_answer(question, evidence, llm):
    """One fallback reader call: brief reasoning, then the answer."""
    request = f"Evidence:\n{evidence}\n\nQuestion: {question}\n{_KIND_HINTS[question_kind(question)]}"
    started = time.perf_counter()
    response = llm.bind(max_tokens=READER_MAX_TOKENS).invoke([("system", READER_PROMPT), ("human", request)])
    latency = time.perf_counter() - started
    text = response.content if hasattr(response, "content") else str(response)
    return {
        "answer": parse_reader_output(text),
        "raw_model_output": text,
        "llm_latency_seconds": round(latency, 6),
        "llm_usage": parse_llm_usage(response),
    }


def drop_title_disambiguator(answer, titles):
    """'Tea Moderna (magazine)' -> 'Tea Moderna' when the answer copies a page title."""
    answer = str(answer or "").strip()
    if (
        _DISAMBIGUATOR.search(answer)
        and not _DISAMBIGUATOR.fullmatch(answer)
        and answer.lower() in {str(title).strip().lower() for title in titles}
    ):
        return _DISAMBIGUATOR.sub("", answer).strip()
    return answer


def check_answer(state, llm, toolset):
    """Run the answer checks on a finished run and record what they did.

    The answer before the checks moves to state["agent_answer"], so a run can score both;
    state["answer_check"] holds the problem found (if any), the fallback reader's call,
    and the disambiguator dropped (if any). A run whose answer already came from the
    fallback reader gets no second reader call.
    """
    question = state["question"]
    answer = str(state.get("final_answer") or "").strip()
    check = {"problem": answer_problem(question, answer)}
    if check["problem"] and not state.get("answered_by_reader"):
        reply = reader_answer(question, reader_evidence(state, toolset), llm)
        check.update(reply)
        answer = reply["answer"] or answer
    titles = [fact[0] for fact in state.get("observed_supporting_facts") or []]
    titles += list(state.get("visited_pages") or [])
    cleaned = drop_title_disambiguator(answer, titles)
    if cleaned != answer:
        check["dropped_disambiguator"] = answer
        answer = cleaned
    state["agent_answer"] = state.get("final_answer") or ""
    state["final_answer"] = answer
    state["answer_check"] = check
    return state
