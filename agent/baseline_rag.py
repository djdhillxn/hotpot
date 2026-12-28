import time

from agent.answer_checks import check_answer
from agent.citation import add_citation_step, split_citations
from agent.parser import parse_baseline_output, parse_llm_usage
from agent.prompt import ANSWER_RULES
from agent.state import create_initial_state
from tools.wikipedia import WikipediaToolSet

SINGLE_PASS_RAG_PROMPT = """Answer the following HotpotQA question using ONLY the provided retrieved context.
The context contains sentence labels such as [Wikipedia Title | sent 2]; these labels identify exact HotpotQA sentence IDs.

Return EXACTLY one JSON object and no other text:
{{"answer": "<short canonical answer only>", "supporting_facts": [["Exact Wikipedia title", <sentence_id>], ...]}}

""" + ANSWER_RULES + """

SUPPORT RULES:
- Cite ONLY sentence labels that appear in the provided context and are needed to justify the answer.
- Convert a rendered label like [Radiohead | sent 1] to the JSON pair ["Radiohead", 1].
- The title field must contain only the Wikipedia title; NEVER include "| sent N" in the title string.
- If the context provides no supporting evidence, return an empty list rather than inventing evidence.

Example:
Context label: [Radiohead | sent 1]
Correct citation: ["Radiohead", 1]
Incorrect citation: ["Radiohead | sent 1", 1]

Context:
{context}

Question: {question}
"""


def run_single_pass_rag(question, llm, toolset=None, cite=False, checks=False, vote=None):
    """Execute the one-retrieval, one-generation RAG baseline.

    As for ReAct, vote is the voting reader; without it, checks=True runs the answer checks
    and cite=True then runs the citation step.
    """
    if toolset is None:
        toolset = WikipediaToolSet()
    elif hasattr(toolset, "reset"):
        toolset.reset()

    retrieval_started = time.perf_counter()
    obs = toolset.search(question)
    retrieval_latency = time.perf_counter() - retrieval_started
    retrieval = getattr(toolset, "last_result", None)
    hits = retrieval["hits"] if retrieval else []
    visited_pages = [hit["title"] for hit in hits]
    observed_supporting_facts = [
        [hit["title"], sentence["sent_id"]] for hit in hits for sentence in hit["sentences"]
    ]

    prompt = SINGLE_PASS_RAG_PROMPT.format(context=obs, question=question)
    generation_started = time.perf_counter()
    response = llm.invoke(prompt)
    generation_latency = time.perf_counter() - generation_started
    response_text = response.content if hasattr(response, "content") else str(response)
    answer, parsed_supporting_facts = parse_baseline_output(response_text)
    supporting_facts, invalid_supporting_facts = split_citations(
        parsed_supporting_facts, observed_supporting_facts
    )

    state = create_initial_state(question)
    state["final_answer"] = answer
    state["predicted_supporting_facts"] = supporting_facts
    state["observed_supporting_facts"] = observed_supporting_facts
    state["invalid_supporting_facts"] = invalid_supporting_facts
    state["step_count"] = 1
    state["visited_pages"] = visited_pages
    state["steps"] = [
        {
            "step": 1,
            "thought": "Single-pass direct prompt generation using initial retrieved context.",
            "action": f"search[{question}]",
            "action_type": "search",
            "action_arg": question,
            "supporting_facts": supporting_facts,
            "invalid_supporting_facts": invalid_supporting_facts,
            "raw_model_output": response_text,
            "tool_latency_seconds": round(retrieval_latency, 6),
            "llm_latency_seconds": round(generation_latency, 6),
            "llm_usage": parse_llm_usage(response),
            "observation": obs,
            "retrieval": retrieval,
        }
    ]
    state["evidence_graph"] = [
        {"source": "Question", "target": page, "label": "Single-pass retrieval"}
        for page in visited_pages
    ] or [{"source": "Question", "target": "Context", "label": "Single-pass retrieval"}]

    if vote is not None and vote(state, toolset):
        return state
    if checks:
        state = check_answer(state, llm, toolset)
    if cite:
        state = add_citation_step(state, llm, toolset)
    return state
