import threading
import time
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END

from agent.answer_checks import check_answer, reader_answer, reader_evidence
from agent.prompt import REACT_SYSTEM_PROMPT
from agent.citation import add_citation_step, split_citations
from agent.parser import parse_llm_usage, parse_react_output, parse_supporting_facts
from agent.state import create_initial_state
from tools.wikipedia import WikipediaToolSet
from config import MAX_AGENT_HOPS


_COMPILED_GRAPH_CACHE = {}
_GRAPH_CACHE_LOCK = threading.Lock()


def _get_response_text(response):
    return response.content if hasattr(response, "content") else str(response)


def _normalize_query(query):
    return " ".join(str(query).strip().strip("'\"").lower().split())


def _search(state, query):
    """Run one search and add the pages it showed to the run: pages visited, sentences that
    may be cited, and links of the evidence graph. Returns the step's observation fields."""
    toolset = state["toolset"]
    previous_page = getattr(toolset, "current_page_title", None)
    started = time.perf_counter()
    observation = toolset.search(query)
    step = {"observation": observation, "tool_latency_seconds": round(time.perf_counter() - started, 6)}
    retrieval = getattr(toolset, "last_result", None)
    if retrieval is None:
        return step
    step["retrieval"] = retrieval
    source = previous_page if previous_page in state["visited_pages"] else "Question"
    for hit in retrieval["hits"]:
        title = hit["title"]
        if title not in state["visited_pages"]:
            state["visited_pages"].append(title)
            state["evidence_graph"].append(
                {"source": source, "target": title, "label": f"Retrieved for '{query}'"}
            )
        for sentence in hit["sentences"]:
            fact = [title, sentence["sent_id"]]
            if fact not in state["observed_supporting_facts"]:
                state["observed_supporting_facts"].append(fact)
    return step


def create_react_agent_graph(llm, max_hops=MAX_AGENT_HOPS):
    # Bind stop sequence and max token generation constraints for Qwen / LLM inference
    bound_llm = llm.bind(stop=["\nObservation:", "Observation:"], max_tokens=150)

    def question_search_node(state):
        """Step 0: the question's own search. The agent starts from the pages the single-pass
        baseline answers from, so the two systems differ only in what it does next."""
        step = {
            "step": 0,
            "thought": "Every run starts with a search for the question itself.",
            "action": f"search[{state['question']}]",
            "action_type": "search",
            "action_arg": state["question"],
            **_search(state, state["question"]),
        }
        state["steps"].append(step)
        state["scratchpad"] = f"{step['observation']}\n"
        return state

    def agent_node(state):
        # The history only ever grows, so the inference server can reuse its cached prefix.
        # The question comes again after the pages, where the baseline's prompt has it too.
        messages = [
            SystemMessage(content=REACT_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Question: {state['question']}\n"
                    f"{state['scratchpad']}\n"
                    f"(The question again: {state['question']})\n"
                    "Thought: "
                )
            ),
        ]

        llm_started = time.perf_counter()
        response = bound_llm.invoke(messages)
        llm_latency = time.perf_counter() - llm_started
        raw_text = _get_response_text(response)

        # Prepend 'Thought: ' if LLM continued straight from the prompt prefix
        if not raw_text.startswith("Thought:") and not raw_text.startswith("Action:"):
            response_text = f"Thought: {raw_text}"
        else:
            response_text = raw_text

        thought, raw_action, action_type, action_arg = parse_react_output(response_text)
        parsed_supporting_facts = parse_supporting_facts(response_text) if action_type == "finish" else []
        supporting_facts, invalid_supporting_facts = split_citations(
            parsed_supporting_facts, state["observed_supporting_facts"]
        )
        state["current_action_type"] = action_type
        state["current_action_arg"] = action_arg
        state["steps"].append({
            "step": state["step_count"] + 1,
            "thought": thought,
            "action": raw_action,
            "action_type": action_type,
            "action_arg": action_arg,
            "supporting_facts": supporting_facts,
            "invalid_supporting_facts": invalid_supporting_facts,
            "raw_model_output": response_text,
            "llm_latency_seconds": round(llm_latency, 6),
            "llm_usage": parse_llm_usage(response),
            "observation": "",
        })
        if action_type == "finish":
            state["final_answer"] = action_arg
            state["predicted_supporting_facts"] = supporting_facts
            state["invalid_supporting_facts"] = invalid_supporting_facts
        return state

    def tool_node(state):
        step = state["steps"][-1]
        query = step["action_arg"]
        searched = {_normalize_query(s["action_arg"]) for s in state["steps"][:-1] if s["action_type"] == "search"}
        if step["action_type"] != "search":
            step["observation"] = (
                "Observation: Invalid action. Use Action: search[query] or Action: finish[answer]."
            )
        elif _normalize_query(query) in searched:  # no tool runs, so nothing is logged as retrieved
            step["observation"] = (
                f"Observation: You already searched for '{query}', and its pages are shown above. "
                "Search for something else, or finish with the answer the pages support best."
            )
        else:
            step.update(_search(state, query))
        state["scratchpad"] += f"Thought: {step['thought']}\nAction: {step['action']}\n{step['observation']}\n"
        state["step_count"] += 1
        return state

    # A run that uses up its step budget ends without an answer; run_react_agent then
    # hands it to the fallback reader.
    def route_after_agent(state):
        return "end" if state["current_action_type"] == "finish" else "tool"

    def route_after_tool(state):
        return "end" if state["step_count"] >= max_hops else "agent"

    workflow = StateGraph(dict)
    workflow.add_node("question_search", question_search_node)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tool", tool_node)

    workflow.set_entry_point("question_search")
    workflow.add_edge("question_search", "agent")
    workflow.add_conditional_edges("agent", route_after_agent, {"tool": "tool", "end": END})
    workflow.add_conditional_edges("tool", route_after_tool, {"agent": "agent", "end": END})

    return workflow.compile()


def get_compiled_react_agent_graph(llm, max_hops=MAX_AGENT_HOPS):
    key = (id(llm), int(max_hops))
    with _GRAPH_CACHE_LOCK:
        if key in _COMPILED_GRAPH_CACHE:
            return _COMPILED_GRAPH_CACHE[key]

    graph = create_react_agent_graph(llm, max_hops=max_hops)
    with _GRAPH_CACHE_LOCK:
        _COMPILED_GRAPH_CACHE[key] = graph
    return graph


def answer_with_reader(state, llm, toolset):
    """The run ended without an answer, usually because the step budget ran out: one
    fallback reader call answers from the pages read, recorded as a final finish step.
    The reader cites nothing, so such runs get their supporting facts from the citation
    step alone."""
    reply = reader_answer(state["question"], reader_evidence(state, toolset), llm)
    answer = reply["answer"]
    state["steps"].append({
        "step": len(state["steps"]),
        "thought": "The run ended without an answer; the fallback reader answers from the pages read.",
        "action": f"finish[{answer}]",
        "action_type": "finish",
        "action_arg": answer,
        "supporting_facts": [],
        "invalid_supporting_facts": [],
        "raw_model_output": reply["raw_model_output"],
        "llm_latency_seconds": reply["llm_latency_seconds"],
        "llm_usage": reply["llm_usage"],
        "observation": "",
    })
    state["final_answer"] = answer
    state["answered_by_reader"] = True
    return state


def run_react_agent(
    question, llm, toolset=None, max_hops=MAX_AGENT_HOPS, cite=False, checks=False, vote=None
):
    """Run the ReAct loop, then the steps that both systems share.

    vote(state, toolset), when given, is the voting reader (agent/vote.py) and replaces all
    of the following. Otherwise a run that ended without an answer goes to the fallback
    reader, checks=True runs the answer checks (agent/answer_checks.py), and cite=True the
    citation step (agent/citation.py).
    """
    if toolset is None:
        toolset = WikipediaToolSet()
    elif hasattr(toolset, "reset"):
        toolset.reset()

    graph = get_compiled_react_agent_graph(llm, max_hops=max_hops)
    initial_state = create_initial_state(question)
    initial_state["toolset"] = toolset
    final_state = graph.invoke(initial_state)
    if vote is not None and vote(final_state, toolset):
        return final_state
    if not str(final_state.get("final_answer") or "").strip():
        final_state = answer_with_reader(final_state, llm, toolset)
    if checks:
        final_state = check_answer(final_state, llm, toolset)
    if cite:
        final_state = add_citation_step(final_state, llm, toolset)
    return final_state
