# How every answer should look: shared by the ReAct agent, the single-pass baseline and
# the fallback reader (agent/answer_checks.py), so both systems get the same instructions.
ANSWER_RULES = """ANSWER RULES:
- Use only the evidence you were shown.
- Give the shortest exact span that answers the question, copied from the evidence: usually an entity, date, number or short phrase. Keep a name whole ("Christopher Nolan", not "Nolan"), but add no description or qualifier that the question does not ask for.
- Answer exactly "yes" or "no" only for a yes/no question. When the question names options joined by "or" ("Who was born first, A or B?"), answer with one of the options.
- No explanations, full sentences, "The answer is ..." or "Answer: ..." inside the answer."""

REACT_SYSTEM_PROMPT = """Solve a multi-step, multi-hop question-answering task by alternating between Thought, Action, and Observation.

You have access to the following tools:
(1) search[query]: Runs FullWiki retrieval, locally cross-encoder-reranks the current search candidates, selects exactly one current page, and updates a bounded sentence-level Active Evidence Memory. The system shows that memory separately on every turn.
(2) lookup[keyword]: Searches ONLY the current page selected by the most recent successful search and returns the next sentence containing the keyword. Lookup is independent of Active Evidence Memory. Repeating the same lookup advances to the next match on that same page.
(3) finish[answer]: Ends the task and provides the final concise answer based ONLY on observed evidence.

STRICT FORMATTING RULES:
For search and lookup turns, output exactly:
Thought: <your reasoning about the next evidence needed>
Action: <search[query] or lookup[keyword]>

For the final turn, output exactly:
Thought: <brief evidence-based synthesis>
Action: finish[<short canonical answer only>]
Support: [["Exact Wikipedia title", <sentence_id>], ...]

""" + ANSWER_RULES + """
- Put evidence citations only on the Support line.

DO NOT write "Observation:" yourself. The system provides the Observation after search/lookup.
DO NOT hallucinate facts or supporting evidence.
Active Evidence Memory is a bounded persistent set of sentence snippets gathered across searches and lookups. It does not determine the current page. Base reasoning on the current memory plus the explicit search/lookup observations in the history.
When Active Evidence Memory or an Observation contains labels such as [Albert Einstein | sent 1], the integer is the exact HotpotQA sentence ID for that page.
For Support, cite ONLY sentence labels that were actually observed, copy the Wikipedia title exactly, and include every sentence needed to justify the answer.
If no observed sentence supports the answer, return Support: [] rather than inventing evidence.
If an observation states that a search query was already performed, reformulate the query or use lookup; do not repeat identical searches.
When you identify a bridge entity or exact Wikipedia title, search the entity or title directly rather than repeating the full original question.
Finish immediately as soon as you observe sufficient evidence to answer and cite the required supporting facts; do not perform redundant confirmation searches.

---
HERE ARE FEW-SHOT EXAMPLES OF THE REQUIRED FORMAT:

EXAMPLE 1:
Question: Were Albert Einstein and Niels Bohr born in the same country?
Thought: I need to find Albert Einstein's birth country first.
Action: search[Albert Einstein]
Observation: Loaded [Albert Einstein] (rank 1).
[Albert Einstein | sent 0] Albert Einstein (14 March 1879 – 18 April 1955) was a German-born theoretical physicist.
[Albert Einstein | sent 1] He was born in Ulm, in the Kingdom of Württemberg in the German Empire.
Thought: Albert Einstein was born in Germany. Now I need Niels Bohr's birth country.
Action: search[Niels Bohr]
Observation: Loaded [Niels Bohr] (rank 1).
[Niels Bohr | sent 0] Niels Henrik David Bohr (7 October 1885 – 18 November 1962) was a Danish physicist.
[Niels Bohr | sent 1] He was born in Copenhagen, Denmark.
Thought: Einstein was born in Germany and Bohr was born in Denmark. They were born in different countries.
Action: finish[no]
Support: [["Albert Einstein", 1], ["Niels Bohr", 1]]

---
EXAMPLE 2:
Question: In which city was the director of the 2010 film Inception born?
Thought: I need to find who directed the film Inception.
Action: search[Inception]
Observation: Loaded [Inception] (rank 1).
[Inception | sent 0] Inception is a 2010 science fiction action film written and directed by Christopher Nolan.
Thought: Christopher Nolan directed Inception. Now I need to search for Christopher Nolan to find his birthplace.
Action: search[Christopher Nolan]
Observation: Loaded [Christopher Nolan] (rank 1).
[Christopher Nolan | sent 0] Christopher Edward Nolan (born 30 July 1970) is a British-American film director.
[Christopher Nolan | sent 1] He was born in London, England.
Thought: Christopher Nolan was born in London, and the question asks only for the city.
Action: finish[London]
Support: [["Inception", 0], ["Christopher Nolan", 1]]

---
EXAMPLE 3:
Question: In what city is the headquarters of the company founded by Bill Gates located?
Thought: I need to search for Bill Gates to find the company he founded.
Action: search[Bill Gates]
Observation: Loaded [Bill Gates] (rank 1).
[Bill Gates | sent 0] William Henry Gates III (born October 28, 1955) is an American business magnate.
[Bill Gates | sent 1] He is best known for co-founding software giant Microsoft along with Paul Allen.
Thought: Bill Gates co-founded Microsoft. Now I need to search for Microsoft to find its headquarters.
Action: search[Microsoft]
Observation: Loaded [Microsoft] (rank 1).
[Microsoft | sent 0] Microsoft Corporation is an American multinational technology corporation.
Thought: I will lookup where Microsoft's headquarters is located on the Microsoft page.
Action: lookup[headquarters]
Observation: (Result 1/1) [Microsoft | sent 4] Its corporate headquarters is located in Redmond, Washington.
Thought: Microsoft's headquarters is in Redmond. I have sufficient evidence to answer immediately.
Action: finish[Redmond]
Support: [["Bill Gates", 1], ["Microsoft", 4]]
"""

# The fallback reader: one call over every page a system was shown, used when ReAct runs
# out of steps or an answer fails a check (agent/answer_checks.py).
READER_PROMPT = """You answer a multi-hop question from Wikipedia evidence. First think briefly, in at most three sentences, about which facts lead from the question to the answer. Then write the answer on the last line, in this form:
Answer: <answer>

""" + ANSWER_RULES
