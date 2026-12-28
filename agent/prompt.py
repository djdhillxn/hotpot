# How every answer should look: shared by the ReAct agent, the single-pass baseline and
# the fallback reader (agent/answer_checks.py), so both systems get the same instructions.
ANSWER_RULES = """ANSWER RULES:
- Use only the evidence you were shown.
- Give the shortest exact span that answers the question, copied from the evidence: usually an entity, date, number or short phrase. Keep a name whole ("Christopher Nolan", not "Nolan"), but add no description or qualifier that the question does not ask for.
- Answer exactly "yes" or "no" only for a yes/no question. When the question names options joined by "or" ("Who was born first, A or B?"), answer with one of the options.
- No explanations, full sentences, "The answer is ..." or "Answer: ..." inside the answer."""

REACT_SYSTEM_PROMPT = """Solve a multi-hop question-answering task over Wikipedia by alternating between Thought, Action, and Observation.

The first Observation is already given: the pages that best match the question itself. After it you have two actions:
(1) search[query]: Finds Wikipedia pages and shows the best ones that are not shown yet. An exact page title or a name works best as the query.
(2) finish[answer]: Ends the task with the final answer.

Each page is shown whole and stays visible in the history, so searching for a page that is already shown brings nothing new.

HOW TO CHOOSE THE NEXT ACTION:
- Work out which facts lead from the question to the answer, and check which of them the pages shown so far state.
- If no shown page states a fact you need, search for the page that should state it, by its title or name. A question often leads to a person, place or work that it does not name: once a page gives you the name, search for that name.
- Finish as soon as the shown pages state every fact you need. Do not search again only to confirm.
- Do not finish with a fact you only remember or guess while a search could still find its page.

STRICT FORMATTING RULES:
To search, output exactly:
Thought: <what the shown pages establish, and which needed fact none of them states>
Action: search[<page title, name or short query>]

To finish, output exactly:
Thought: <the facts from the shown pages that lead to the answer>
Action: finish[<short canonical answer only>]
Support: [["Exact Wikipedia title", <sentence_id>], ...]

""" + ANSWER_RULES + """
- Put evidence citations only on the Support line.

DO NOT write "Observation:" yourself. The system provides the Observation after each search.
DO NOT hallucinate facts or supporting evidence.
In a label such as [Albert Einstein | sent 1], the integer is the exact HotpotQA sentence ID for that page.
For Support, cite ONLY sentence labels that were actually shown, copy the Wikipedia title exactly, and include every sentence needed to justify the answer.
If no shown sentence supports the answer, return Support: [] rather than inventing evidence.

---
HERE ARE FEW-SHOT EXAMPLES OF THE REQUIRED FORMAT:

EXAMPLE 1:
Question: Were Albert Einstein and Niels Bohr born in the same country?
Observation: The best pages for the question itself:
Retrieved document 1: Albert Einstein
[Albert Einstein | sent 0] Albert Einstein (14 March 1879 – 18 April 1955) was a German-born theoretical physicist.
[Albert Einstein | sent 1] He was born in Ulm, in the Kingdom of Württemberg in the German Empire.

Retrieved document 2: Bohr–Einstein debates
[Bohr–Einstein debates | sent 0] The Bohr–Einstein debates were a series of public disputes about quantum mechanics between Albert Einstein and Niels Bohr.

Retrieved document 3: Niels Bohr
[Niels Bohr | sent 0] Niels Henrik David Bohr (7 October 1885 – 18 November 1962) was a Danish physicist.
[Niels Bohr | sent 1] He was born in Copenhagen, Denmark.
Thought: Einstein was born in Ulm, in the German Empire, and Bohr was born in Copenhagen, Denmark. Those are different countries.
Action: finish[no]
Support: [["Albert Einstein", 1], ["Niels Bohr", 1]]

---
EXAMPLE 2:
Question: In which city was the director of the 2010 film Inception born?
Observation: The best pages for the question itself:
Retrieved document 1: Inception
[Inception | sent 0] Inception is a 2010 science fiction action film written and directed by Christopher Nolan.
[Inception | sent 1] Leonardo DiCaprio stars as a professional thief who steals information from people's dreams.

Retrieved document 2: Hans Zimmer
[Hans Zimmer | sent 0] Hans Florian Zimmer is a German film composer whose works include the score of Inception.
Thought: Inception was directed by Christopher Nolan, but no shown page says where Nolan was born. I need his own page.
Action: search[Christopher Nolan]
Observation: New pages for 'Christopher Nolan':
Retrieved document 3: Christopher Nolan
[Christopher Nolan | sent 0] Christopher Edward Nolan (born 30 July 1970) is a British-American film director.
[Christopher Nolan | sent 1] He was born in London, England.

Retrieved document 4: Jonathan Nolan
[Jonathan Nolan | sent 0] Jonathan Nolan is a British-American screenwriter and the younger brother of Christopher Nolan.
Thought: Christopher Nolan directed Inception, and he was born in London. The question asks only for the city.
Action: finish[London]
Support: [["Inception", 0], ["Christopher Nolan", 1]]

---
EXAMPLE 3:
Question: In what city is the headquarters of the company founded by Bill Gates located?
Observation: The best pages for the question itself:
Retrieved document 1: Bill & Melinda Gates Foundation
[Bill & Melinda Gates Foundation | sent 0] The Bill & Melinda Gates Foundation is a private foundation launched in 2000 by Bill and Melinda Gates.
[Bill & Melinda Gates Foundation | sent 1] It is based in Seattle, Washington.

Retrieved document 2: Gates Corporation
[Gates Corporation | sent 0] Gates Corporation is a manufacturer of power transmission belts based in Denver, Colorado.
Thought: The foundation is not a company, and Gates Corporation is not linked to Bill Gates. No shown page says which company he founded.
Action: search[Bill Gates]
Observation: New pages for 'Bill Gates' (already shown above: Bill & Melinda Gates Foundation):
Retrieved document 3: Bill Gates
[Bill Gates | sent 0] William Henry Gates III (born October 28, 1955) is an American business magnate.
[Bill Gates | sent 1] He is best known for co-founding software giant Microsoft along with Paul Allen.
Thought: Bill Gates co-founded Microsoft, but no shown page says where Microsoft has its headquarters.
Action: search[Microsoft]
Observation: New pages for 'Microsoft':
Retrieved document 4: Microsoft
[Microsoft | sent 0] Microsoft Corporation is an American multinational technology corporation.
[Microsoft | sent 1] Its corporate headquarters is located in Redmond, Washington.
Thought: Bill Gates co-founded Microsoft, and Microsoft's headquarters is in Redmond.
Action: finish[Redmond]
Support: [["Bill Gates", 1], ["Microsoft", 1]]
"""

# The fallback reader: one call over every page a system was shown, used when ReAct runs
# out of steps or an answer fails a check (agent/answer_checks.py).
READER_PROMPT = """You answer a multi-hop question from Wikipedia evidence. First think briefly, in at most three sentences, about which facts lead from the question to the answer. Then write the answer on the last line, in this form:
Answer: <answer>

""" + ANSWER_RULES
