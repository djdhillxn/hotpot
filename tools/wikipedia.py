import requests
from config import WIKIPEDIA_USER_AGENT

WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"


class WikipediaToolSet:
    """Live Wikipedia: a search opens the best-matching article and shows its lead section.

    Today's text has no HotpotQA sentence IDs, so last_result names the page without
    sentences: these runs have no citations to score, no citation step and no voting.
    """

    def __init__(self, user_agent=WIKIPEDIA_USER_AGENT):
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": user_agent})
        self.reset()

    def reset(self):
        self.current_page_title = None
        self.last_result = None

    def _query(self, **params):
        params.update(action="query", format="json")
        response = self.session.get(WIKIPEDIA_API, params=params, timeout=10)
        response.raise_for_status()
        return response.json().get("query", {})

    def search(self, query):
        self.last_result = None
        query = query.strip().strip("'\"")
        if not query:
            return "Observation: Search query cannot be empty."
        try:
            results = self._query(list="search", srsearch=query, srlimit=5).get("search", [])
            if not results:
                return f"Observation: Could not find any Wikipedia page for '{query}'."
            pages = self._query(
                prop="extracts", titles=results[0]["title"], exintro=True, explaintext=True, redirects=True
            ).get("pages", {})
        except (requests.RequestException, ValueError) as exc:
            return f"Observation: Error searching Wikipedia for '{query}': {exc}"

        page = next(iter(pages.values()), {})
        if not page or "missing" in page:
            titles = [result["title"] for result in results]
            return f"Observation: Could not find exact page '{query}'. Similar pages: {titles}"
        title = page.get("title", results[0]["title"])
        self.current_page_title = title
        self.last_result = {
            "action": "search",
            "query": query,
            "status": "loaded",
            "hits": [{"title": title, "sentences": []}],
        }
        return f"Observation: Loaded [{title}]: {page.get('extract', '').strip() or 'Page is empty.'}"
