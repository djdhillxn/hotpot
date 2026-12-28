import hashlib

import requests
from config import HOTPOT_DATA_URLS

SAMPLE_HOTPOT_QUESTIONS = [
    {
        "id": "sample_1",
        "question": "Were Scott Derrickson and Ed Wood born in the same state?",
        "answer": "no",
        "type": "comparison",
        "level": "medium",
        "supporting_facts": [["Scott Derrickson", 0], ["Ed Wood", 0]],
        "context": [
            {
                "title": "Scott Derrickson",
                "sentences": [
                    "Scott Derrickson (born July 16, 1966) is an American filmmaker.",
                    "He was born in Denver, Colorado."
                ]
            },
            {
                "title": "Ed Wood",
                "sentences": [
                    "Edward Davis Wood Jr. (October 10, 1924 – December 10, 1978) was an American filmmaker.",
                    "He was born in Poughkeepsie, New York."
                ]
            }
        ]
    },
    {
        "id": "sample_2",
        "question": "What is the birth date of the lead singer of Radiohead?",
        "answer": "7 October 1968",
        "type": "bridge",
        "level": "medium",
        "supporting_facts": [["Radiohead", 0], ["Thom Yorke", 0]],
        "context": [
            {
                "title": "Radiohead",
                "sentences": [
                    "Radiohead are an English rock band formed in Abingdon, Oxfordshire, in 1985.",
                    "The band consists of Thom Yorke (lead vocals, guitar), Jonny Greenwood, Colin Greenwood, Ed O'Brien, and Philip Selway."
                ]
            },
            {
                "title": "Thom Yorke",
                "sentences": [
                    "Thomas Edward Yorke (born 7 October 1968) is an English musician and main vocalist of the alternative rock band Radiohead."
                ]
            }
        ]
    },
    {
        "id": "sample_3",
        "question": "Which film directed by Christopher Nolan features the song 'Non, je ne regrette rien'?",
        "answer": "Inception",
        "type": "bridge",
        "level": "medium",
        "supporting_facts": [["Inception", 0], ["Non, je ne regrette rien", 0]],
        "context": [
            {
                "title": "Inception",
                "sentences": [
                    "Inception is a 2010 science fiction action film written and directed by Christopher Nolan.",
                    "The film stars Leonardo DiCaprio as a professional thief who steals information by infiltrating the subconscious of his targets.",
                    "The song 'Non, je ne regrette rien' by Édith Piaf plays a crucial role as a countdown signal for kicks throughout the film."
                ]
            },
            {
                "title": "Non, je ne regrette rien",
                "sentences": [
                    "Non, je ne regrette rien (meaning 'No, I regret nothing') is a French song composed by Charles Dumont.",
                    "It was recorded by Édith Piaf in 1960 and prominently featured in the 2010 movie Inception directed by Christopher Nolan."
                ]
            }
        ]
    },
    {
        "id": "sample_4",
        "question": "Are the directors of 'Avatar' and 'Titanic' the same person?",
        "answer": "yes",
        "type": "comparison",
        "level": "easy",
        "supporting_facts": [["Avatar (2009 film)", 0], ["Titanic (1997 film)", 0]],
        "context": [
            {
                "title": "Avatar (2009 film)",
                "sentences": [
                    "Avatar is a 2009 American epic science fiction film directed, written, produced, and co-edited by James Cameron."
                ]
            },
            {
                "title": "Titanic (1997 film)",
                "sentences": [
                    "Titanic is a 1997 American epic romance and disaster film directed, written, produced, and co-edited by James Cameron."
                ]
            }
        ]
    }
]


def normalize_hf_item(item, idx):
    raw_sp = item.get("supporting_facts", {})
    supporting_facts = []
    if isinstance(raw_sp, dict) and "title" in raw_sp and "sent_id" in raw_sp:
        supporting_facts = [[t, s] for t, s in zip(raw_sp["title"], raw_sp["sent_id"])]
    elif isinstance(raw_sp, list):
        supporting_facts = raw_sp

    gold_titles = list(set([fact[0] for fact in supporting_facts if isinstance(fact, (list, tuple)) and len(fact) > 0]))

    raw_context = item.get("context", {})
    formatted_context = []
    if isinstance(raw_context, dict) and "title" in raw_context and "sentences" in raw_context:
        for t, s in zip(raw_context["title"], raw_context["sentences"]):
            formatted_context.append({"title": t, "sentences": s})
    elif isinstance(raw_context, list):
        for entry in raw_context:
            if isinstance(entry, dict):
                formatted_context.append(entry)
            elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
                formatted_context.append({"title": entry[0], "sentences": entry[1]})

    return {
        "id": item.get("id") or item.get("_id") or f"hf_{idx}",
        "question": item.get("question", ""),
        "answer": item.get("answer", ""),
        "type": item.get("type", "unknown"),
        "level": item.get("level", "unknown"),
        "supporting_facts": supporting_facts,
        "gold_titles": gold_titles,
        "context": formatted_context,
    }


def training_sample_order(ids, levels):
    """Row numbers of the training questions used to compare variants, in a fixed order.

    Only "hard" questions, the level of every dev and test question, sorted by the MD5 of
    their id. That needs no seed, gives the same questions from either source, and makes a
    smaller sample the start of a larger one.
    """
    hard = [row for row, level in enumerate(levels) if level == "hard"]
    return sorted(hard, key=lambda row: hashlib.md5(ids[row].encode("utf-8")).hexdigest())


def load_hotpot_dataset(num_samples=None, source="sample", split="validation"):
    """Load HotpotQA FullWiki questions.

    source="sample" returns the built-in smoke-test questions. "huggingface" and
    "official_json" load the requested split, from HuggingFace first and then the
    official JSON file. If neither works this raises instead of quietly evaluating
    the sample questions. The test split has no answers or supporting facts; the train
    split holds only its hard questions, in training_sample_order().
    """
    if source == "sample":
        return list(SAMPLE_HOTPOT_QUESTIONS[:num_samples] if num_samples else SAMPLE_HOTPOT_QUESTIONS)
    if source not in {"huggingface", "official_json"}:
        raise ValueError(f"Unknown dataset source: {source!r}")
    if split not in HOTPOT_DATA_URLS:
        raise ValueError(f"Unknown HotpotQA split {split!r}; expected one of {sorted(HOTPOT_DATA_URLS)}")

    errors = []
    try:
        print(f"Loading the HotpotQA FullWiki {split} split via HuggingFace ('hotpotqa/hotpot_qa')...")
        from datasets import load_dataset
        dataset = load_dataset("hotpotqa/hotpot_qa", "fullwiki", split=split)
        if split == "train":
            dataset = dataset.select(training_sample_order(dataset["id"][:], dataset["level"][:]))
        samples = []
        for i, item in enumerate(dataset):
            if num_samples and i >= num_samples:
                break
            samples.append(normalize_hf_item(item, i))
        print(f"Loaded {len(samples)} questions from HuggingFace.")
        return samples
    except Exception as exc:
        errors.append(f"HuggingFace: {exc}")
        print(f"Notice: HuggingFace load failed ({exc}). Trying the official JSON file...")

    url = HOTPOT_DATA_URLS[split]
    try:
        print(f"Downloading the official HotpotQA {split} file from {url}...")
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        if split == "train":
            order = training_sample_order([row["_id"] for row in data], [row["level"] for row in data])
            data = [data[row] for row in order]
        if num_samples:
            data = data[:num_samples]
        print(f"Loaded {len(data)} questions from the official HotpotQA JSON.")
        return [normalize_hf_item(item, i) for i, item in enumerate(data)]
    except Exception as exc:
        errors.append(f"{url}: {exc}")

    raise RuntimeError(f"Could not load the HotpotQA {split} split. " + " | ".join(errors))
