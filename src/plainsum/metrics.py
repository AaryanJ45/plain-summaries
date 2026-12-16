"""Automatic scores for the proposal's five questions.

Q1  Close to what a journalist wrote?  ROUGE-1/2/Lsum against the journalist summary.
Q2  Easier to read?                    Flesch-Kincaid grade of the summary vs. the source.
Q3  Buzzwords explained?               Jargon detection (word rarity) + definition patterns.
Q4  Hype kept in check?                Booster vs. hedge rates, shifted against the source;
                                       optionally a trained sentence-certainty model.
Q5  Factually accurate?                NLI entailment of each summary sentence by the source
                                       (SummaC-ZS style) + a check that every number is in the source.

Everything here is automatic, so each score is a proxy. README.md lists what each misses.
"""
import re
from functools import lru_cache

import textstat
from wordfreq import zipf_frequency

DEFAULT_NLI_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
DEFAULT_CERTAINTY_MODEL = "pedropei/sentence-level-certainty"

# ---------------------------------------------------------------- text utils

_ABBREVIATIONS = re.compile(r"\b(e\.g|i\.e|et al|etc|vs|cf|Fig|Figs|Eq|Dr|Mr|Mrs|Ms|Prof|approx|No|U\.S)\.")
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")
_WORD = re.compile(r"[A-Za-z][A-Za-z0-9']*(?:-[A-Za-z0-9]+)*")


def split_sentences(text: str) -> list:
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text:
        return []
    protected = _ABBREVIATIONS.sub(lambda m: m.group(0).replace(".", "<DOT>"), text)
    return [s.replace("<DOT>", ".").strip() for s in _SENTENCE_BREAK.split(protected) if s.strip()]


def count_words(text: str) -> int:
    return len(_WORD.findall(text or ""))


# ------------------------------------------------- Q1: journalist similarity

@lru_cache(maxsize=1)
def _rouge_scorer():
    from rouge_score import rouge_scorer

    return rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeLsum"], use_stemmer=True)


def journalist_similarity(summary: str, reference: str) -> dict:
    # rougeLsum expects one sentence per line.
    scores = _rouge_scorer().score("\n".join(split_sentences(reference)), "\n".join(split_sentences(summary)))
    return {name: round(s.fmeasure * 100, 2) for name, s in scores.items()}


# ------------------------------------------------------------ Q2: readability

def readability(summary: str, source: str) -> dict:
    grade = textstat.flesch_kincaid_grade(summary)
    source_grade = textstat.flesch_kincaid_grade(source)
    return {
        "fk_grade": round(grade, 2),
        "source_fk_grade": round(source_grade, 2),
        "grade_drop": round(source_grade - grade, 2),
        "flesch_reading_ease": round(textstat.flesch_reading_ease(summary), 2),
    }


# ----------------------------------------------------------- Q3: buzzwords

# Words rarer than ~3 per million in general English (Zipf < 3.5) count as
# jargon. 3.5 catches field terms like "inference" and "transformer" while
# leaving everyday words like "battery" or "robust" alone.
JARGON_ZIPF = 3.5
COMMON_ACRONYMS = {
    "US", "USA", "UK", "EU", "UN", "AI", "TV", "PC", "CEO", "PHD", "DNA", "RNA", "NASA", "FBI",
    "COVID", "GPS", "ID", "OK", "PDF", "USB", "IT", "NHS", "WHO", "ACM", "IEEE", "MIT", "UCLA",
    "NYU", "CMU", "NSF", "NIH", "CDC", "FDA", "STEM", "CO2", "3D", "2D", "LED", "HIV", "IQ",
}

_DEFINED_AFTER = re.compile(
    # Appositives may follow a short noun phrase: "agentic AI, meaning ...".
    r"(?:(?:\s+[A-Za-z][\w-]*){0,2}?\s*\("                                 # term (plain words)
    r"|(?:\s+[A-Za-z][\w-]*){0,2}?,\s*(?:which|that|a|an|the|or|i\.e\.|meaning|known as|where|essentially)\b"
    r"|\s*[—–:]|\s+-\s"                                                  # term -- an explanation
    r"|\s+(?:is|are|was|were)\s+(?:a|an|the|when|how|what|basically|essentially)\b"
    r"|\s+(?:refers?\s+to|means?|describes?|stands?\s+for)\b)",
    re.IGNORECASE,
)
_DEFINED_BEFORE = re.compile(
    r"(?:called|known as|termed|dubbed|so-called|named|nicknamed)\s+(?:an?\s+|the\s+)?[\"'“]?$|\($",
    re.IGNORECASE,
)


def _term_key(word: str) -> str:
    if word.endswith("s") and word[:-1].isupper():  # LLMs -> llm
        return word[:-1].lower()
    key = word.lower()
    if len(key) > 4 and key.endswith("s") and not key.endswith("ss"):
        key = key[:-1]
    return key


def _is_acronym(word: str) -> bool:
    return sum(c.isupper() for c in word) >= 2 and len(word) <= 12


def find_jargon(text: str) -> dict:
    """Jargon terms in text, as {key: surface form}.

    Acronyms (2+ capitals, e.g. LLM, LoRA) count unless widely known. Other
    words count when rare in general English. Capitalized words count only
    if the same word also appears in lowercase, so names are skipped.
    """
    tokens = _WORD.findall(text or "")
    lowercase_keys = {_term_key(t) for t in tokens if t[0].islower()}
    terms = {}
    for tok in tokens:
        key = _term_key(tok)
        if key in terms or not any(c.isalpha() for c in tok):
            continue
        if _is_acronym(tok):
            if re.sub(r"S$", "", tok.upper()) not in COMMON_ACRONYMS:
                terms[key] = tok
        elif len(tok) >= 4 and (tok[0].islower() or key in lowercase_keys):
            if zipf_frequency(tok.lower(), "en") < JARGON_ZIPF:
                terms[key] = tok
    return terms


def _term_regex(term: str):
    base = re.escape(_term_key(term))
    return re.compile(rf"(?<![A-Za-z0-9]){base}(?:s|es)?(?![A-Za-z0-9])", re.IGNORECASE)


def mentions(term: str, text: str) -> bool:
    return bool(_term_regex(term).search(text))


def is_explained(term: str, text: str) -> bool:
    """True if some mention of term sits in a definition-like pattern."""
    for m in _term_regex(term).finditer(text):
        if _DEFINED_AFTER.match(text, m.end()) or _DEFINED_BEFORE.search(text[max(0, m.start() - 30):m.start()]):
            return True
    return False


def buzzword_metrics(summary: str, source: str, buzzwords: list = None) -> dict:
    """Jargon explanation in the summary.

    With a buzzwords list (recent papers), those terms are checked. Otherwise
    the terms are detected automatically from the source and summary together.
    """
    if buzzwords:
        source_terms = {_term_key(b): b for b in buzzwords}
    else:
        vocab = find_jargon(source + "\n" + summary)
        source_terms = {k: t for k, t in vocab.items() if mentions(t, source)}
        source_terms.update({k: t for k, t in vocab.items() if mentions(t, summary)})
    in_summary = {k: t for k, t in source_terms.items() if mentions(t, summary)}
    explained = {k for k, t in in_summary.items() if is_explained(t, summary)}
    in_source = [k for k, t in source_terms.items() if mentions(t, source)]
    words = max(count_words(summary), 1)
    return {
        "jargon_terms": len(in_summary),
        "jargon_explained": len(explained),
        "jargon_explained_rate": round(len(explained) / len(in_summary), 3) if in_summary else None,
        "unexplained_jargon_per_100w": round((len(in_summary) - len(explained)) / words * 100, 2),
        "source_jargon_kept": round(sum(k in in_summary for k in in_source) / len(in_source), 3) if in_source else None,
        "terms": [{"term": t, "explained": k in explained} for k, t in in_summary.items()],
    }


# ---------------------------------------------------------------- Q4: hype

HEDGES = [
    "may", "might", "could", "possibly", "potentially", "perhaps", "likely", "unlikely",
    r"suggest(?:s|ed|ing)?", r"indicat(?:e|es|ed|ing)", r"appear(?:s|ed)?", r"seem(?:s|ed)?",
    "preliminary", "early", "initial", "limited", "approximately", "roughly", r"estimat(?:e|es|ed)",
    "uncertain", "unclear", "tentative(?:ly)?", r"partial(?:ly)?", "in some cases", "to some extent",
    r"hypothesi[sz]e[sd]?",
]
BOOSTERS = [
    "breakthrough", r"revolution(?:ary|i[sz]e[sd]?)", "unprecedented", "groundbreaking", r"game[- ]chang(?:ing|er)",
    "transformative", "remarkabl[ey]", r"dramatic(?:ally)?", "astonishing", "stunning", "incredibl[ey]",
    "huge", "massive", "enormous", r"prov(?:e|es|ed|en)", r"definitive(?:ly)?", "definitely", "certainly",
    "undoubtedly", "clearly", r"conclusive(?:ly)?", "always", "never", r"cure[sd]?", r"solve[sd]?",
    r"eliminat(?:e|es|ed)", r"guarantee[sd]?", r"perfect(?:ly)?", "first-ever", "for the first time",
    "major", "landmark", "milestone",
]
_HEDGE_RE = re.compile(r"\b(?:" + "|".join(HEDGES) + r")\b", re.IGNORECASE)
_BOOSTER_RE = re.compile(r"\b(?:" + "|".join(BOOSTERS) + r")\b", re.IGNORECASE)


def _hype_index(text: str) -> tuple:
    words = max(count_words(text), 1)
    boosters = len(_BOOSTER_RE.findall(text)) / words * 100
    hedges = len(_HEDGE_RE.findall(text)) / words * 100
    return boosters, hedges, boosters - hedges


def hype_metrics(summary: str, source: str) -> dict:
    """hype_shift > 0: the summary sounds more certain/exciting than the paper; < 0: less."""
    boosters, hedges, index = _hype_index(summary)
    _, _, source_index = _hype_index(source)
    return {
        "boosters_per_100w": round(boosters, 2),
        "hedges_per_100w": round(hedges, 2),
        "hype_shift": round(index - source_index, 2),
    }


class CertaintyScorer:
    """Sentence-level certainty model from Pei & Jurgens (2021), trained on
    science findings; higher = stated more certainly (roughly a 1-6 scale)."""

    def __init__(self, model_name: str = DEFAULT_CERTAINTY_MODEL, device: str = None, batch_size: int = 32):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        from .seq2seq import pick_device

        self.torch = torch
        self.device = device or pick_device()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device).eval()
        self.batch_size = batch_size
        self._cache = {}

    def mean_certainty(self, text: str) -> float:
        if text in self._cache:
            return self._cache[text]
        sentences = split_sentences(text) or [text]
        scores = []
        with self.torch.inference_mode():
            for i in range(0, len(sentences), self.batch_size):
                enc = self.tokenizer(sentences[i:i + self.batch_size], truncation=True, max_length=256,
                                     padding=True, return_tensors="pt").to(self.device)
                scores.extend(self.model(**enc).logits.squeeze(-1).float().tolist())
        self._cache[text] = sum(scores) / len(scores)
        return self._cache[text]

    def shift(self, summary: str, source: str) -> dict:
        certainty = self.mean_certainty(summary)
        return {"certainty": round(certainty, 3),
                "certainty_shift": round(certainty - self.mean_certainty(source), 3)}


# ---------------------------------------------------------- Q5: factuality

class NLIScorer:
    """SummaC-ZS style factual consistency: each summary sentence is scored by
    its best entailment probability against windows of source sentences."""

    def __init__(self, model_name: str = DEFAULT_NLI_MODEL, device: str = None, batch_size: int = 16,
                 window: int = 3, stride: int = 2):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        from .seq2seq import pick_device

        self.torch = torch
        self.device = device or pick_device()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device).eval()
        labels = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.entail_idx = next(i for name, i in labels.items() if name.startswith("entail"))
        self.batch_size, self.window, self.stride = batch_size, window, stride

    def _premises(self, source: str) -> list:
        sentences = split_sentences(source)
        if len(sentences) <= self.window:
            return [" ".join(sentences)]
        return [" ".join(sentences[i:i + self.window])
                for i in range(0, len(sentences) - self.window + self.stride, self.stride)]

    def score(self, summary: str, source: str) -> dict:
        premises = self._premises(source)
        hypotheses = split_sentences(summary)
        if not hypotheses or not premises:
            return {"factual_support": None, "supported_sentence_rate": None, "sentence_support": []}
        pairs = [(p, h) for h in hypotheses for p in premises]
        probs = []
        with self.torch.inference_mode():
            for i in range(0, len(pairs), self.batch_size):
                batch = pairs[i:i + self.batch_size]
                enc = self.tokenizer([p for p, _ in batch], [h for _, h in batch], truncation="only_first",
                                     max_length=512, padding=True, return_tensors="pt").to(self.device)
                logits = self.model(**enc).logits.float()
                probs.extend(logits.softmax(-1)[:, self.entail_idx].tolist())
        n = len(premises)
        best = [max(probs[j * n:(j + 1) * n]) for j in range(len(hypotheses))]
        return {
            "factual_support": round(sum(best) / len(best), 3),
            "supported_sentence_rate": round(sum(b > 0.5 for b in best) / len(best), 3),
            "sentence_support": [{"sentence": h, "support": round(b, 3)} for h, b in zip(hypotheses, best)],
        }


_NUMBER = re.compile(r"(?<![A-Za-z0-9.])\d+(?:,\d{3})*(?:\.\d+)?")
_SPELLED = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty".split())}
_SPELLED.update({"thirty": "30", "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70",
                 "eighty": "80", "ninety": "90", "hundred": "100", "thousand": "1000",
                 "half": "50", "twice": "2", "double": "2", "triple": "3", "dozen": "12"})


def _numbers(text: str) -> list:
    return ["{:g}".format(float(n.replace(",", ""))) for n in _NUMBER.findall(text)]


def number_metrics(summary: str, source: str) -> dict:
    """Numbers in the summary that never appear in the source are a cheap
    hallucination signal (e.g. a made-up accuracy or sample size)."""
    source_numbers = set(_numbers(source))
    source_numbers.update(v for w, v in _SPELLED.items() if re.search(rf"\b{w}\b", source, re.IGNORECASE))
    numbers = _numbers(summary)
    unsupported = [n for n in numbers if n not in source_numbers]
    return {
        "numbers": len(numbers),
        "unsupported_numbers": len(unsupported),
        "number_precision": round(1 - len(unsupported) / len(numbers), 3) if numbers else None,
    }


# -------------------------------------------------------------------- all

def score_summary(summary: str, source: str, reference: str = None, buzzwords: list = None,
                  nli: NLIScorer = None, certainty: CertaintyScorer = None) -> dict:
    scores = {"words": count_words(summary)}
    if reference:
        scores.update(journalist_similarity(summary, reference))
    scores.update(readability(summary, source))
    scores.update(buzzword_metrics(summary, source, buzzwords))
    scores.update(hype_metrics(summary, source))
    if certainty:
        scores.update(certainty.shift(summary, source))
    if nli:
        scores.update(nli.score(summary, source))
    scores.update(number_metrics(summary, source))
    return scores
