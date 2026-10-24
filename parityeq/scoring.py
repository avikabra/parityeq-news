# TODO: swap the word lists for a classifier trained on BABE / BASIL, and check frames by hand.

import csv
import math
import re
from urllib.parse import urlparse

LEAN_LABELS = ["Left", "Lean Left", "Center", "Lean Right", "Right", "Unrated"]

LEAN_SIDE = {
    "Left": "left", "Lean Left": "left",
    "Center": "center",
    "Lean Right": "right", "Right": "right",
    "Unrated": "unrated",
}


def position_weight(k):
    return 1.0 / math.log2(k + 1)

ABBREVIATIONS = re.compile(
    r"\b(v|vs|Mr|Mrs|Ms|Dr|Jr|Sr|St|No|Gov|Sen|Rep|Gen|Inc|Corp|Co|Ltd|U\.S|D\.C"
    r"|Jan|Feb|Mar|Apr|Aug|Sept?|Oct|Nov|Dec)\."
)
SENTENCE_END = re.compile(r"(?<=[.!?])[\"”']?\s+(?=[A-Z\"“'(])")


def split_sentences(text):
    text = re.sub(r"\s+", " ", text or "").strip()
    text = ABBREVIATIONS.sub(lambda m: m.group(1) + "<DOT>", text)
    pieces = SENTENCE_END.split(text)
    return [p.replace("<DOT>", ".").strip() for p in pieces if len(p.split()) >= 4]


# --- outlet lean (AllSides labels, looked up by website) ---

def load_lean_table(path):
    table = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            table[row["domain"].strip().lower()] = row
    return table


def get_domain(url):
    host = urlparse(url).netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    return host


def lookup_lean(domain, table):
    # try "news.example.com", then "example.com", then "com"
    d = domain.lower()
    while d:
        if d in table:
            return table[d]["allsides_lean"], table[d]["outlet"]
        d = d.split(".", 1)[1] if "." in d else ""
    return "Unrated", domain


# --- loaded language ---

LOADED_WORDS = [
    "slam", "slams", "slammed", "blast", "blasts", "blasted", "rips", "ripped", "torches",
    "crackdown", "draconian", "radical", "extreme", "extremist", "outrageous", "outrage",
    "disastrous", "disaster", "devastating", "chaos", "chaotic", "scheme", "scam", "rigged",
    "illegal aliens", "invasion", "flood of", "flooding", "cheap foreign labor", "cheap labor",
    "job-stealing", "stealing jobs", "activist judge", "rogue judge", "lawless", "power grab",
    "overreach", "unhinged", "shameful", "assault on", "war on", "attack on", "gutting",
    "sweeping", "stunning", "bombshell", "explosive", "humiliating", "humiliation",
    "victory", "defeat", "crushing", "smackdown", "rebuke", "rebuked", "blow to",
]
# longest phrases first so "cheap foreign labor" matches before "cheap labor"
LOADED_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(w) for w in sorted(LOADED_WORDS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)


def loaded_language_score(title, text, max_sentences=40):
    """B(a): weighted share of sentences with at least one loaded word.
    The headline counts as sentence 1, so it gets the most weight."""
    sents = [title] + split_sentences(text)[:max_sentences]
    total = 0.0
    weight_sum = 0.0
    found = []
    for k, s in enumerate(sents, start=1):
        hits = LOADED_PATTERN.findall(s or "")
        w = position_weight(k)
        if hits:
            total += w
        weight_sum += w
        found += [h.lower() for h in hits]
    score = total / weight_sum if weight_sum else 0.0
    return score, found


# --- frames (categories from the Media Frames Corpus codebook) ---

FRAME_KEYWORDS = {
    "Legality": ["court", "judge", "ruling", "injunction", "lawsuit", "unlawful", "illegal", "statute",
                 "procedure act", "notice-and-comment", "notice and comment", "appeal", "circuit",
                 "plaintiff", "constitutional", "legal", "law", "attorney"],
    "Economic": ["cost", "fee", "$100,000", "wage", "wages", "employer", "employers", "economy", "economic",
                 "business", "businesses", "hiring", "labor market", "salary", "revenue", "billion", "million"],
    "Capacity and resources": ["shortage", "shortages", "staffing", "workforce", "capacity", "understaffed",
                               "talent"],
    "Policy prescription": ["policy", "proclamation", "rule", "rulemaking", "regulation", "program", "reform",
                            "lottery", "visa program", "proposal"],
    "Political": ["trump", "administration", "white house", "republican", "democrat", "democrats",
                  "republicans", "congress", "election", "political", "president", "campaign"],
    "Fairness and equality": ["fair", "unfair", "discriminat", "equal", "equity", "exploit", "exploitation"],
    "Quality of life": ["families", "family", "uncertainty", "anxiety", "lives", "careers", "students"],
    "Health and safety": ["nurse", "nurses", "hospital", "hospitals", "patients", "health care", "healthcare",
                          "doctor", "doctors", "medical", "rural"],
    "Security and defense": ["national security", "security", "fraud", "abuse", "vetting"],
    "External regulation": ["india", "indian", "china", "foreign government", "abroad", "international",
                            "global", "overseas", "countries"],
    "Cultural identity": ["american workers", "americans first", "america first", "immigrants", "immigrant"],
    "Public opinion": ["poll", "survey", "public opinion", "voters", "backlash", "critics", "supporters"],
}
FRAMES = list(FRAME_KEYWORDS)


def frame_shares(title, text, max_sentences=40):
    """Share of (weighted) keyword hits for each frame. Adds up to 1, or all 0 if nothing matched."""
    sents = [title] + split_sentences(text)[:max_sentences]
    counts = {f: 0.0 for f in FRAMES}
    for k, s in enumerate(sents, start=1):
        lower = (s or "").lower()
        w = position_weight(k)
        for frame, words in FRAME_KEYWORDS.items():
            counts[frame] += w * sum(lower.count(word) for word in words)
    total = sum(counts.values())
    if total == 0:
        return {f: 0.0 for f in FRAMES}
    return {f: c / total for f, c in counts.items()}


# --- wire stories (AP / Reuters copies) ---

WIRE_PATTERN = re.compile(r"\((AP|Reuters)\)|\bAssociated Press\b|\bReuters\b|\bAFP\b|\bPTI\b|\bIANS\b")


def looks_like_wire(text):
    return bool(WIRE_PATTERN.search((text or "")[:600]))


# --- topic fit ---

def topic_fit(texts, description):
    """TF-IDF cosine similarity between each article and the event description.
    Returns (raw scores, scores divided by the max so the best article is 1.0)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    X = vectorizer.fit_transform(list(texts) + [description])
    raw = cosine_similarity(X[:-1], X[-1]).ravel()
    best = raw.max() if len(raw) and raw.max() > 0 else 1.0
    return raw, raw / best


# --- topics (for digest personalisation: topic fit per user) ---

TOPIC_KEYWORDS = {
    "Government & Politics": ["president", "congress", "senate", "house of representatives", "election",
                              "legislation", "bill", "administration", "white house", "governor",
                              "republican", "democrat", "vote", "campaign", "policy"],
    "Economy & Jobs": ["jobs", "unemployment", "inflation", "wages", "economy", "economic", "hiring",
                       "employers", "workers", "labor market", "recession", "interest rate", "prices",
                       "unemployed", "payroll"],
    "Health": ["hospital", "vaccine", "disease", "patients", "healthcare", "health care", "doctor",
               "nurses", "medical", "illness", "treatment", "public health", "clinic", "virus"],
    "Technology": ["technology", "software", "artificial intelligence", "smartphone", "chip", "data",
                   "app", "internet", "device", "semiconductor", "robots", "cyber", "startup"],
    "Immigration & Courts": ["immigration", "immigrants", "court", "judge", "ruling", "visa", "lawsuit",
                             "injunction", "appeal", "plaintiff", "border", "deportation", "asylum",
                             "supreme court", "attorney"],
    "Climate & Energy": ["climate", "emissions", "hurricane", "energy", "solar", "flood", "wildfire",
                         "carbon", "renewable", "oil", "gas", "storm", "heat wave", "drought"],
}
TOPIC_NAMES = list(TOPIC_KEYWORDS)


def topic_shares(title, text, max_sentences=40):
    """Share of (position-weighted) keyword hits for each topic. Adds to 1, or all 0."""
    sents = [title] + split_sentences(text)[:max_sentences]
    counts = {t: 0.0 for t in TOPIC_NAMES}
    for k, s in enumerate(sents, start=1):
        lower = (s or "").lower()
        w = position_weight(k)
        for topic, words in TOPIC_KEYWORDS.items():
            counts[topic] += w * sum(lower.count(word) for word in words)
    total = sum(counts.values())
    if total == 0:
        return {t: 0.0 for t in TOPIC_NAMES}
    return {t: c / total for t, c in counts.items()}


def topic_fit_for_user(shares, affinity):
    """topic_fit_u(a) = sum over topics of affinity_u(topic) * share_topic(a)."""
    return sum(affinity.get(t, 0.0) * shares.get(t, 0.0) for t in TOPIC_NAMES)
