"""Text preprocessing for tweets: cleaning, tokenization and stopword removal."""
import re

# Compact English stopword list (kept inline so the project has no NLTK download step).
STOPWORDS = frozenset("""
a about above after again all am an and any are as at be because been before being below
between both but by can did do does doing down during each few for from further had has have
having he her here hers herself him himself his how i if in into is it its itself just me more
most my myself no nor not now of off on once only or other our ours ourselves out over own
same she should so some such than that the their theirs them themselves then there these they
this those through to too under until up very was we were what when where which while who whom
why will with you your yours yourself yourselves rt amp
""".split())

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#(\w+)")
NON_ALPHA_RE = re.compile(r"[^a-z\s']")
# Negations carry sentiment, so they are kept even though they appear in many stopword lists.
KEEP = {"not", "no", "nor"}


def tokenize(text: str) -> list[str]:
    return text.split()


def clean_text(text: str) -> str:
    """Lowercase, strip URLs/mentions, keep hashtag words, drop non-letters."""
    text = str(text).lower()
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = HASHTAG_RE.sub(r"\1", text)
    text = NON_ALPHA_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def preprocess(text: str) -> str:
    """Full pipeline: clean -> tokenize -> remove stopwords -> rejoin."""
    tokens = tokenize(clean_text(text))
    kept = [t for t in tokens if t in KEEP or (t not in STOPWORDS and len(t) > 1)]
    return " ".join(kept)
