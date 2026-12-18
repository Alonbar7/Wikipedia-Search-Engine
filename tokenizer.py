import re
from functools import lru_cache

from nltk.stem.porter import PorterStemmer

RE_WORD = re.compile(r"""[\#\@\w](['\-]?\w){2,24}""", re.UNICODE)

# All english stop words and some wiki specific stop words
ENGLISH_STOP_WORDS = frozenset("""
a about above after again against ain all am an and any are aren aren't as at
be because been before being below between both but by can couldn couldn't d did
didn didn't do does doesn doesn't doing don don't down during each few for from
further had hadn hadn't has hasn hasn't have haven haven't having he he'd he'll
he's her here hers herself him himself his how i i'd i'll i'm i've if in into is
isn isn't it it'd it'll it's its itself just ll m ma me mightn mightn't more
most mustn mustn't my myself needn needn't no nor not now o of off on once only
or other our ours ourselves out over own re s same shan shan't she she'd she'll
she's should should've shouldn shouldn't so some such t than that that'll the
their theirs them themselves then there these they they'd they'll they're
they've this those through to too under until up ve very was wasn wasn't we we'd
we'll we're we've were weren weren't what when where which while who whom why
will with won won't wouldn wouldn't y you you'd you'll you're you've your yours
yourself yourselves
""".split())

WIKI_STOP_WORDS = frozenset("""
category references also external links may first see history people one two part
thumb including second following many however would became
""".split())

STOP_WORDS = ENGLISH_STOP_WORDS | WIKI_STOP_WORDS

def tokenize(text):
    """Lowercase text, extract words matching RE_WORD and drop stop words.

    Returns a list of tokens in order of appearance, duplicates included.
    """
    if not text:
        return []
    return [
        match.group()
        for match in RE_WORD.finditer(text.lower())
        if match.group() not in STOP_WORDS
    ]


_stemmer = PorterStemmer()

# Stemming is slow and the same words repeat a lot, so cache the stems. The cache
# is bounded so a worker's memory stays small on the full corpus.
@lru_cache(maxsize=2**18)
def _stem(token):
    return _stemmer.stem(token)

def tokenize_stemmed(text):
    """Porter stems of tokenize(text), in the same order."""
    return [_stem(token) for token in tokenize(text)]
