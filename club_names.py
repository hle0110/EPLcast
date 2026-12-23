import difflib
import re
import unicodedata

GENERIC_WORDS = {
    'ac', 'aj', 'as', 'bc', 'bsc', 'ca', 'calcio', 'cd', 'cf', 'club', 'co', 'd', 'de', 'dsc', 'ea', 'ev', 'fc', 'fco',
    'football', 'foot', 'fk', 'fsv', 'if', 'ogc', 'olympique', 'r', 'rc', 'rcd', 'real', 'sc', 'sco', 'sd', 'sk', 'sm',
    'spvgg', 'sport', 'ssc', 'stade', 'sv', 'the', 'tsg', 'ud', 'us', 'vfb', 'vfl', 'afc', 'e', 'v', 'c', 'a',
}
SHORT_FORMS = {'utd': 'united', 'man': 'manchester', 'weds': 'wednesday', 'st': 'saint', 'atl': 'atletico', 'ath': 'athletic'}
MIN_SCORE = 0.72
MIN_LEAD = 0.08


def name_words(name):
    text = str(name).replace('ø', 'o').replace('Ø', 'O').replace('ß', 'ss').replace('đ', 'd')
    text = unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode().lower()
    words = re.sub(r'[^a-z0-9 ]', ' ', text.replace("'", '').replace('.', '. ')).split()
    return [SHORT_FORMS.get(word, word) for word in words if not word.isdigit()]


def name_similarity(first, second):
    full = [name_words(first), name_words(second)]
    core = [[w for w in words if w not in GENERIC_WORDS] or words for words in full]
    if not core[0] or not core[1]:
        return 0.0
    if sorted(core[0]) == sorted(core[1]):
        extra = difflib.SequenceMatcher(None, ' '.join(full[0]), ' '.join(full[1])).ratio()
        return 0.95 + 0.05 * extra
    a, b = set(core[0]), set(core[1])
    text = difflib.SequenceMatcher(None, ' '.join(core[0]), ' '.join(core[1])).ratio()
    if a <= b or b <= a:
        return max(text, 0.85)
    joined = difflib.SequenceMatcher(None, ''.join(core[0]), ''.join(core[1])).ratio()
    return max(text, joined) * (0.95 if a & b else 0.9)


def match_names(unknown, candidates, min_score=MIN_SCORE, min_lead=MIN_LEAD):
    matched = {}
    unknown, candidates = sorted(set(unknown)), sorted(set(candidates))
    while unknown and candidates:
        best = None
        for name in unknown:
            scores = sorted(((name_similarity(name, c), c) for c in candidates), reverse=True)
            lead = scores[0][0] - (scores[1][0] if len(scores) > 1 else 0.0)
            if scores[0][0] >= min_score and lead >= min_lead and (best is None or scores[0][0] > best[0]):
                best = (scores[0][0], name, scores[0][1])
        if best is None:
            break
        _, name, club = best
        matched[name] = club
        unknown.remove(name)
        candidates.remove(club)
    return matched
