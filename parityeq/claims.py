import re

import numpy as np

from .scoring import split_sentences

# a sentence counts as a claim if it reports something or has a number in it
REPORTING_VERBS = re.compile(
    r"\b(said|says|ruled|wrote|found|according to|announced|filed|issued|blocked|"
    r"appealed|ordered|argued|imposed|requires?|applies|cost|charged?)\b",
    re.IGNORECASE,
)
HAS_NUMBER = re.compile(r"\d")


def find_claim_sentences(text, max_sentences=60):
    claims = []
    for s in split_sentences(text)[:max_sentences]:
        n_words = len(s.split())
        if 8 <= n_words <= 60 and (REPORTING_VERBS.search(s) or HAS_NUMBER.search(s)):
            claims.append(s)
    return claims


def similarity_matrix(sentences, use_embeddings):
    if use_embeddings:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")
        vecs = model.encode(sentences, normalize_embeddings=True, show_progress_bar=False)
        return vecs @ vecs.T
    from sklearn.feature_extraction.text import TfidfVectorizer
    X = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True).fit_transform(sentences)
    return (X @ X.T).toarray()


# union-find so that if A matches B and B matches C, all three end up as one claim
def find_root(parent, x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def group_claims(article_ids, texts, threshold, use_embeddings=False):
    """Returns (dict article_id -> set of claim ids, list of claims)."""
    sentence_owner = []   # which article each sentence came from
    all_sentences = []
    for aid, text in zip(article_ids, texts):
        for s in find_claim_sentences(text):
            sentence_owner.append(aid)
            all_sentences.append(s)

    if not all_sentences:
        return {a: set() for a in article_ids}, []

    sim = similarity_matrix(all_sentences, use_embeddings)
    owners = np.array(sentence_owner)
    parent = list(range(len(all_sentences)))

    # only merge sentences from DIFFERENT articles
    for i in range(len(all_sentences)):
        matches = np.where((sim[i, i + 1:] >= threshold) & (owners[i + 1:] != sentence_owner[i]))[0] + i + 1
        for j in matches:
            ri, rj = find_root(parent, i), find_root(parent, j)
            if ri != rj:
                parent[rj] = ri

    groups = {}
    for i in range(len(all_sentences)):
        groups.setdefault(find_root(parent, i), []).append(i)

    # number the claims so the most widely shared one is claim 0
    def n_articles(members):
        return len({sentence_owner[m] for m in members})

    sorted_groups = sorted(groups.items(), key=lambda kv: -n_articles(kv[1]))

    claims = []
    claims_by_article = {a: set() for a in article_ids}
    n_total = len(article_ids)
    for claim_id, (_, members) in enumerate(sorted_groups):
        arts = sorted({sentence_owner[m] for m in members})
        for a in arts:
            claims_by_article[a].add(claim_id)
        claims.append({
            "claim_id": claim_id,
            "num_articles": len(arts),
            "share_of_articles": len(arts) / n_total,
            "example_sentence": all_sentences[members[0]],
            "articles": arts,
        })
    return claims_by_article, claims
