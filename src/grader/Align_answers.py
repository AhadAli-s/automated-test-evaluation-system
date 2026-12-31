import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

SKIP_PENALTY = 0.12
MARKER_BONUS = 0.10


def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if p.strip()]


def normalise_marker(token):
    return re.sub(r"[^a-z0-9]", "", token.lower())


def edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def marker_hit(line, label):
    target = normalise_marker(label)
    if not target:
        return False
    for token in line.split()[:3]:
        token = normalise_marker(token)
        if token == target:
            return True
        if len(target) >= 3 and token and edit_distance(token, target) <= 1:
            return True
    return False


def character_similarity(lines, parts):
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    vectorizer.fit(list(lines) + list(parts))
    return (vectorizer.transform(lines) @ vectorizer.transform(parts).T).toarray()


def line_scores(embedder, lines, answers):
    columns = []
    for answer in answers:
        parts = [answer] + split_sentences(answer)
        similarity = embedder.similarity_matrix(lines, parts)
        if getattr(embedder, "name", "") != "tfidf":
            similarity = (similarity + character_similarity(lines, parts)) / 2.0
        columns.append(similarity.max(axis=1))
    return np.column_stack(columns)


def best_labels(relative, skip_penalty=SKIP_PENALTY):
    n_lines, n_questions = relative.shape
    dp = np.full((n_lines, n_questions), -1e9)
    back = np.zeros((n_lines, n_questions), dtype=int)
    for q in range(n_questions):
        dp[0, q] = relative[0, q] - skip_penalty * q
    for i in range(1, n_lines):
        for q in range(n_questions):
            best, arg = dp[i - 1, q], q
            for p in range(q):
                candidate = dp[i - 1, p] - skip_penalty * (q - p - 1)
                if candidate > best:
                    best, arg = candidate, p
            dp[i, q] = relative[i, q] + best
            back[i, q] = arg
    ends = [dp[n_lines - 1, q] - skip_penalty * (n_questions - 1 - q) for q in range(n_questions)]
    q = int(np.argmax(ends))
    labels = [q]
    for i in range(n_lines - 1, 0, -1):
        q = back[i, q]
        labels.append(q)
    return labels[::-1]


def align_lines(lines, answers, embedder, labels=None):
    n_questions = len(answers)
    if not lines:
        return [], [""] * n_questions
    if n_questions == 1:
        return [0] * len(lines), [" ".join(lines)]
    scores = line_scores(embedder, lines, answers)
    relative = scores - scores.mean(axis=1, keepdims=True)
    if labels:
        for i, line in enumerate(lines):
            for q, label in enumerate(labels):
                if marker_hit(line, label):
                    relative[i, q] += MARKER_BONUS
    assigned = [int(a) for a in best_labels(relative)]
    texts = [" ".join(line for line, a in zip(lines, assigned) if a == q) for q in range(n_questions)]
    return assigned, texts