import html
import re

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

MINILM = "sentence-transformers/all-MiniLM-L6-v2"
TAG_RE = re.compile(r"<[^>]+>")
TOKEN_RE = re.compile(r"[a-z0-9']+")
MODEL_CACHE = {}


def clean(text):
    text = html.unescape("" if text is None else str(text))
    text = TAG_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def content_tokens(text):
    tokens = TOKEN_RE.findall(text.lower())
    return [t for t in tokens if t not in ENGLISH_STOP_WORDS and len(t) > 2]


def stem_key(token):
    return token[:5]


def row_cosine(a, b):
    num = np.asarray(a.multiply(b).sum(axis=1)).ravel()
    return num


class TfidfEmbedder:
    name = "tfidf"

    def __init__(self):
        self.word = None
        self.char = None

    def fit(self, texts):
        texts = [clean(t) for t in texts]
        self.word = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.word.fit(texts)
        self.char.fit(texts)
        return self

    def similarity_matrix(self, texts_a, texts_b):
        a_texts = [clean(t) for t in texts_a]
        b_texts = [clean(t) for t in texts_b]
        word = (self.word.transform(a_texts) @ self.word.transform(b_texts).T).toarray()
        char = (self.char.transform(a_texts) @ self.char.transform(b_texts).T).toarray()
        return (word + char) / 2.0

    def pair_features(self, students, references):
        students = [clean(t) for t in students]
        references = [clean(t) for t in references]
        columns = []
        for vec in (self.word, self.char):
            columns.append(row_cosine(vec.transform(students), vec.transform(references)))
        return np.column_stack(columns)


class SentenceEmbedder:
    name = "minilm"

    def __init__(self, model_name=MINILM, rich=False, batch_size=64):
        self.model_name = model_name
        self.rich = rich
        self.batch_size = batch_size
        self._model = None

    def fit(self, texts):
        return self

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_model"] = None
        return state

    def _load(self):
        if self._model is None:
            if self.model_name not in MODEL_CACHE:
                from sentence_transformers import SentenceTransformer
                MODEL_CACHE[self.model_name] = SentenceTransformer(self.model_name)
            self._model = MODEL_CACHE[self.model_name]
        return self._model

    def encode(self, texts):
        texts = [clean(t) for t in texts]
        unique = sorted(set(texts))
        vectors = self._load().encode(unique, batch_size=self.batch_size,
                                      normalize_embeddings=True, show_progress_bar=False)
        lookup = dict(zip(unique, vectors))
        return np.vstack([lookup[t] for t in texts])

    def similarity_matrix(self, texts_a, texts_b):
        return self.encode(texts_a) @ self.encode(texts_b).T

    def pair_features(self, students, references):
        u = self.encode(students)
        v = self.encode(references)
        cosine = (u * v).sum(axis=1, keepdims=True)
        if not self.rich:
            return cosine
        return np.hstack([cosine, u * v, np.abs(u - v)])


def lexical_features(students, references):
    rows = []
    for s, r in zip(students, references):
        s_clean, r_clean = clean(s), clean(r)
        s_tokens, r_tokens = content_tokens(s_clean), content_tokens(r_clean)
        s_keys = {stem_key(t) for t in s_tokens}
        r_keys = {stem_key(t) for t in r_tokens}
        recall = len(r_keys & s_keys) / len(r_keys) if r_keys else 0.0
        precision = len(r_keys & s_keys) / len(s_keys) if s_keys else 0.0
        union = len(r_keys | s_keys)
        jaccard = len(r_keys & s_keys) / union if union else 0.0
        s_len = len(TOKEN_RE.findall(s_clean.lower()))
        r_len = len(TOKEN_RE.findall(r_clean.lower()))
        rows.append([recall, precision, jaccard,
                     float(np.clip(np.log((s_len + 1) / (r_len + 1)), -3, 3)),
                     float(np.log1p(s_len))])
    return np.array(rows, dtype=float)


def make_features(embedder, students, references):
    return np.hstack([embedder.pair_features(students, references),
                      lexical_features(students, references)])