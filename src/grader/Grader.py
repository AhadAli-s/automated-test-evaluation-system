import joblib
import numpy as np

from Grader_features import clean, make_features

DEFAULT_PATH = "models/grader.joblib"


class SemanticGrader:
    def __init__(self, path=DEFAULT_PATH):
        bundle = joblib.load(path)
        self.embedder = bundle["embedder"]
        self.quality = bundle["quality"]
        self.gate = bundle["gate"]
        self.max_score = bundle["max_score"]
        self.gate_low = bundle["gate_low"]
        self.gate_high = bundle["gate_high"]
        self.tag = bundle.get("tag", "")

    def score_many(self, pairs):
        results = [0.0] * len(pairs)
        usable = [i for i, (student, _) in enumerate(pairs) if clean(student)]
        if not usable:
            return results
        students = [pairs[i][0] for i in usable]
        references = [pairs[i][1] for i in usable]
        X = make_features(self.embedder, students, references)
        quality = np.clip(self.quality.predict(X), 0.0, self.max_score)
        relevance = self.gate.predict_proba(X)[:, 1]
        factor = np.clip((relevance - self.gate_low) / max(self.gate_high - self.gate_low, 1e-6), 0.0, 1.0)
        fractions = quality * factor / self.max_score
        for i, value in zip(usable, fractions):
            results[i] = float(value)
        return results

    def score(self, student_answer, reference_answer):
        return self.score_many([(student_answer, reference_answer)])[0]


def marks_from_score(fraction, max_marks, step=0.5):
    marks = round(fraction * max_marks / step) * step
    return float(min(max(marks, 0.0), max_marks))