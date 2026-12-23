"""Finds near-duplicate texts with MinHash over character 5-grams, using only the standard library.

Two texts are near-duplicates when the Jaccard similarity of their 5-gram sets is at least the
threshold. MinHash with banding finds candidate pairs quickly; every candidate is then checked
with the exact Jaccard similarity, so the banding only affects speed, not the decision.
"""
import re
import zlib
from collections import defaultdict

NGRAM = 5
NUM_HASHES = 64
BANDS = 16  # 4 rows per band: pairs at Jaccard 0.6 become candidates with probability ~0.88
ROWS = NUM_HASHES // BANDS
_SEEDS = [zlib.crc32(f"seed-{i}".encode()) for i in range(NUM_HASHES)]


def normalize(text: str) -> str:
    """Lowercase and drop whitespace and punctuation, so spacing changes do not hide duplicates."""
    return re.sub(r"[\W_]+", "", text.lower())


def shingles(text: str) -> set[str]:
    norm = normalize(text)
    if len(norm) <= NGRAM:
        return {norm} if norm else set()
    return {norm[i : i + NGRAM] for i in range(len(norm) - NGRAM + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def signature(grams: set[str]) -> list[int]:
    encoded = [g.encode() for g in grams] or [b""]
    return [min(zlib.crc32(g, seed) for g in encoded) for seed in _SEEDS]


class NearDuplicateIndex:
    """Holds texts and answers "is this new text close to anything already added?"."""

    def __init__(self, threshold: float):
        self.threshold = threshold
        self.grams: list[set[str]] = []
        self.buckets: dict[tuple[int, tuple[int, ...]], list[int]] = defaultdict(list)

    def _keys(self, sig: list[int]) -> list[tuple[int, tuple[int, ...]]]:
        return [(band, tuple(sig[band * ROWS : (band + 1) * ROWS])) for band in range(BANDS)]

    def closest(self, text: str) -> float:
        """Highest Jaccard similarity to an added text among the MinHash candidates (0 if none)."""
        grams = shingles(text)
        candidates = {i for key in self._keys(signature(grams)) for i in self.buckets.get(key, [])}
        return max((jaccard(grams, self.grams[i]) for i in candidates), default=0.0)

    def is_near_duplicate(self, text: str) -> bool:
        return self.closest(text) >= self.threshold

    def add(self, text: str) -> None:
        grams = shingles(text)
        index = len(self.grams)
        self.grams.append(grams)
        for key in self._keys(signature(grams)):
            self.buckets[key].append(index)


class MeaningCheck:
    """Flags questions that may ask the same thing as an evaluation question in other words.

    Character 2-grams weighted by TF-IDF and compared by cosine catch shared content words
    ("환경", "보호", "방법") that 5-gram Jaccard misses. It also flags look-alikes that differ in
    meaning, so flagged pairs go to a person for review instead of being dropped automatically.
    """

    def __init__(self, references: list[str], corpus: list[str]):
        import math
        from collections import Counter

        def grams(text: str) -> Counter:
            norm = normalize(text)
            return Counter(norm[i : i + 2] for i in range(len(norm) - 1))

        self._grams = grams
        df: Counter = Counter()
        docs = corpus + references
        for text in docs:
            df.update(set(grams(text)))
        self._idf = {g: math.log((1 + len(docs)) / (1 + n)) + 1 for g, n in df.items()}
        self.references = references
        self._ref_vecs = [self._vector(t) for t in references]

    def _vector(self, text: str) -> dict[str, float]:
        import math

        counts = self._grams(text)
        vec = {g: c * self._idf.get(g, 1.0) for g, c in counts.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {g: v / norm for g, v in vec.items()}

    def best(self, text: str) -> tuple[float, int]:
        """Highest cosine to a reference and that reference's index."""
        vec = self._vector(text)
        scores = [sum(w * ref.get(g, 0.0) for g, w in vec.items()) for ref in self._ref_vecs]
        index = max(range(len(scores)), key=scores.__getitem__)
        return scores[index], index
