import math
import re
from collections import defaultdict
from typing import List, Dict, Tuple

TOKEN_RE = re.compile(r"\w+", re.UNICODE)

def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(text.lower())

def normalize(term: str) -> str:
    if term.endswith("s") and len(term) > 3:
        return term[:-1]
    return term

class VectorSpaceModel:
    def __init__(self):
        self.documents: List[str] = []
        self.postings: Dict[str, Dict[int, int]] = defaultdict(dict)
        self.df: Dict[str, int] = {}
        self.doc_norm: Dict[int, float] = {}

    def add_documents(self, docs: List[str]):
        for doc_id, doc in enumerate(docs):
            self.documents.append(doc)
            terms = [normalize(t) for t in tokenize(doc)]
            tf = defaultdict(int)
            for t in terms:
                tf[t] += 1
            for term, freq in tf.items():
                self.postings[term][doc_id] = freq

        self.df = {term: len(self.postings[term]) for term in self.postings}
        self._compute_norms()

    @property
    def num_docs(self):
        return len(self.documents)

    def idf(self, term: str) -> float:
        df_t = self.df.get(term, 0)
        if df_t == 0:
            return 0.0
        return math.log(self.num_docs / df_t)

    def _compute_norms(self):
        self.doc_norm = {}
        for doc_id in range(self.num_docs):
            length_sq = 0.0
            for term, doc_dict in self.postings.items():
                if doc_id in doc_dict:
                    tf = doc_dict[doc_id]
                    w = tf * self.idf(term)
                    length_sq += w * w
            self.doc_norm[doc_id] = math.sqrt(length_sq) if length_sq > 0 else 1.0

    def build_query_vector(self, query: str) -> Dict[str, float]:
        terms = [normalize(t) for t in tokenize(query)]
        tf = defaultdict(int)
        for t in terms:
            tf[t] += 1

        q_vec = {}
        for term, freq in tf.items():
            idf = self.idf(term)
            if idf > 0:
                q_vec[term] = freq * idf

        norm = math.sqrt(sum(w * w for w in q_vec.values())) or 1.0
        for t in q_vec:
            q_vec[t] /= norm
        return q_vec

    def search(self, query: str, top_k: int = 5) -> List[Tuple[int, float]]:
        q_vec = self.build_query_vector(query)
        if not q_vec:
            return []

        scores = defaultdict(float)
        for term, w_q in q_vec.items():
            if term not in self.postings:
                continue
            for doc_id, tf in self.postings[term].items():
                w_d = tf * self.idf(term) / self.doc_norm[doc_id]
                scores[doc_id] += w_q * w_d

        results = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [(doc_id, score) for doc_id, score in results if score > 0][:top_k]


def load_documents(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]

def main():
    docs = load_documents("collection.txt")
    model = VectorSpaceModel()
    model.add_documents(docs)

    print("IR System — Vector Space Model (TF-IDF + Cosine Similarity)")
    print("Documents loaded:", model.num_docs)

    while True:
        query = input("\nEnter query (empty to exit): ").strip()
        if not query:
            break

        results = model.search(query, top_k=10)
        if not results:
            print("No matching documents found.")
            continue

        print("\nResults:")
        for rank, (doc_id, score) in enumerate(results, 1):
            print(f"{rank}. Doc {doc_id} | score = {score:.4f}")
            print("   ", docs[doc_id][:100], "...")


if __name__ == "__main__":
    main()
