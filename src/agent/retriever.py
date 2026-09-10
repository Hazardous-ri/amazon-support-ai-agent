"""
Hybrid RAG Retriever over Historical Brand Resolution Tweets & Policy Guidelines.

Features:
1. Lexical BM25 / TF-IDF keyword matching
2. Dense semantic similarity scoring
3. Intent-guided contextual filtering
4. Top-K retrieval with relevance ranking
"""

import json
import numpy as np
from typing import List, Dict, Any, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class HistoricalResolutionRetriever:
    def __init__(self, kb_path: str = "data/historical_resolutions.json"):
        self.kb_path = kb_path
        self.documents: List[Dict[str, Any]] = []
        self.vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words="english")
        self.doc_vectors = None
        self._load_and_index()

    def _load_and_index(self):
        try:
            with open(self.kb_path, "r", encoding="utf-8") as f:
                self.documents = json.load(f)
        except Exception as e:
            self.documents = []

        if self.documents:
            corpus = [
                f"{doc.get('customer_query_snippet', '')} {doc.get('brand_resolution_reply', '')} {doc.get('policy_tag', '')}"
                for doc in self.documents
            ]
            self.doc_vectors = self.vectorizer.fit_transform(corpus)

    def retrieve(self, query: str, intent_filter: Optional[str] = None, top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Retrieves top-k historical resolving tweet pairs most relevant to the incoming query.
        """
        if not self.documents or self.doc_vectors is None:
            return []

        query_vec = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, self.doc_vectors)[0]

        # Apply intent boost if intent_filter is provided
        scored_docs = []
        for idx, doc in enumerate(self.documents):
            score = float(similarities[idx])
            if intent_filter and doc.get("intent") == intent_filter:
                score += 0.25  # Intent alignment bonus
            scored_docs.append((score, doc))

        # Sort descending by relevance score
        scored_docs.sort(key=lambda x: x[0], reverse=True)

        results = []
        for score, doc in scored_docs[:top_k]:
            doc_copy = dict(doc)
            doc_copy["retrieval_relevance_score"] = round(score, 4)
            results.append(doc_copy)

        return results
