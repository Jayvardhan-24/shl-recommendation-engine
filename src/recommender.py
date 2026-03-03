"""
SHL Assessment Recommendation Engine
Uses TF-IDF vectorization + cosine similarity with balanced re-ranking.
"""

import json
import os
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CATALOG_PATH = os.path.join(BASE_DIR, "data", "shl_catalog.json")


# ── Test type maps ────────────────────────────────────────────────────────────
TEST_TYPE_ABBREV = {
    "A": "Ability & Aptitude",
    "B": "Biodata & Situational Judgement",
    "C": "Competencies",
    "D": "Development & 360",
    "E": "Assessment Exercises",
    "K": "Knowledge & Skills",
    "P": "Personality & Behavior",
    "S": "Simulations",
}

TECHNICAL_TYPES = {"Knowledge & Skills", "Simulations", "Ability & Aptitude"}
BEHAVIORAL_TYPES = {"Personality & Behavior", "Competencies", "Biodata & Situational Judgement"}

# ── Query understanding keywords ─────────────────────────────────────────────
TECHNICAL_KEYWORDS = {
    "java", "python", "sql", "javascript", "typescript", "c++", "c#", "react",
    "node", "angular", "html", "css", "php", "ruby", "swift", "kotlin", "scala",
    "coding", "programming", "developer", "engineer", "software", "technical",
    "database", "api", "backend", "frontend", "fullstack", "devops", "cloud",
    "aws", "azure", "gcp", "docker", "kubernetes", "git", "linux", "machine learning",
    "ml", "ai", "data science", "data analyst", "analytics", "tableau", "excel",
    "power bi", "etl", "data warehouse", "big data", "spark", "hadoop", "nlp",
    "deep learning", "tensorflow", "pytorch", "selenium", "testing", "qa",
    "network", "security", "cybersecurity", "excel", "jira", "confluence",
    "salesforce", "seo", "digital marketing", "content writer",
    "digital advertising", "cognitive", "aptitude", "numerical", "verbal",
    "inductive", "reasoning", "ability"
}

BEHAVIORAL_KEYWORDS = {
    "collaboration", "collaborate", "teamwork", "team", "communication",
    "leadership", "personality", "behavior", "behaviour", "soft skills",
    "interpersonal", "stakeholder", "management", "manager", "director",
    "coo", "ceo", "vp", "vice president", "executive", "culture", "cultural",
    "motivation", "engagement", "competency", "competencies", "situational",
    "judgment", "judgement", "sales personality", "emotional", "resilience",
    "adaptability", "stress", "attitude", "values", "integrity", "work style"
}


def clean_text(text: str) -> str:
    """Normalize text for embedding."""
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^\w\s\-]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


def build_document_text(assessment: dict) -> str:
    """Combine fields into a single searchable document."""
    test_types_str = " ".join(assessment.get("test_type", []))
    parts = [
        assessment.get("name", ""),
        assessment.get("description", ""),
        test_types_str,
        # Add extra weight to name (repeat it)
        assessment.get("name", ""),
        assessment.get("name", ""),
    ]
    return clean_text(" ".join(parts))


def detect_query_domains(query: str) -> dict:
    """Detect whether query spans technical, behavioral, or both domains."""
    q = query.lower()
    words = set(re.findall(r"\w+", q))
    bigrams = set(q[i:i+20] for i in range(0, len(q), 5))

    technical_score = sum(1 for kw in TECHNICAL_KEYWORDS if kw in q)
    behavioral_score = sum(1 for kw in BEHAVIORAL_KEYWORDS if kw in q)

    has_technical = technical_score > 0
    has_behavioral = behavioral_score > 0

    # Leadership/executive roles always need behavioral
    if any(role in q for role in ["manager", "director", "coo", "ceo", "executive", "lead", "head of"]):
        has_behavioral = True

    # Sales roles need both
    if "sales" in q:
        has_behavioral = True

    return {
        "has_technical": has_technical,
        "has_behavioral": has_behavioral,
        "technical_score": technical_score,
        "behavioral_score": behavioral_score,
        "is_mixed": has_technical and has_behavioral,
    }


def extract_duration_constraint(query: str):
    """Extract max/min duration from query text."""
    q = query.lower()
    max_dur = None
    min_dur = None

    # Patterns like "40 minutes", "max 30 min", "under 60 mins"
    max_patterns = [
        r"(?:max(?:imum)?|within|under|less than|completed in|budget.*?for)\s*(?:about\s*)?(\d+)\s*(?:min(?:utes?)?|mins?)",
        r"(\d+)\s*(?:min(?:utes?)?)\s*(?:long|max|maximum)?",
    ]
    min_patterns = [
        r"(?:min(?:imum)?|at least|more than|longer than)\s*(\d+)\s*(?:min(?:utes?)?|mins?)",
        r"atleast\s+(\d+)\s*(?:min(?:utes?)?)",
    ]

    for pat in max_patterns:
        m = re.search(pat, q)
        if m:
            val = int(m.group(1))
            # Avoid capturing things like "3 years" expressed as "3"
            if 5 <= val <= 180:
                max_dur = val
                break

    for pat in min_patterns:
        m = re.search(pat, q)
        if m:
            val = int(m.group(1))
            if 5 <= val <= 180:
                min_dur = val
                break

    return min_dur, max_dur


class SHLRecommender:
    def __init__(self):
        self.catalog = []
        self.vectorizer = None
        self.tfidf_matrix = None
        self._load_and_index()

    def _load_and_index(self):
        """Load catalog and build TF-IDF index."""
        with open(CATALOG_PATH) as f:
            self.catalog = json.load(f)

        # Build document corpus
        documents = [build_document_text(a) for a in self.catalog]

        # TF-IDF with character n-grams for better fuzzy matching
        self.vectorizer = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 3),
            min_df=1,
            max_df=0.95,
            sublinear_tf=True,
            token_pattern=r"(?u)\b\w+\b",
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(documents)
        print(f"[Recommender] Indexed {len(self.catalog)} assessments, "
              f"vocab size: {len(self.vectorizer.vocabulary_)}")

    def _apply_duration_filter(self, assessments: list, min_dur, max_dur) -> list:
        """Filter by duration constraints."""
        if min_dur is None and max_dur is None:
            return assessments

        filtered = []
        for a in assessments:
            dur = a.get("duration", 0)
            if max_dur is not None and dur > max_dur:
                continue
            if min_dur is not None and dur < min_dur:
                continue
            filtered.append(a)
        return filtered

    def _balance_results(self, scored_assessments, domains, n=10):
        """
        Re-rank and balance results based on detected domains.
        If mixed (both technical and behavioral), ensure both types are represented.
        """
        if not domains["is_mixed"]:
            return scored_assessments[:n]

        tech_results = []
        behav_results = []
        other_results = []

        for item in scored_assessments:
            a = item["assessment"]
            types = set(a.get("test_type", []))
            is_tech = bool(types & TECHNICAL_TYPES)
            is_behav = bool(types & BEHAVIORAL_TYPES)

            if is_tech and not is_behav:
                tech_results.append(item)
            elif is_behav and not is_tech:
                behav_results.append(item)
            else:
                # Mixed or uncategorized - goes to both pools
                tech_results.append(item)
                behav_results.append(item)

        # Determine split ratios
        tech_ratio = domains["technical_score"] / max(domains["technical_score"] + domains["behavioral_score"], 1)
        n_tech = max(2, round(n * tech_ratio))
        n_behav = n - n_tech

        # Take top from each pool (dedup by normalized URL)
        seen_urls = set()
        balanced = []

        def normalize(url):
            return url.strip().rstrip("/").replace(
                "https://www.shl.com/products/",
                "https://www.shl.com/solutions/products/"
            )

        def add_from_pool(pool, max_count):
            count = 0
            for item in pool:
                norm = normalize(item["assessment"]["url"])
                if norm not in seen_urls and count < max_count:
                    balanced.append(item)
                    seen_urls.add(norm)
                    count += 1

        add_from_pool(tech_results[:n_tech * 2], n_tech)
        add_from_pool(behav_results[:n_behav * 2], n_behav)

        # Fill remaining slots with top scored remaining
        for item in scored_assessments:
            norm = normalize(item["assessment"]["url"])
            if norm not in seen_urls and len(balanced) < n:
                balanced.append(item)
                seen_urls.add(norm)

        return balanced[:n]

    @staticmethod
    def _normalize_url(url: str) -> str:
        """Normalize URL for deduplication."""
        url = url.strip().rstrip("/")
        url = url.replace("https://www.shl.com/products/", "https://www.shl.com/solutions/products/")
        return url

    def recommend(self, query: str, top_k: int = 10) -> list:
        """
        Main recommendation method.
        Returns list of assessment dicts ranked by relevance.
        """
        # 1. Detect domains and duration constraints
        domains = detect_query_domains(query)
        min_dur, max_dur = extract_duration_constraint(query)

        # 2. Clean and vectorize query
        clean_q = clean_text(query)
        query_vec = self.vectorizer.transform([clean_q])

        # 3. Compute cosine similarity
        scores = cosine_similarity(query_vec, self.tfidf_matrix).flatten()

        # 4. Get top 40 candidates (before duration filter and dedup)
        top_indices = np.argsort(scores)[::-1][:40]

        # 5. Build scored list with URL deduplication (keep best score per normalized URL)
        url_to_best = {}
        for idx in top_indices:
            if scores[idx] > 0.001:
                a = self.catalog[idx]
                norm_url = self._normalize_url(a["url"])
                if norm_url not in url_to_best or scores[idx] > url_to_best[norm_url]["score"]:
                    url_to_best[norm_url] = {
                        "assessment": a,
                        "score": float(scores[idx]),
                    }
        # Also keep original URLs for recall matching
        candidates = sorted(url_to_best.values(), key=lambda x: x["score"], reverse=True)

        # 6. Apply duration filter (soft — keep if no results, else filter)
        if min_dur is not None or max_dur is not None:
            filtered = self._apply_duration_filter(
                [c["assessment"] for c in candidates], min_dur, max_dur
            )
            if len(filtered) >= 3:  # Only apply filter if enough results remain
                filtered_norm_urls = {self._normalize_url(a["url"]) for a in filtered}
                candidates = [c for c in candidates
                              if self._normalize_url(c["assessment"]["url"]) in filtered_norm_urls]

        # 7. Balance results
        balanced = self._balance_results(candidates, domains, n=top_k)

        # 8. Return final assessments (strip score from output)
        return [item["assessment"] for item in balanced[:top_k]]

    def evaluate_recall(self, train_data: list) -> dict:
        """
        Compute Mean Recall@10 on provided labeled data.
        train_data: list of {"query": ..., "relevant_urls": [...]}
        """
        from collections import defaultdict

        recall_scores = []
        per_query = []

        for item in train_data:
            query = item["query"]
            relevant = set(item["relevant_urls"])

            recommendations = self.recommend(query, top_k=10)
            rec_urls = {r["url"] for r in recommendations}

            retrieved_relevant = len(relevant & rec_urls)
            recall = retrieved_relevant / len(relevant) if relevant else 0.0

            recall_scores.append(recall)
            per_query.append({
                "query": query[:80] + "...",
                "relevant": len(relevant),
                "retrieved_relevant": retrieved_relevant,
                "recall": round(recall, 4),
            })

        mean_recall = np.mean(recall_scores) if recall_scores else 0.0

        return {
            "mean_recall_at_10": round(float(mean_recall), 4),
            "per_query_results": per_query,
            "n_queries": len(train_data),
        }


# Global singleton
_recommender = None

def get_recommender() -> SHLRecommender:
    global _recommender
    if _recommender is None:
        _recommender = SHLRecommender()
    return _recommender


if __name__ == "__main__":
    r = get_recommender()
    test_queries = [
        "I am hiring for Java developers who can also collaborate effectively with my business teams.",
        "Looking to hire mid-level professionals who are proficient in Python, SQL and JavaScript.",
        "I am hiring for an analyst and wants to screen using Cognitive and personality tests",
    ]
    for q in test_queries:
        print(f"\nQuery: {q[:80]}...")
        results = r.recommend(q, top_k=5)
        for res in results:
            print(f"  [{', '.join(res['test_type'])}] {res['name']} ({res['duration']}min)")
