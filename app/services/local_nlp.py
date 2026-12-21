import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

_SEED_CORPUS: list[tuple[str, str]] = [
    # Positive
    ("The new enterprise deployment strategy drastically reduced latency.", "Positive"),
    ("System throughput improved by forty percent after database indexing.", "Positive"),
    ("Customers love the responsive interface and fast search results.", "Positive"),
    ("Our automated pipeline works reliably with zero downtime this quarter.", "Positive"),
    ("Excellent API documentation and smooth integration experience.", "Positive"),
    ("The caching layer cut response times from seconds to milliseconds.", "Positive"),
    ("Revenue and user retention both exceeded our quarterly targets.", "Positive"),
    ("Clean architecture made onboarding new engineers effortless.", "Positive"),
    ("Model accuracy increased significantly after feature engineering.", "Positive"),
    ("Great customer support resolved the production issue immediately.", "Positive"),
    ("The refactored service is scalable, resilient, and easy to maintain.", "Positive"),
    ("Deployment succeeded ahead of schedule with outstanding benchmarks.", "Positive"),
    # Neutral
    ("The batch job runs every night at midnight UTC.", "Neutral"),
    ("Version two of the API accepts JSON payloads over HTTPS.", "Neutral"),
    ("The report summarizes monthly active users across three regions.", "Neutral"),
    ("We migrated the configuration variables into an environment file.", "Neutral"),
    ("The meeting is scheduled for Thursday afternoon in the main room.", "Neutral"),
    ("Data is stored in partitioned Parquet files on cloud storage.", "Neutral"),
    ("The service listens on port eight thousand inside the container.", "Neutral"),
    ("Users can request up to fifteen keywords per API call.", "Neutral"),
    ("The dataset contains fifty thousand rows and twelve columns.", "Neutral"),
    ("Standard HTTP status codes are returned for all endpoints.", "Neutral"),
    ("The pipeline extracts records from the source table and loads them.", "Neutral"),
    ("Documentation covers installation, configuration, and testing steps.", "Neutral"),
    # Negative
    ("Frequent database timeouts caused severe service degradation.", "Negative"),
    ("The application crashed under moderate concurrent traffic.", "Negative"),
    ("High memory consumption led to out-of-memory container restarts.", "Negative"),
    ("Customers complained about slow load times and broken checkout flows.", "Negative"),
    ("Missing input validation exposed unhandled server errors.", "Negative"),
    ("The deployment failed due to misconfigured network permissions.", "Negative"),
    ("Latency spiked dramatically after the latest release.", "Negative"),
    ("Poor error messages made debugging the pipeline extremely difficult.", "Negative"),
    ("Data corruption occurred when concurrent writes collided.", "Negative"),
    ("The third-party API is unreliable and drops connections frequently.", "Negative"),
    ("Security audit flagged critical vulnerabilities in outdated packages.", "Negative"),
    ("Response quality degraded and hallucinated incorrect facts.", "Negative"),
]


class LocalNLPService:
    """Offline NLP engine backed by TF-IDF vectorization and Logistic Regression."""

    def __init__(self) -> None:
        texts = [item[0] for item in _SEED_CORPUS]
        labels = [item[1] for item in _SEED_CORPUS]

        self.classifier_vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
        )
        X_train = self.classifier_vectorizer.fit_transform(texts)

        self.classifier = LogisticRegression(C=3.0, max_iter=500, random_state=42)
        self.classifier.fit(X_train, labels)

        self.keyword_vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9_-]{2,}\b",
        )
        self.keyword_vectorizer.fit(texts)

    def predict(
        self,
        text: str,
        include_keywords: bool = False,
        top_k: int = 5,
    ) -> dict:
        features = self.classifier_vectorizer.transform([text])
        probabilities = self.classifier.predict_proba(features)[0]
        best_idx = int(np.argmax(probabilities))

        sentiment = str(self.classifier.classes_[best_idx])
        confidence = round(float(probabilities[best_idx]), 4)

        keywords = self.extract_keywords(text, top_k=top_k) if include_keywords else None
        return {
            "sentiment": sentiment,
            "confidence_score": confidence,
            "keywords": keywords,
        }

    def extract_keywords(self, text: str, top_k: int = 5) -> list[str]:
        tfidf_vector = self.keyword_vectorizer.transform([text])
        feature_names = self.keyword_vectorizer.get_feature_names_out()
        scores = tfidf_vector.toarray()[0]

        nonzero_indices = np.where(scores > 0)[0]
        if len(nonzero_indices) > 0:
            sorted_indices = nonzero_indices[np.argsort(scores[nonzero_indices])[::-1]]
            candidates = [str(feature_names[i]) for i in sorted_indices]
        else:
            analyzer = self.keyword_vectorizer.build_analyzer()
            seen: set[str] = set()
            candidates = []
            for token in analyzer(text):
                if token not in seen:
                    seen.add(token)
                    candidates.append(token)

        selected: list[str] = []
        for term in candidates:
            if any(term != existing and term in existing for existing in selected):
                continue
            selected.append(term)
            if len(selected) >= top_k:
                break

        return selected