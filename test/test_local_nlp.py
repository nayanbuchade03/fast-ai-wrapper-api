from app.services.local_nlp import LocalNLPService


def test_local_nlp_sentiment_classification():
    nlp = LocalNLPService()

    pos = nlp.predict("The caching layer drastically reduced latency and improved throughput.")
    neg = nlp.predict("Frequent database timeouts caused severe service degradation and crashes.")
    neu = nlp.predict("The batch job runs every night at midnight UTC.")

    assert pos["sentiment"] == "Positive"
    assert 0.0 <= pos["confidence_score"] <= 1.0
    assert pos["keywords"] is None

    assert neg["sentiment"] == "Negative"
    assert 0.0 <= neg["confidence_score"] <= 1.0

    assert neu["sentiment"] == "Neutral"
    assert 0.0 <= neu["confidence_score"] <= 1.0


def test_local_nlp_keyword_extraction_respects_top_k():
    nlp = LocalNLPService()
    text = "The enterprise database deployment improved latency and throughput across regions."

    result = nlp.predict(text, include_keywords=True, top_k=3)

    assert result["keywords"] is not None
    assert 1 <= len(result["keywords"]) <= 3
    assert all(isinstance(kw, str) for kw in result["keywords"])


def test_local_nlp_handles_unseen_vocabulary():
    nlp = LocalNLPService()
    result = nlp.predict("Quantum hyperdrive flux capacitor calibrated.", include_keywords=True, top_k=2)

    assert result["sentiment"] in {"Positive", "Neutral", "Negative"}
    assert result["keywords"] is not None
    assert len(result["keywords"]) == 2