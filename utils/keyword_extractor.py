
from sklearn.feature_extraction.text import TfidfVectorizer


def extract_keywords(sentences, top_n=5):

    text = " ".join(sentences)

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=100
    )

    try:
        matrix = vectorizer.fit_transform([text])

        scores = matrix.toarray()[0]
        words = vectorizer.get_feature_names_out()

        ranked = sorted(
            zip(words, scores),
            key=lambda x: x[1],
            reverse=True
        )

        return [
            word for word, score in ranked[:top_n]
        ]

    except ValueError:
        return []
