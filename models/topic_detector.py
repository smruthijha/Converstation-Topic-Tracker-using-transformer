
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


class TopicDetector:

    def __init__(self, threshold=0.45, window_size=2):
        self.threshold = threshold
        self.window_size = window_size

    def detect_topics(self, sentences, embeddings):

        if len(sentences) != len(embeddings):
            raise ValueError("Sentence and embedding counts differ.")

        n = len(sentences)

        if n < 2:
            return [sentences]

        boundaries = []

        for i in range(1, n):

            left_start = max(0, i - self.window_size)
            right_end = min(n, i + self.window_size)

            left_context = np.mean(
                embeddings[left_start:i], axis=0
            )

            right_context = np.mean(
                embeddings[i:right_end], axis=0
            )

            similarity = cosine_similarity(
                [left_context],
                [right_context]
            )[0][0]

            # A lower similarity indicates a possible topic shift.
            if similarity < self.threshold:
                boundaries.append(i)

        # Create topic segments.
        topics = []
        start = 0

        for boundary in boundaries:
            if boundary - start >= 2:
                topics.append(sentences[start:boundary])
                start = boundary

        if n - start >= 2:
            topics.append(sentences[start:n])
        elif topics:
            # Avoid creating a one-sentence topic.
            topics[-1].extend(sentences[start:n])
        else:
            topics.append(sentences[start:n])

        return topics
