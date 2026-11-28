
import re


def clean_text(text):
    """Clean unnecessary whitespace from conversation."""
    text = text.replace("\r\n", "\n")
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def split_sentences(text):
    """Split conversation into individual sentences."""
    text = clean_text(text)

    # Split at punctuation followed by whitespace
    sentences = re.split(r'(?<=[.!?])\s+', text)

    sentences = [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]

    return sentences


def preprocess_conversation(text):
    """Complete preprocessing pipeline."""
    if not text or not text.strip():
        raise ValueError("Conversation cannot be empty.")

    sentences = split_sentences(text)

    if len(sentences) < 2:
        raise ValueError(
            "Please provide at least two sentences."
        )

    return sentences
