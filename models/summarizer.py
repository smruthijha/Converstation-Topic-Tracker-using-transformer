from transformers import pipeline


class TopicSummarizer:

    def __init__(self):
        self.summarizer = pipeline(
            "text2text-generation",
            model="google/flan-t5-small"
        )

    def generate_summary(self, sentences):

        conversation = " ".join(sentences)

        prompt = (
            "Summarize the following conversation "
            "in two short sentences. Preserve the "
            "main information:\n"
            + conversation
        )

        result = self.summarizer(
            prompt,
            max_new_tokens=80,
            do_sample=False
        )

        return result[0]["generated_text"]

    def generate_title(self, sentences):

        conversation = " ".join(sentences)

        prompt = (
            "Give a short topic title of 3 to 6 words "
            "for this conversation:\n"
            + conversation
        )

        result = self.summarizer(
            prompt,
            max_new_tokens=20,
            do_sample=False
        )

        return result[0]["generated_text"].strip()
