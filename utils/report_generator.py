
import pandas as pd


def generate_report(topic_results):

    records = []

    for topic in topic_results:
        records.append({
            "Topic Number": topic["topic_number"],
            "Topic Title": topic["title"],
            "Summary": topic["summary"],
            "Keywords": ", ".join(topic["keywords"]),
            "Sentence Count": len(topic["sentences"]),
            "Conversation": " ".join(topic["sentences"])
        })

    dataframe = pd.DataFrame(records)

    return dataframe.to_csv(index=False).encode("utf-8")
