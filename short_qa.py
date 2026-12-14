"""Evidence-constrained extractive QA shared by the UI and the benchmark."""
from local_model import generate


def extract_answer(question, passages, *, legacy=False):
    if not passages:
        return {"answer": "", "source": 0}
    if legacy:
        result = generate("Extract", (
            'Answer the question only from the numbered passages. Output {"answer":"shortest exact '
            'span copied from one passage","source":1}. Source is the 1-based passage number. '
            'If the subject, relation or date does not match, or evidence is insufficient, '
            'return {"answer":"","source":0}. Do not guess or paraphrase.'),
            {"question": question, "passages": dict(enumerate(passages[:2], 1))})
    else:
        result = generate("Evidence", (
            "Decide whether a passage explicitly answers the exact question. "
            "First choose source 0 if neither answers, 1 for passage one or 2 for passage two. "
            "Check the question's assumptions, subject, negation and direction of comparison. "
            "A related topic alone is insufficient. Source 0 requires an empty answer. "
            "Otherwise copy the shortest answer from that passage, without a full sentence. "
            'Example: Passage 1: Lee opened a cafe in 2010. Question: When did Lee close it? '
            'Return {"source":0,"answer":""}. Question: When did Lee open it? '
            'Return {"source":1,"answer":"2010"}.'),
            {"passages": dict(enumerate(passages[:2], 1)), "question": question})
    if not isinstance(result.get("answer"), str) or type(result.get("source")) is not int:
        raise ValueError("Malformed answer")
    return result


def grounded(result, passages):
    source = result["source"]
    answer = result["answer"].strip()
    return (type(source) is int and 1 <= source <= min(2, len(passages))
            and bool(answer) and answer in passages[source - 1])
