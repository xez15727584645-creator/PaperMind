"""Evidence-constrained extractive QA shared by the UI and the benchmark."""
import re

from local_model import generate


def precise_answer(question, passages):
    chinese = bool(re.search(r"[一-鿿]", question))
    if chinese:
        instruction = (
            "只依据编号段落做科研抽取问答。先核对研究对象、方法、指标、条件、单位和统计量。"
            "缺少所问条件、原文仅提到相近指标或问题前提不成立时，source填0，answer填空字符串。"
            "证据充分时source填实际段落编号，answer逐字复制能回答问题的最短片段。"
            "保留百分号、计量单位和大于小于等限定；问题已给出量词时可只答数字。"
            "例如原文说平均耗时8秒，问最大耗时则拒答，问平均耗时答8秒。"
        )
    else:
        instruction = (
            "Answer only when a passage explicitly establishes every premise. "
            "Check who did what to whom, the dates, quantity, qualifiers and polarity. "
            "For a false premise or a missing fact set source to 0 and answer to an empty string. "
            "Otherwise select passage 1 or 2 and copy the shortest exact answer span, preserving units. "
            "Example: a reported mean cannot establish a maximum."
        )
    return generate("Evidence", instruction, {"question": question,
                    "passages": dict(enumerate(passages[:2], 1))})


def verify_support(question, passages, result):
    if not grounded(result, passages):
        return False
    instruction = (
        "Check whether the cited passage alone entails that this exact answer resolves the question. "
        "Reject wrong entities, unsupported presuppositions, missing conditions, inverted relations, "
        "mismatched statistics or units. A copied but unrelated phrase is insufficient. "
        "Return supported as a JSON boolean."
    )
    verdict = generate("Support", instruction, {"question": question, "candidate": result["answer"],
                       "passage": passages[result["source"] - 1]})
    if type(verdict.get("supported")) is not bool:
        raise ValueError("Invalid verification response")
    return verdict["supported"]



def extract_answer(question, passages, *, legacy=False, precise=False):
    if not passages:
        return {"answer": "", "source": 0}
    if precise:
        result = precise_answer(question, passages)
    elif legacy:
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
