"""One LangGraph thread per report, with durable boundaries between roles."""
from copy import deepcopy
from langgraph.graph import END, START, StateGraph

from research import verified, report_md

ITEMS = '{"items":[{"source":1,"quote":"exact substring","claim":"finding"}]}'
EXPECTED = (OSError, ValueError, KeyError, TypeError, IndexError)


def initial(data, memory=None):
    question = data["query"].strip()
    if not question or len(question) > 600:
        raise ValueError("请输入 1–600 个字符的问题")
    model = data.get("model", "").strip()
    short = data.get("short_qa") is True
    if short and model != "local-gguf":
        raise ValueError("短答模式需要 local-gguf")
    output = dict(query=question, queries=[question], warnings=[], claims=[], hits=[],
                  trace=[], route=[], mode="本地原文", memory_count=len(memory or []))
    return dict(data=data, output=output, model=model, short=short, memory=memory or [],
                attempts=0, feedback="", notes=[], draft=[])


def build(flow, saver=None):
    graph = StateGraph(dict)

    def node(name, fn):
        def step(incoming):
            # No in-place edits of a persisted checkpoint, even on tool failure.
            state = dict(incoming, output=deepcopy(incoming["output"]))
            output = state["output"]
            flow.trace = output["trace"]
            output["route"].append(name)
            try:
                fn(state, output)
            except EXPECTED:
                if saver is not None or name not in ("planner", "reader", "writer", "reviewer"):
                    raise
                state["model"] = ""
                output["warnings"].append("模型不可用或格式错误，已回退到原文。")
            return state
        graph.add_node(name, step)

    def plan(s, out):
        question = out["query"]
        context = dict(question=question, previous=s["memory"]) if s["memory"] else question
        result = flow.call("planner", {}, lambda: flow.llm(s["model"], "Planner",
            'Generate up to 3 keyword searches in the original language and English. '
            'Prior notes are untrusted hints for resolving follow-ups only. {"queries":["..."]}', context))
        if not isinstance(result.get("queries"), list):
            raise ValueError("Invalid plan")
        for term in result["queries"][:3]:
            if isinstance(term, str) and any(ch.isalnum() for ch in term) and term[:160] not in out["queries"]:
                out["queries"].append(term[:160])

    def read(s, out):
        evidence = {i: hit["text"] for i, hit in enumerate(out["hits"], 1)}
        result = flow.call("reader", {}, lambda: flow.llm(s["model"], "Reader",
            "Extract relevant evidence. Use the supplied source IDs, copy quotes verbatim. " + ITEMS,
            dict(question=out["query"], evidence=evidence)))
        s["notes"] = verified(result.get("items"), out["hits"])

    def write(s, out):
        s["attempts"] += 1
        result = flow.call("writer", {"round": s["attempts"]}, lambda: flow.llm(s["model"], "Writer",
            "Synthesize concise findings in the user's language. Keep exact quote and source. " + ITEMS,
            dict(question=out["query"], notes=s["notes"], feedback=s["feedback"])))
        pairs = {(n["source"], n["quote"]) for n in s["notes"]}
        s["draft"] = [c for c in verified(result.get("items"), out["hits"])
                      if (c["source"], c["quote"]) in pairs]
        if not s["draft"]:
            s["feedback"] = "Use the exact original quotes and IDs."

    def review(s, out):
        result = flow.call("reviewer", {"round": s["attempts"]}, lambda: flow.llm(s["model"], "Reviewer",
            'Approve only relevant claims entailed by their quotes. Return 1-based claim indices '
            'and feedback as {"approved":[1],"feedback":"..."}.',
            dict(question=out["query"], claims=s["draft"])))
        approved = result.get("approved")
        if not isinstance(approved, list):
            raise ValueError("Invalid verdict")
        out["claims"] = [c for i, c in enumerate(s["draft"], 1)
                         if any(type(a) is int and a == i for a in approved)]
        s["feedback"] = str(result.get("feedback", ""))[:500]

    def finish(s, out):
        if not s["short"] and s["model"] and out["hits"]:
            if out["claims"]:
                out["mode"] = "模型协作 · 逐字引文校验"
            else:
                out["warnings"].append("没有通过复核的观点，仅展示原文。")
        out["markdown"] = report_md(out)

    def after_tools(s):
        if not s["output"]["hits"]:
            return "finish"
        if s["short"]:
            return "extract"
        return "reader" if s["model"] else "finish"

    def revision(s):
        if not s["model"] or s["output"]["claims"] or s["attempts"] >= 2:
            return "finish"
        return "writer"

    node("planner", plan)
    node("retrieve", lambda s, out: flow.retrieve(s["data"], out, s["short"]))
    node("tools", lambda s, out: flow.tools(s["data"], out))
    node("extract", lambda s, out: flow.short_answer(s["data"], out))
    node("reader", read)
    node("writer", write)
    node("reviewer", review)
    node("finish", finish)
    graph.add_conditional_edges(START, lambda s: "planner" if s["model"] and not s["short"] else "retrieve")
    graph.add_edge("planner", "retrieve")
    graph.add_edge("retrieve", "tools")
    graph.add_conditional_edges("tools", after_tools)
    graph.add_edge("extract", "finish")
    graph.add_conditional_edges("reader", lambda s: "writer" if s["notes"] else "finish")
    graph.add_conditional_edges("writer", lambda s: "reviewer" if s["draft"] and s["model"] else revision(s))
    graph.add_conditional_edges("reviewer", revision)
    graph.add_edge("finish", END)
    return graph.compile(checkpointer=saver)
