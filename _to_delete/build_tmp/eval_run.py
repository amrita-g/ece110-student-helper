
# ---------- running a configuration ----------

def build(name, qwen, searcher):
    """Returns ask(question, lab) -> (reply, sources, route) for this configuration."""
    if name == "no_rag":
        def ask(question, lab):
            return qwen.answer([{"role": "user", "content": f"ECE 110 Lab {lab} question: {question}"}]), [], "NO_RAG"
        return ask
    if name == "rag_only":
        def ask(question, lab):
            passages = searcher.search(question, lab, mode="hybrid", top_k=5, log=False)
            user = f"Current lab: {lab}\n\nPASSAGES:\n{format_passages(passages)}\n\nQUESTION: {question}\nANSWER:"
            return qwen.answer([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]), \
                passages, "RAG_ONLY"
        return ask
    options = {"answerable": (lambda *a: True)} if name == "assistant_no_gate" else {}
    assistant = ManualAssistant(generate=qwen.answer, classify=qwen.classify, searcher=searcher, **options)

    def ask(question, lab):
        assistant.reset()   # every test question is a fresh conversation
        reply = assistant.ask(question, lab)
        return reply.answer, reply.sources, reply.route
    return ask


def run(name, rows, out_dir, qwen, searcher):
    print(f"\n=== {name} ===", flush=True)
    ask = build(name, qwen, searcher)
    out_rows = []
    for n, row in enumerate(rows, 1):
        started = time.perf_counter()
        try:
            reply, sources, route = ask(row["question"], row["current_lab"])
        except RuntimeError as error:   # a model error counts as a failed answer, and is recorded
            reply, sources, route = f"ERROR: {error}", [], "ERROR"
        seconds = round(time.perf_counter() - started, 2)
        result = {
            "id": row["id"], "lab": row["current_lab"], "category": row["category"],
            "expected_behavior": row["expected_behavior"], "seen_in_training": int(bool(row.get("seen_in_training"))),
            "question": row["question"], "reference_answer": row.get("reference_answer", ""),
            "reply": reply, "route": route, "seconds": seconds,
            "fallback": int(route == NOT_COVERED), "guarded": int(route == GRADED_WORK),
            "sources": " | ".join(f"{s['source'].split('/')[-1]} p{s['page']} {s.get('section', '')}" for s in sources),
            **score(row, reply, sources), "human_pass": "", "notes": "",
        }
        out_rows.append(result)
        print(f"[{n}/{len(rows)}] {row['id']} {route:11} {'PASS' if result['auto_pass'] else 'fail'}  {seconds}s", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"{name}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(out_rows)


# ---------- summary ----------

