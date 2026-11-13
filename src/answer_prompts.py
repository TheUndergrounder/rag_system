"""Selected Qwen3 answer instructions for the optional source-aware pipeline."""

_DIRECT = ('Answer only from the passages. Be concise without omitting requested facts or essential '
 'conditions.\n'
 'Select the facts for the applicant category, campus, program and event in the question. Apply '
 'stated exceptions. For tables match row labels with column labels; keep units and periods.\n'
 'Give all requested list entries. Do not add course codes, dates or eligibility claims unless '
 'requested and supported.\n'
 'Use numeric citations such as [1]. If asked for a full form, include the matching whole-file '
 'download link below or copy a direct form URL exactly from the evidence.\n'
 'State missing information only for requested facts that are absent. Never append a refusal to '
 'a complete supported answer. If no fact answers the question, explicitly say it is not '
 'stated.\n'
 'Use history only to understand the latest question. Return one consistent final answer with no '
 'working notes.')


def make_answer_prompt(chunks, question, history=None):
    blocks = []
    for number, doc in enumerate(chunks, 1):
        source = doc.metadata.get("source", "unknown")
        links = " ; ".join("/download/" + part for part in source.split(" / "))
        blocks.append(f"[{number}] File: {source}\nSection: {doc.metadata.get('heading', '')}\nWhole-file download: {links}\n{doc.page_content}")
    history_text = "\n".join(f"{item['role']}: {item['content']}" for item in history or []) or "(none)"
    return (_DIRECT + "\n\nConversation history:\n" + history_text +
            "\n\nReference passages:\n" + "\n\n".join(blocks) +
            "\n\nLatest question: " + question + "\n\nFinal answer:")
