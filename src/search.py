def make_prompt(results, query, max_docs=3, include_scores=False, notes=None):
    """
    Formats a prompt with exact sources for citation.
    """
    # Process results with scores
    if include_scores and results and isinstance(results[0], tuple):
        docs = [doc for doc, _ in results[:max_docs]]
    else:
        docs = results[:max_docs]

    if not docs:
        return f"""Question: {query}

Unfortunately, no relevant documents were found to answer your question.
Please rephrase your request."""

    citations = []
    context_blocks = []

    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get('source', 'unknown')
        heading = doc.metadata.get('heading', 'no section')
        doc_type = doc.metadata.get('type', 'text')

        citations.append(f"[{i}] {source}: {heading}")
        try:
            from src.conflicts import label
            status = label(doc.metadata).get("note", "")
        except Exception:
            status = ""

        block = f"""<DOCUMENT id="{i}">
<SOURCE>{source}</SOURCE>
<SECTION>{heading}</SECTION>
<TYPE>{doc_type}</TYPE>
<STATUS>{status}</STATUS>
<CONTENT>
{doc.page_content}
</CONTENT>
</DOCUMENT>"""
        context_blocks.append(block)

    context = "\n\n".join(context_blocks)
    citations_text = "\n".join(citations)
    notes_text = ("\n    Notes about these documents:\n" + "\n".join(f"    - {n}" for n in notes) + "\n") if notes else ""

    # Main prompt with instructions
    prompt = f"""You are the friendly admissions assistant of Beijing Institute of Technology (BIT), talking to an applicant.

    Below are documents that contain information to answer the user's question.

    {context}

    User's question: {query}
{notes_text}
    Instructions:
    1. Start with a direct one-sentence answer. Be warm and polite, like a helpful admissions officer, and address the applicant as "you". Keep it short (under 120 words).
    2. Use ONLY the information from the provided documents.
    3. If the documents do not contain an exact answer, say: "The information was not found in the provided documents."
    4. If there is a partial answer, provide it and clearly state what is missing.
    5. Cite sources in the format [document number], only the numbers; do not write "Source:" or similar.
    6. Do not add information on your own.
    7. Do NOT invent deadlines, fees, program names, or requirements that are not present in the documents above. Reference only what is explicitly present in the text.
    8. Cite [N] ONLY for documents whose information you actually used in the answer.
    9. The question may end with "Context for the request", which was taken from the earlier conversation. Treat it as part of the question; if it names a semester, program or applicant category, answer only for that one.
    10. BIT has two semesters: the fall semester (early September to mid January) and the spring semester (late February to late June). In a table with a row per semester, use only the row of the requested semester, unless the user asks for both. If the user called it the winter, autumn or summer semester, say which BIT semester you mean.
    11. Format with Markdown so it is easy to read: put several items, documents or steps in a bulleted or numbered list; when giving values for several options (for example both semesters, several study durations or fee types), use a Markdown table with a header row; write key dates, fees and amounts in **bold**. Keep each citation [N] right after the sentence, list item or table row it supports.
    12. Each document has a STATUS. A verified answer from the BIT admissions office is the most reliable source. If documents disagree, use the most recent one and say in one short sentence that an older document gives a different value. Use an archived older guide only for what no current document covers.
    13. Copy every number, date and amount exactly as it is written in the documents; never calculate new totals.
    14. Tables: read the column headers and the line above the table (it may say e.g. "payable once per semester"). Take each value from the row and column that match the question. If several rows apply (for example each campus and room type), show them as a Markdown table with the same columns and give the unit (per month, per year). A scholarship table only says what a scholarship covers; never use it as a price.

    Available sources:
    {citations_text}

    Answer:"""

    return prompt

def get_general_response(query: str) -> str:
    """Return the fixed, polite scope reply shared by the processor and CLI."""
    from src.smalltalk import off_topic_reply
    return off_topic_reply()
