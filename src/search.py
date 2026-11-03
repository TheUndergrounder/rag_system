def make_prompt(results, query, max_docs=3, include_scores=False):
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

        block = f"""<DOCUMENT id="{i}">
<SOURCE>{source}</SOURCE>
<SECTION>{heading}</SECTION>
<TYPE>{doc_type}</TYPE>
<CONTENT>
{doc.page_content}
</CONTENT>
</DOCUMENT>"""
        context_blocks.append(block)

    context = "\n\n".join(context_blocks)
    citations_text = "\n".join(citations)

    # Main prompt with instructions
    prompt = f"""You are an expert on university admissions and international student programs.

    Below are documents that contain information to answer the user's question.

    {context}

    User's question: {query}

    Instructions:
    1. Answer concisely and to the point (2-4 sentences).
    2. Use ONLY the information from the provided documents.
    3. If the documents do not contain an exact answer, say: "The information was not found in the provided documents."
    4. If there is a partial answer, provide it and clearly state what is missing.
    5. At the end of the answer, cite sources in the format [document number], only the numbers, do not write "Source:" or similar.
    6. Do not add information on your own.
    7. Do NOT invent deadlines, fees, program names, or requirements that are not present in the documents above. Reference only what is explicitly present in the text.
    8. Cite [N] ONLY for documents whose information you actually used in the answer.

    Available sources:
    {citations_text}

    Answer:"""

    return prompt

def get_general_response(query: str) -> str:
    prompt = f"""The user asked a question that is not related to university admissions.
    Respond politely, explain that you only help with questions about admissions to Beijing Institute of Technology, and suggest asking a specific question.

    Question: {query}

    Answer:"""
    return prompt
