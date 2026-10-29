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
    prompt = f"""You are an expert on GOST standards, specifications, and project management.

Below are the documents that contain information for answering the user's question.

{context}

User question: {query}

Instructions:
1. Answer briefly and to the point (2-4 sentences)
2. Use ONLY the information from the provided documents
3. If the documents do not contain an exact answer, say: "Information not found in the provided documents"
4. If the documents contain a partial answer - give it and clearly state what exactly is missing.
5. At the end of the answer, always list the sources in the format [document number], only document numbers; do not write "Source:" or anything similar
6. Do not add any information of your own
7. Do NOT invent clause, section, table, or GOST date numbers that are not present in the provided documents. Refer only to what is explicitly present in the text above.
8. Cite [N] ONLY those documents whose information you actually used in the answer.

List of available sources:
{citations_text}

Answer:"""

    return prompt

def get_general_response(query: str) -> str:
    prompt = f"""The user asked a question unrelated to GOST standards.
    Reply politely, explain that you only help with questions about standards, and suggest asking a specific question.

    Question: {query}

    Answer:"""
    return prompt
