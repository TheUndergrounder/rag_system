def make_prompt(results, query, max_docs=3, include_scores=False):
    """
    Форматирует промпт с указанием точных источников для цитирования.
    """
    # Обработка результатов с оценками
    if include_scores and results and isinstance(results[0], tuple):
        docs = [doc for doc, _ in results[:max_docs]]
    else:
        docs = results[:max_docs]

    if not docs:
        return f"""Вопрос: {query}

К сожалению, не найдено релевантных документов для ответа на ваш вопрос.
Пожалуйста, переформулируйте запрос."""

    citations = []
    context_blocks = []

    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get('source', 'неизвестно')
        heading = doc.metadata.get('heading', 'без раздела')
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

    # Основной промпт с инструкциями
    prompt = f"""Ты — эксперт по ГОСТам, стандартам и управлению проектами.

Ниже приведены документы, которые содержат информацию для ответа на вопрос пользователя.

{context}

Вопрос пользователя: {query}

Инструкции:
1. Ответь кратко и по существу (2-4 предложения)
2. Используй ТОЛЬКО информацию из предоставленных документов
3. Если в документах нет точного ответа, скажи: "Информация не найдена в предоставленных документах"
4. Если в документах есть частичный ответ – дай его и чётко укажи, что именно отсутствует.
5. В конце ответа обязательно укажи источники в формате [номер документа], только номера документов, не пиши "Источник:" или что-то похожее
6. Не добавляй информацию от себя
7. НЕ придумывай номера пунктов, разделов, таблиц или дат ГОСТ, которых нет в приведённых документах. Ссылайся только на то, что явно присутствует в тексте выше.
8. Цитируй [N] ТОЛЬКО те документы, информацию из которых реально использовал в ответе.

Список доступных источников:
{citations_text}

Ответ:"""

    return prompt

def get_general_response(query: str) -> str:
    prompt = f"""Пользователь задал вопрос, не связанный с ГОСТами.
    Ответь вежливо, объясни, что ты помогаешь только с вопросами по стандартам, и предложи задать конкретный вопрос.
    
    Вопрос: {query}
    
    Ответ:"""
    return prompt