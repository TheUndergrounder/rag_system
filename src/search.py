def make_prompt(results, query):
    """
    Форматирует с указанием точных источников для цитирования.
    """
    citations = []
    context_blocks = []
    
    for i, doc in enumerate(results, 1):
        source = doc.metadata['source']
        heading = doc.metadata['heading']
        doc_type = doc.metadata['type']
        
        # Сохраняем информацию для цитирования
        citations.append(f"[{i}] {source}: {heading}")
        
        # Форматируем блок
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
    
    prompt = f"""Вопрос: {query}

Используй документы ниже для ответа. 
После ответа укажи источники в формате [номер документа].

Доступные документы:
{context}

Список источников:
{citations_text}

Ответ:"""
    
    return prompt