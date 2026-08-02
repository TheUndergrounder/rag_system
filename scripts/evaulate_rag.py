import json
from pathlib import Path
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_relevancy, context_precision
from src.config import LLM_MODEL_PATH, DEVICE
from src.embedding_manager import get_embedder
from src.rag_processor import RAGProcessor
from src.intent_classifier import init_classifier

# Загружаем процессор
embedder = get_embedder(device=DEVICE)
init_classifier(embedder)
processor = RAGProcessor(embedder=embedder, llm_model_path=LLM_MODEL_PATH)

test_questions = [
    "Какие три основных типа процессов выделяются в проектном менеджменте?",
    "Что представляет собой жизненный цикл проекта и на какие элементы он обычно делится?",
    "В чем заключается различие между процессами инициации и планирования?",
    "Что входит в выходы процесса планирования содержания проекта?",
    "Что такое «корректирующее действие» и чем оно отличается от «предупреждающего действия»?",
    "Какие выходы должны быть получены в процессе завершения проекта?",
    "Что является целью процесса организации исполнения проекта?",
    "Какова основная цель управления портфелем проектов?",
    "Какие роли должны быть определены при управлении портфелем проектов?",
    "Какие процессы входят в группу процессов формирования портфеля проектов?",
    "Что является целью процесса расстановки приоритетов компонентов портфеля?",
    "В чем заключается процесс управления изменениями портфеля проектов?",
    "Какие роли должны быть определены в организационной структуре управления программой?",
    "Что является целью процесса разработки расписания программы?",
    "Какие основные выходы предусмотрены процессом организационного планирования программы?",
    "Что является целью процесса приемки результатов проектов и организации использования выгод?",
    "Какие действия включает в себя процесс завершения программы?"
]

# Готовим датасет
data = {"question": [], "answer": [], "contexts": []}
for q in test_questions:
    result = processor.process(q)
    data["question"].append(q)
    data["answer"].append(result["answer"])
    data["contexts"].append([doc["content"] for doc in result.get("sources", [])])

dataset = Dataset.from_dict(data)

from langchain_community.llms import HuggingFacePipeline
from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer

model_path = str(LLM_MODEL_PATH)
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    device_map="auto" if DEVICE == "cuda" else "cpu",
    trust_remote_code=True
)
pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=512,
    temperature=0.0,
    do_sample=False,
)
llm = HuggingFacePipeline(pipeline=pipe)

# Оценка
metrics = [faithfulness, answer_relevancy, context_relevancy, context_precision]
scores = evaluate(dataset, metrics=metrics, llm=llm)

# Сохраняем результаты
result_path = Path("metrics/ragas_scores.json")
result_path.parent.mkdir(exist_ok=True)
with open(result_path, "w", encoding="utf-8") as f:
    json.dump(scores, f, indent=2, ensure_ascii=False)

print("Оценка RAGAS завершена:")
for k, v in scores.items():
    print(f"{k}: {v:.4f}")