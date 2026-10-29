import json
from pathlib import Path
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_relevancy, context_precision
from src.config import LLM_MODEL_PATH, DEVICE
from src.embedding_manager import get_embedder
from src.rag_processor import RAGProcessor
from src.intent_classifier import init_classifier

# Load the processor
embedder = get_embedder(device=DEVICE)
init_classifier(embedder)
processor = RAGProcessor(embedder=embedder, llm_model_path=LLM_MODEL_PATH)

test_questions = [
    "What are the three main process types distinguished in project management?",
    "What is the project life cycle and what elements is it usually divided into?",
    "What is the difference between initiating and planning processes?",
    "What is included in the outputs of the project scope planning process?",
    "What is a 'corrective action' and how does it differ from a 'preventive action'?",
    "What outputs must be produced in the project closing process?",
    "What is the purpose of the project execution organizing process?",
    "What is the main goal of project portfolio management?",
    "What roles must be defined in project portfolio management?",
    "Which processes belong to the portfolio formation process group?",
    "What is the purpose of the portfolio component prioritization process?",
    "What is the project portfolio change management process about?",
    "What roles must be defined in the program management organizational structure?",
    "What is the purpose of the program schedule development process?",
    "What main outputs are provided by the program organizational planning process?",
    "What is the purpose of the project results acceptance and benefits realization organizing process?",
    "What actions are included in the program closing process?"
]

# Prepare the dataset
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

# Evaluation
metrics = [faithfulness, answer_relevancy, context_relevancy, context_precision]
scores = evaluate(dataset, metrics=metrics, llm=llm)

# Save the results
result_path = Path("metrics/ragas_scores.json")
result_path.parent.mkdir(exist_ok=True)
with open(result_path, "w", encoding="utf-8") as f:
    json.dump(scores, f, indent=2, ensure_ascii=False)

print("RAGAS evaluation finished:")
for k, v in scores.items():
    print(f"{k}: {v:.4f}")
