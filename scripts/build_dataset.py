import json, random
from pathlib import Path

random.seed(42)

SQUAD_DIR = Path("datasets/raw/squad")
OUT_DIR = Path("outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_JSON = SQUAD_DIR / "train-v1.1.json"
VAL_JSON = SQUAD_DIR / "dev-v1.1.json"

TRAIN_OUT = OUT_DIR / "mindlayer_train.jsonl"
VAL_OUT = OUT_DIR / "mindlayer_val.jsonl"

INSTR = (
    "Answer using only the provided context. "
    "If the answer is not present in the context, output exactly: NOT_IN_MEMORY."
)
def load_json(p: Path):
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)

def squad_to_rows(squad):
    rows = []
    for art in squad["data"]:
        for para in art["paragraphs"]:
            context = para["context"].strip()
            for qa in para["qas"]:
                qid = qa.get("id", "")
                question = qa["question"].strip()
                answers = qa.get("answers", [])
                answer_text = answers[0]["text"].strip() if answers else "NOT_IN_MEMORY"

                rows.append({
                    "id": f"squad::{qid}",
                    "task": "qa_grounded",
                    "instruction": INSTR,
                    "input": f"CONTEXT:\\n{context}\\n\\nQUESTION:\\n{question}",
                    "output": answer_text
                })
    return rows
def write_jsonl(path: Path, rows):
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def main():
    if not TRAIN_JSON.exists() or not VAL_JSON.exists():
        raise FileNotFoundError(
            f"Missing files. Expected: {TRAIN_JSON} and {VAL_JSON}. "
            f"Found: {[p.name for p in SQUAD_DIR.glob('*.json')]}"
        )

    train = load_json(TRAIN_JSON)
    val = load_json(VAL_JSON)

    train_rows = squad_to_rows(train)
    val_rows = squad_to_rows(val)

    random.shuffle(train_rows)
    random.shuffle(val_rows)

    MAX_TRAIN = 20000
    MAX_VAL = 2000
    train_rows = train_rows[:MAX_TRAIN]
    val_rows = val_rows[:MAX_VAL]

    write_jsonl(TRAIN_OUT, train_rows)
    write_jsonl(VAL_OUT, val_rows)

    print("Done")
    print("Train:", TRAIN_OUT, len(train_rows))
    print("Val:", VAL_OUT, len(val_rows))

if __name__ == "__main__":
    main()
