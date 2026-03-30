import json, random
from pathlib import Path

random.seed(42)

IN_TRAIN = Path("outputs/mindlayer_v1_train.jsonl")
IN_VAL   = Path("outputs/mindlayer_v1_val.jsonl")

OUT_TRAIN = Path("outputs/mindlayer_v2_train.jsonl")
OUT_VAL   = Path("outputs/mindlayer_v2_val.jsonl")

INSTR = "Answer using only the provided context. If the answer is not present in the context, output exactly: NOT_IN_MEMORY."

def read_jsonl(p):
    rows = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows

def write_jsonl(p, rows):
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def normalize_input(inp: str):
    # Inputs in the jsonl are stored with escaped newlines (\"\\n\").
    # Convert them to real newlines so the downstream checks work.
    return inp.replace("\\n", "\n")

def is_qa_row(r):
    inp = normalize_input(r.get("input",""))
    return "CONTEXT:\n" in inp and "\n\nQUESTION:\n" in inp

def extract_question(inp: str):
    inp = normalize_input(inp)
    return inp.split("\n\nQUESTION:\n", 1)[1].strip()

def extract_context(inp: str):
    inp = normalize_input(inp)
    return inp.split("\n\nQUESTION:\n", 1)[0].replace("CONTEXT:\n", "").strip()

def make_negative_pairs(rows, n):
    qa = [r for r in rows if is_qa_row(r)]
    if not qa:
        return []

    questions = [extract_question(r["input"]) for r in qa]
    random.shuffle(qa)
    random.shuffle(questions)

    neg = []
    for i in range(min(n, len(qa), len(questions))):
        context = extract_context(qa[i]["input"])
        q = questions[i]

        # avoid accidental true match by skipping if question looks related to context
        if q.lower() in context.lower():
            continue

        neg.append({
            "id": f"synthetic_not_in_memory::{i}",
            "task": "qa_grounded",
            "instruction": INSTR,
            "input": f"CONTEXT:\n{context}\n\nQUESTION:\n{q}",
            "output": "NOT_IN_MEMORY"
        })
    return neg

def main():
    train = read_jsonl(IN_TRAIN)
    val = read_jsonl(IN_VAL)

    neg_train = make_negative_pairs(train, n=8000)
    neg_val = make_negative_pairs(val, n=800)

    train2 = train + neg_train
    val2 = val + neg_val
    random.shuffle(train2)
    random.shuffle(val2)

    write_jsonl(OUT_TRAIN, train2)
    write_jsonl(OUT_VAL, val2)

    print("QA rows detected (train/val):", sum(is_qa_row(r) for r in train), sum(is_qa_row(r) for r in val))
    print("Added NOT_IN_MEMORY examples:")
    print("Train +", len(neg_train), "=", len(train2))
    print("Val   +", len(neg_val), "=", len(val2))

if __name__ == "__main__":
    main()
