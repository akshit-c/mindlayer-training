import json, random, glob
from pathlib import Path

random.seed(42)

OUT_DIR = Path("outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

V0_TRAIN = OUT_DIR / "mindlayer_v0_train.jsonl"
V0_VAL   = OUT_DIR / "mindlayer_v0_val.jsonl"

CSV_DIR = Path("datasets/raw/cnn_dailymail")
V1_TRAIN = OUT_DIR / "mindlayer_v1_train.jsonl"
V1_VAL   = OUT_DIR / "mindlayer_v1_val.jsonl"

INSTR_SUM = "Summarize the following text in 3 to 5 bullet points. Keep it factual."

def read_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def write_jsonl(path: Path, rows):
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def load_csv_rows():
    import pandas as pd
    csvs = glob.glob(str(CSV_DIR / "*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No CSV found in {CSV_DIR}")
    df = pd.read_csv(csvs[0])

    cols = [c.lower() for c in df.columns]
    # Try common column names
    def pick(col_candidates):
        for c in col_candidates:
            if c in cols:
                return df.columns[cols.index(c)]
        return None

    text_col = pick(["article", "text", "content", "body"])
    sum_col  = pick(["highlights", "summary", "abstract"])

    if not text_col or not sum_col:
        raise ValueError(f"Could not find text/summary columns. Found columns: {list(df.columns)}")

    rows = []
    for i, r in df[[text_col, sum_col]].dropna().iterrows():
        text = str(r[text_col]).strip()
        summ = str(r[sum_col]).strip()
        if len(text) < 200 or len(summ) < 20:
            continue
        rows.append({
            "id": f"cnn_dm::{i}",
            "task": "summarization",
            "instruction": INSTR_SUM,
            "input": text,
            "output": summ
        })
    return rows

def main():
    if not V0_TRAIN.exists() or not V0_VAL.exists():
        raise FileNotFoundError("Missing v0 outputs. You should have mindlayer_v0_train/val.jsonl")

    v0_train = read_jsonl(V0_TRAIN)
    v0_val = read_jsonl(V0_VAL)

    sum_rows = load_csv_rows()
    random.shuffle(sum_rows)

    # Keep v1 light for Mac training
    sum_train = sum_rows[:8000]
    sum_val = sum_rows[8000:9000]

    v1_train = v0_train + sum_train
    v1_val = v0_val + sum_val
    random.shuffle(v1_train)
    random.shuffle(v1_val)

    write_jsonl(V1_TRAIN, v1_train)
    write_jsonl(V1_VAL, v1_val)

    print("Done")
    print("v0 train/val:", len(v0_train), len(v0_val))
    print("sum train/val:", len(sum_train), len(sum_val))
    print("v1 train/val:", len(v1_train), len(v1_val))
    print("Wrote:", V1_TRAIN, V1_VAL)

if __name__ == "__main__":
    main()
