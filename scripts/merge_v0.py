import csv, json, random
from pathlib import Path

random.seed(42)

OUT_DIR = Path("outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Existing SQuAD JSONL created earlier
SQUAD_TRAIN = OUT_DIR / "mindlayer_train.jsonl"
SQUAD_VAL = OUT_DIR / "mindlayer_val.jsonl"

GO_DIR = Path("datasets/raw/goemotions/data")
GO_TRAIN_TSV = GO_DIR / "train.tsv"
GO_DEV_TSV = GO_DIR / "dev.tsv"
EMOTIONS_TXT = GO_DIR / "emotions.txt"

V0_TRAIN = OUT_DIR / "mindlayer_v0_train.jsonl"
V0_VAL = OUT_DIR / "mindlayer_v0_val.jsonl"

INSTR_EMO = "Identify the emotions in the text. Return a comma-separated list of emotion labels."

def read_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        content = f.read()
        # Handle case where file has literal "\n" (backslash-n) between JSON objects
        # instead of actual newlines. This happens when "\\n" was written instead of "\n"
        
        # Check if file has literal "\n" separators (malformed JSONL)
        if "}\\n{" in content:
            # Split by literal "\n" between JSON objects
            parts = content.split("}\\n{")
            for i, part in enumerate(parts):
                if i == 0:
                    part = part + "}"
                elif i == len(parts) - 1:
                    part = "{" + part
                else:
                    part = "{" + part + "}"
                part = part.strip()
                if part:
                    try:
                        rows.append(json.loads(part))
                    except json.JSONDecodeError:
                        continue
        elif "}{" in content and content.count("\n") < 10:
            # All JSON objects on one line without separators
            parts = content.split("}{")
            for i, part in enumerate(parts):
                if i == 0:
                    part = part + "}"
                elif i == len(parts) - 1:
                    part = "{" + part
                else:
                    part = "{" + part + "}"
                part = part.strip()
                if part:
                    try:
                        rows.append(json.loads(part))
                    except json.JSONDecodeError:
                        continue
        else:
            # Normal JSONL format - one JSON per line
            for line in content.split("\n"):
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
    return rows

def load_emotion_labels():
    # emotions.txt: one label per line, index = label id
    labels = []
    with EMOTIONS_TXT.open("r", encoding="utf-8") as f:
        for line in f:
            lab = line.strip()
            if lab:
                labels.append(lab)
    return labels

def parse_goemotions_tsv(tsv_path: Path, label_names):
    """
    GoEmotions TSV format commonly:
      text<TAB>label_ids (comma-separated) [<TAB>... optional columns]
    We'll read first 2 columns robustly.
    """
    rows = []
    with tsv_path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        for i, parts in enumerate(reader):
            if not parts:
                continue
            text = parts[0].strip()
            if len(parts) < 2:
                continue
            label_str = parts[1].strip()

            # label ids can be like "27, 4, 10" or "27,4,10"
            ids = []
            for tok in label_str.replace(" ", "").split(","):
                if tok == "":
                    continue
                if tok.isdigit():
                    ids.append(int(tok))

            # Map ids -> labels
            labs = []
            for lid in ids:
                if 0 <= lid < len(label_names):
                    labs.append(label_names[lid])

            # Keep top 1–3 labels to reduce noise
            labs = labs[:3] if labs else ["neutral"]

            rows.append({
                "id": f"goemotions::{tsv_path.stem}::{i}",
                "task": "emotion",
                "instruction": INSTR_EMO,
                "iut": text,
                "output": ", ".join(labs)
            })
    return rows

def write_jsonl(path: Path, rows):
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def main():
    if not SQUAD_TRAIN.exists() or not SQUAD_VAL.exists():
        raise FileNotFoundError("Missing SQuAD outputs. Run scripts/build_dataset.py first.")

    if not GO_TRAIN_TSV.exists() or not GO_DEV_TSV.exists() or not EMOTIONS_TXT.exists():
        raise FileNotFoundError("Missing GoEmotions files in datasets/raw/goemotions/data")

    squad_train = read_jsonl(SQUAD_TRAIN)
    squad_val = read_jsonl(SQUAD_VAL)

    label_names = load_emotion_labels()
    emo_train = parse_goemotions_tsv(GO_TRAIN_TSV, label_names)
    emo_val = parse_goemotions_tsv(GO_DEV_TSV, label_names)

    # Balance sizes for v0 (keep it light)
    MAX_EMO_TRAIN = 10000
    MAX_EMO_VAL = 1000
    random.shuffle(emo_train)
    random.shuffle(emo_val)
    emo_train = emo_train[:MAX_EMO_TRAIN]
    emo_val = emo_val[:MAX_EMO_VAL]

    v0_train = squad_train + emo_train
    v0_val = squad_val + emo_val
    random.shuffle(v0_train)
    random.shuffle(v0_val)

    write_jsonl(V0_TRAIN, v0_train)
    write_jsonl(V0_VAL, v0_val)

    print("Done")
    print("SQuAD train/val:", len(squad_train), len(squad_val))
    print("Emotion train/val:", len(emo_train), len(emo_val))
    print("V0 train/val:", len(v0_train), len(v0_val))
    print("Wrote:", V0_TRAIN, V0_VAL)

if __name__ == "__main__":
    main()
