import json
from pathlib import Path

IN_TRAIN = Path("outputs/mindlayer_v2b_train.jsonl")
IN_VAL   = Path("outputs/mindlayer_v2b_val.jsonl")

OUT_DIR = Path("outputs/mlx_v2")
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_TRAIN = OUT_DIR / "train.jsonl"
OUT_VAL   = OUT_DIR / "valid.jsonl"

def convert_line(obj):
    instr = obj.get("instruction","").strip()
    inp = obj.get("input","").strip()
    out = obj.get("output","").strip()
    prompt = instr + ("\n\n" + inp if inp else "")
    return {"prompt": prompt, "completion": out}

def convert(in_path, out_path):
    n = 0
    with in_path.open("r", encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            obj = json.loads(line)
            fout.write(json.dumps(convert_line(obj), ensure_ascii=False) + "\n")
            n += 1
    print(f"Wrote {n} -> {out_path}")

if __name__ == "__main__":
    convert(IN_TRAIN, OUT_TRAIN)
    convert(IN_VAL, OUT_VAL)
