import json, re
from pathlib import Path

IN_TRAIN = Path("outputs/mindlayer_v2_train.jsonl")
IN_VAL   = Path("outputs/mindlayer_v2_val.jsonl")

OUT_TRAIN = Path("outputs/mindlayer_v2b_train.jsonl")
OUT_VAL   = Path("outputs/mindlayer_v2b_val.jsonl")

def to_bullets(text):
    t = str(text).strip()
    # Split on common separators
    parts = re.split(r"\n+| • | \\* | \\- | \\. ", t)
    parts = [p.strip() for p in parts if p.strip()]
    parts = parts[:5]
    return "\n".join([f"- {p}" for p in parts]) if parts else t

def convert(in_path, out_path):
    out = []
    with in_path.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("task") == "summarization":
                r["output"] = to_bullets(r.get("output",""))
            out.append(r)
    with out_path.open("w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("Wrote", out_path, "rows:", len(out))

if __name__ == "__main__":
    convert(IN_TRAIN, OUT_TRAIN)
    convert(IN_VAL, OUT_VAL)
