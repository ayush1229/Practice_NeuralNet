import ast
import csv
import json
import re
from pathlib import Path

csv.field_size_limit(10_000_000)

INPUT_DIR = Path(r"T2SQL\Dataset")
OUTPUT_DIR = Path(r"data/processed")
INCLUDE_TYPES = True


def safe_parse_numpy_dict(text: str) -> dict:
    # Strip dtype=... inside array(...)
    cleaned = re.sub(r",\s*dtype=[a-zA-Z0-9_]+", "", text)
    # Replace array([...]) with ([...]) -> evaluates to a list
    cleaned = re.sub(r"\barray\(", "(", cleaned)
    return ast.literal_eval(cleaned)


def format_example(row: dict) -> dict | None:
    try:
        question = row["question"].strip()
        table_dict = safe_parse_numpy_dict(row["table"])
        sql_dict = safe_parse_numpy_dict(row["sql"])

        headers = [str(h).strip() for h in table_dict["header"]]
        types = [str(t).strip() for t in table_dict["types"]]

        if INCLUDE_TYPES and len(headers) == len(types):
            cols_str = " , ".join(f"{h} ({t})" for h, t in zip(headers, types))
        else:
            cols_str = " , ".join(headers)

        src = f"<question> {question} <columns> {cols_str}"
        tgt = sql_dict["human_readable"].strip()

        if not src or not tgt:
            return None

        return {
            "src": src,
            "tgt": tgt,
            "question": question,
            "headers": headers,
        }
    except Exception:
        return None


def process_split(split_name: str):
    in_path = INPUT_DIR / f"{split_name}.csv"
    out_path = OUTPUT_DIR / f"{split_name}.jsonl"

    if not in_path.exists():
        print(f"[SKIP] {in_path} not found.")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    kept, skipped = 0, 0

    with open(in_path, "r", encoding="utf-8", newline="") as f_in, \
         open(out_path, "w", encoding="utf-8") as f_out:
        reader = csv.DictReader(f_in)
        for row in reader:
            item = format_example(row)
            if item is not None:
                f_out.write(json.dumps(item, ensure_ascii=False) + "\n")
                kept += 1
            else:
                skipped += 1

    print(f"[{split_name}] Saved {kept:,} examples to {out_path} (skipped {skipped:,})")


if __name__ == "__main__":
    for split in ["train", "validation", "test"]:
        process_split(split)
