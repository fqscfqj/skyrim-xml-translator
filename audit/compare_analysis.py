"""Quantitative + focused diff between two comparison tags."""
import json
import os
import sys

MODELS = ["deepseek-flash", "muse-ember-1.1-free", "glm-5.3"]
BAD_SENSE = ["作弊", "偷情", "偷腥", "偷吃"]
FOCUS = [0, 27, 32, 33, 34, 39, 40, 45, 47, 51, 54, 59, 68, 72, 73, 75, 76, 79, 80, 83, 84, 86, 91, 93, 94, 98, 99]


def load(tag, model):
    p = os.path.join("audit", f"compare_{tag}", f"{model}.json")
    if not os.path.exists(p):
        return None
    return json.load(open(p, encoding="utf-8"))


def main():
    tags = sys.argv[1:] or ["baseline", "v3"]
    for model in MODELS:
        print(f"\n===== {model} =====")
        runs = {t: load(t, model) for t in tags}
        for tag, d in runs.items():
            if not d:
                print(f"  {tag}: missing")
                continue
            rs = d["results"]
            bad = [(r["idx"], w) for r in rs for w in BAD_SENSE if w in r["translation"]]
            ok = sum(1 for r in rs if r["status"] in ("success", ""))
            print(f"  {tag}: ok={ok}/{len(rs)} wall={d['wall_seconds']}s "
                  f"bad_sense_lines={len(bad)} {bad}")
        if all(runs.values()) and len(tags) == 2:
            a, b = runs[tags[0]]["results"], runs[tags[1]]["results"]
            print(f"  --- focused diff ({tags[0]} -> {tags[1]}) ---")
            for i in FOCUS:
                ra, rb = a[i], b[i]
                if ra["translation"] != rb["translation"]:
                    print(f"  [{i}] {ra['source'][:70]}")
                    print(f"    A: {ra['translation']}")
                    print(f"    B: {rb['translation']}")


if __name__ == "__main__":
    main()