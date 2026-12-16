"""Measure keyword-prompt token layout with the DeepSeek v4 tokenizer."""
import json
import sys

from tokenizers import Tokenizer

TOK = Tokenizer.from_file(r"C:\Users\fqscf\Downloads\deepseek_v4_tokenizer\tokenizer.json")
BOS = "<｜begin▁of▁sentence｜>"
USER = "<｜User｜>"
ASSIST = "<｜Assistant｜>"


def n(s):
    return len(TOK.encode(s, add_special_tokens=False).ids)


def build_template(path="prompts/rag.keywords.json"):
    d = json.load(open(path, encoding="utf-8"))["keywords"]
    lines = [d["task"], d["output"], "", "规则："]
    lines += ["- " + v for v in d["rules"].values()]
    lines += ["", d["input"]]
    return "\n".join(lines)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "prompts/rag.keywords.json"
    tpl = build_template(path)
    idx = tpl.index("{text}")
    cut = tpl.rfind("\n\n", 0, idx)
    system, user = tpl[:cut].strip(), tpl[cut:].strip()
    header, rest = user.split("{text}")
    samples = ["Cheating? No!! I love my husband!",
               "My husband said I have the best tits in Riverwood."]
    print(f"system chars={len(system)} tokens={n(system)}")
    print(f"user header chars={len(header)} tokens={n(header)}")
    stable = n(BOS) + n(system) + n(USER) + n(header)
    print(f"STABLE PREFIX tokens (bos+system+User+header) = {stable}")
    print(f"  bos={n(BOS)} User={n(USER)} Assist={n(ASSIST)}")
    for s in samples:
        full = n(BOS) + n(system) + n(USER) + n(header + s + rest) + n(ASSIST)
        print(f"full prompt tokens for {s[:40]!r}: {full}")
    print("--- JSON output costs ---")
    for out in ['["Sigrid","Dragonborn","Riverwood"]', '[]',
                '{"translation":"西格利，你今天真漂亮。"}',
                '{"translations":[{"id":0,"translation":"谢谢！"}]}']:
        print(f"{n(out):3d} tok  {out}")
    print("--- rule token breakdown ---")
    d = json.load(open(path, encoding="utf-8"))["keywords"]
    print(f"task={n(d['task'])} output={n(d['output'])}")
    for k, v in d["rules"].items():
        print(f"  {k}: {n('- ' + v)}")


if __name__ == "__main__":
    main()