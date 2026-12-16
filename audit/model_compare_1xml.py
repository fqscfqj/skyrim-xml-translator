"""Full-pipeline translation comparison across models on one SST XML file.

RAG (keyword extraction + glossary retrieval) is precomputed once with the
configured search/embedding models so every translation model sees identical
glossary context; only the translation call differs.
"""
import argparse
import copy
import json
import os
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config.manager import ConfigManager
from src.llm.client import LLMClient
from src.rag.engine import RAGEngine
from src.translation.translator import Translator


def load_cases(path):
    root = ET.parse(path).getroot()
    cases = []
    for idx, node in enumerate(root.findall(".//String")):
        source = node.findtext("Source") or ""
        if not source.strip():
            continue
        rec = (node.findtext("REC") or "").strip().upper()
        record_type, _, field_type = rec.partition(":")
        edid = (node.findtext("EDID") or "").strip()
        if record_type in {"DIAL", "INFO"}:
            text_kind = "dialogue"
        elif field_type == "FULL" and record_type in {
                "NPC_", "WEAP", "ARMO", "MISC", "SPEL", "ENCH", "BOOK"}:
            text_kind = "item_name"
        elif "\n" in source or len(source.strip()) > 280:
            text_kind = "document"
        else:
            text_kind = "generic"
        hint = {
            "entry_id": edid,
            "edid": edid,
            "file_type": "xml",
            "record_type": record_type,
            "field_type": field_type,
            "text_kind": text_kind,
        }
        cases.append({
            "idx": idx, "edid": edid, "rec": rec,
            "source": source, "existing_dest": node.findtext("Dest") or "",
            "context_hint": hint,
        })
    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", default=r"C:\Users\fqscf\Desktop\1.xml")
    ap.add_argument("--models", default="deepseek-flash,muse-ember-1.1-free,glm-5.3")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ids", default="", help="comma-separated EDID or idx filter")
    ap.add_argument("--prompts-dir", default="", help="override prompts dir for staged variants")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--resume", action="store_true",
                    help="skip models whose result file already covers all cases")
    args = ap.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    out_dir = args.out_dir or os.path.join("audit", f"compare_{args.tag}")
    os.makedirs(out_dir, exist_ok=True)

    cases = load_cases(args.xml)
    if args.ids:
        wanted = {x.strip() for x in args.ids.split(",") if x.strip()}
        cases = [c for c in cases if c["edid"] in wanted or str(c["idx"]) in wanted]
    if args.limit:
        cases = cases[:args.limit]
    print(f"Loaded {len(cases)} cases from {args.xml}")

    config = ConfigManager("config.json")
    base_cache_dir = config.get("cache", "cache_persist_dir", "cache")

    print("Building RAG engine and precomputing glossary context ...")
    rag_client = LLMClient(config)
    engine = RAGEngine(config, rag_client)
    rag_translator = Translator(rag_client, engine)
    rag_results = []
    t0 = time.time()
    for i, case in enumerate(cases):
        try:
            result = rag_translator._run_rag_phase(case["source"], use_rag=True)
        except Exception as exc:
            print(f"  [rag {i}] failed: {type(exc).__name__}: {exc}")
            result = {"keywords": [], "keyword_debug": {}, "matched_terms": {},
                      "reference_terms": {}, "search_debug": [], "glossary_context": ""}
        rag_results.append(result)
        if (i + 1) % 20 == 0:
            print(f"  RAG {i + 1}/{len(cases)} ({time.time() - t0:.0f}s)")
    with open(os.path.join(out_dir, "rag_context.json"), "w", encoding="utf-8") as f:
        json.dump([{"edid": c["edid"], "source": c["source"],
                    "matched_terms": r.get("matched_terms", {}),
                    "reference_terms": r.get("reference_terms", {}),
                    "keywords": r.get("keywords", [])}
                   for c, r in zip(cases, rag_results)], f, ensure_ascii=False, indent=1)
    print(f"RAG precompute done in {time.time() - t0:.0f}s")

    all_results = {}
    for model in models:
        safe = model.replace("/", "_")
        path = os.path.join(out_dir, f"{safe}.json")
        if args.resume and os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                prior = json.load(f)
            if len(prior.get("results", [])) == len(cases):
                print(f"\n=== Model: {model} (resume: reusing {path}) ===")
                all_results[model] = prior
                continue
        print(f"\n=== Model: {model} ===")
        config.set("llm", "model", model, save=False)
        config.set("cache", "cache_persist_dir",
                   os.path.join(base_cache_dir, "compare", args.tag,
                                model.replace("/", "_")), save=False)
        client = LLMClient(config)
        translator = Translator(client, engine)
        if args.prompts_dir:
            translator.prompt_manager.prompts_dir = args.prompts_dir
            translator.prompt_manager.load()

        results = [None] * len(cases)
        done = 0
        t0 = time.time()

        def work(i):
            case = cases[i]
            started = time.time()
            row = {"idx": case["idx"], "edid": case["edid"], "rec": case["rec"],
                   "source": case["source"], "existing_dest": case["existing_dest"]}
            try:
                translation, debug = translator.translate_text(
                    case["source"], use_rag=True,
                    context_hint=dict(case["context_hint"]),
                    _precomputed_rag_result=copy.deepcopy(rag_results[i]),
                    return_debug_info=True)
                row["translation"] = translation
                row["status"] = (debug or {}).get("result_status", "")
                row["details"] = (debug or {}).get("result_details", "")
                attempts = (debug or {}).get("attempts")
                if isinstance(attempts, list):
                    row["attempts"] = len(attempts)
            except Exception as exc:
                row["translation"] = ""
                row["status"] = "failed"
                row["details"] = f"{type(exc).__name__}: {exc}"
            row["elapsed"] = round(time.time() - started, 2)
            return i, row

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(work, i) for i in range(len(cases))]
            for fut in as_completed(futures):
                i, row = fut.result()
                results[i] = row
                done += 1
                flag = "" if row["status"] in {"success", ""} else f" [{row['status']}]"
                print(f"  [{done}/{len(cases)}] {row['edid'] or row['idx']}{flag} "
                      f"{row['elapsed']}s :: {row['translation'][:60]}")

        summary = client.cost_tracker.get_session_summary()
        payload = {"model": model, "tag": args.tag,
                   "prompts_dir": args.prompts_dir or "live",
                   "wall_seconds": round(time.time() - t0, 1),
                   "usage": summary, "results": results}
        safe = model.replace("/", "_")
        path = os.path.join(out_dir, f"{safe}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=1)
        all_results[model] = payload
        ok = sum(1 for r in results if r["status"] in {"success", ""})
        print(f"Saved {path}: {ok}/{len(results)} ok, "
              f"wall {payload['wall_seconds']}s, tokens {client.cost_tracker.get_total_tokens()}")

    # Side-by-side markdown for human review.
    md = [f"# Model comparison ({args.tag})", "",
          f"Source: {args.xml} — {len(cases)} strings", ""]
    for i, case in enumerate(cases):
        md.append(f"## [{case['idx']}] {case['edid']} ({case['rec']})")
        md.append(f"SRC: {case['source']}")
        if case["existing_dest"]:
            md.append(f"OLD: {case['existing_dest']}")
        for model in models:
            row = all_results[model]["results"][i]
            md.append(f"- **{model}** [{row['status']}, {row['elapsed']}s]: "
                      f"{row['translation'] or row['details']}")
        md.append("")
    md_path = os.path.join(out_dir, "side_by_side.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"\nSide-by-side review: {md_path}")


if __name__ == "__main__":
    main()