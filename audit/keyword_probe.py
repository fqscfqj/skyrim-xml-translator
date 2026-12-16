"""Probe keyword extraction with the live prompt; compare to a baseline tag."""
import json
import os
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config.manager import ConfigManager
from src.llm.client import LLMClient
from src.rag.engine import RAGEngine


def main():
    xml_path = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\fqscf\Desktop\1.xml"
    baseline = sys.argv[2] if len(sys.argv) > 2 else "audit/compare_baseline/rag_context.json"
    root = ET.parse(xml_path).getroot()
    texts = [s.findtext("Source") or "" for s in root.findall(".//String")]
    texts = [t for t in texts if t.strip()]

    config = ConfigManager("config.json")
    client = LLMClient(config)
    engine = RAGEngine(config, client)
    extractor = engine._keyword_extractor

    old = {}
    if os.path.exists(baseline):
        for r in json.load(open(baseline, encoding="utf-8")):
            old[r["source"]] = r.get("keywords", [])

    results = [None] * len(texts)
    t0 = time.time()

    def work(i):
        kws, debug = extractor.extract(texts[i], return_debug=True)
        return i, kws, debug.get("result_source", "")

    with ThreadPoolExecutor(max_workers=6) as pool:
        for fut in [pool.submit(work, i) for i in range(len(texts))]:
            i, kws, src = fut.result()
            results[i] = (kws, src)
    print(f"extracted {len(texts)} texts in {time.time() - t0:.1f}s")

    changed = 0
    for text, (kws, src) in zip(texts, results):
        prev = old.get(text)
        if prev is not None and prev != kws:
            changed += 1
            print(f"SRC: {text[:80]}")
            print(f"  old: {prev}")
            print(f"  new: {kws}  [{src}]")
    print(f"\nchanged vs baseline: {changed}/{len(texts)}")
    print("usage:", json.dumps(client.cost_tracker.get_session_summary(), ensure_ascii=False))
    out = "audit/keyword_probe_new.json"
    json.dump([{"source": t, "keywords": k, "source_route": s}
               for t, (k, s) in zip(texts, results)],
              open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", out)


if __name__ == "__main__":
    main()