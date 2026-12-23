r"""
Fast Bangla + English Wikipedia Option-Entity Fact Fetcher for Disagreement Rows.

Looks up concise 1-2 sentence Wikipedia summaries for each candidate option (A-E)
on ONLY the ~400-600 hard disagreement rows (people, geo_culture, flora_fauna, general),
skipping spatial_lr and pure generic/numeric choices.

Usage:
  python fetch_wiki_disagreement_facts.py \
      --in-jsonl D:\Ruet\final_probs\disagree_rows.jsonl \
      --out-jsonl D:\Ruet\final_probs\disagreement_rows_with_wiki.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

SKIP_CATEGORIES = {"spatial_lr", "ocr", "general"}
TRIVIAL_OPT_RE = re.compile(
    r"^[\d০-৯\s\.\,\-/%]+$|"
    r"উপরের সব|সবগুলো|কোনোটিই নয়|কোনটিই নয়|কোনোটিই না|কারও|কেউই না|"
    r"বাঁ দিকে|ডান দিকে|বাম দিকে|মাঝখানে|পেছনে|সামনে|উপরে|নিচে|সমান|বেশি|কম",
    flags=re.IGNORECASE,
)

HEADERS = {
    "User-Agent": "RUET-BanglaMM-MCQ-Research/1.0 (https://en.wikipedia.org/; educational-datathon)"
}


def clean_option_query(opt: str) -> str:
    s = str(opt or "").strip()
    # Strip parenthetical notes if long, keep core entity
    s = re.sub(r"\s+", " ", s).strip(" .,:;\"'()[]{}")
    return s


def is_lookup_worthy(opt: str) -> bool:
    s = clean_option_query(opt)
    if len(s) < 2 or len(s) > 75:
        return False
    if len(s.split()) > 7:
        return False
    if TRIVIAL_OPT_RE.search(s):
        return False
    return True


def wiki_search_and_summary(query: str, lang: str = "bn", max_chars: int = 210) -> tuple[str, str]:
    """Return (title, concise_summary) from Wikipedia API, or ('', '') if no clean match."""
    api_url = f"https://{lang}.wikipedia.org/w/api.php"
    for attempt in range(3):
        try:
            time.sleep(0.12)
            r = requests.get(
                api_url,
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": query,
                    "srlimit": 2,
                    "format": "json",
                },
                headers=HEADERS,
                timeout=10,
            )
            if r.status_code == 429:
                time.sleep(1.5 * (attempt + 1))
                continue
            if r.status_code != 200:
                return "", ""
            hits = r.json().get("query", {}).get("search") or []
            if not hits:
                return "", ""
            title = hits[0].get("title", "").strip()
            if not title:
                return "", ""

            time.sleep(0.10)
            r2 = requests.get(
                api_url,
                params={
                    "action": "query",
                    "prop": "extracts",
                    "exintro": 1,
                    "explaintext": 1,
                    "exsentences": 2,
                    "redirects": 1,
                    "titles": title,
                    "format": "json",
                },
                headers=HEADERS,
                timeout=10,
            )
            if r2.status_code == 429:
                time.sleep(1.5 * (attempt + 1))
                continue
            if r2.status_code != 200:
                return "", ""
            pages = r2.json().get("query", {}).get("pages") or {}
            for _, p in pages.items():
                ext = re.sub(r"\s+", " ", str(p.get("extract") or "")).strip()
                if ext and len(ext) >= 20:
                    if len(ext) > max_chars:
                        ext = ext[: max_chars - 1].rsplit(" ", 1)[0] + "…"
                    return title, ext
            return "", ""
        except Exception:
            time.sleep(0.5)
    return "", ""


def lookup_entity(opt: str) -> str:
    q = clean_option_query(opt)
    title, ext = wiki_search_and_summary(q, lang="bn")
    if ext:
        return f"{title}: {ext}"
    # Fallback to English Wikipedia (often catches international scientists/landmarks/species)
    title_en, ext_en = wiki_search_and_summary(q, lang="en")
    if ext_en:
        return f"{title_en}: {ext_en}"
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-jsonl", required=True, help="Input disagreement rows JSONL")
    ap.add_argument("--out-jsonl", required=True, help="Output disagreement rows JSONL enriched with wiki_facts")
    ap.add_argument("--cache", default=r"D:\Ruet\final_probs\wiki_entity_cache.json", help="Persistent entity cache")
    ap.add_argument("--workers", type=int, default=8, help="Concurrent Wikipedia API workers")
    args = ap.parse_args()

    in_path = Path(args.in_jsonl)
    out_path = Path(args.out_jsonl)
    cache_path = Path(args.cache)

    rows = [json.loads(line) for line in in_path.open("r", encoding="utf-8") if line.strip()]
    cache: dict[str, str] = {}
    if cache_path.is_file():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    # Collect unique lookup-worthy option strings across non-spatial rows
    to_fetch: set[str] = set()
    for r in rows:
        cat = str(r.get("category", "general"))
        if cat in SKIP_CATEGORIES:
            continue
        for opt in r.get("options_bn", []):
            q = clean_option_query(opt)
            if is_lookup_worthy(q) and q not in cache:
                to_fetch.add(q)

    print(f"Loaded {len(rows)} disagreement rows | Cached entities: {len(cache)} | New entities to fetch: {len(to_fetch)}")
    t0 = time.monotonic()
    if to_fetch:
        todo = sorted(to_fetch)
        done = 0
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            futs = {ex.submit(lookup_entity, q): q for q in todo}
            for fut in as_completed(futs):
                q = futs[fut]
                try:
                    cache[q] = fut.result()
                except Exception:
                    cache[q] = ""
                done += 1
                if done % 100 == 0 or done == len(todo):
                    rate = (time.monotonic() - t0) / done
                    hits = sum(1 for k in todo[:done] if cache.get(k))
                    print(f"  [{done:4d}/{len(todo)}] {rate:.2f}s/entity | ETA={rate*(len(todo)-done)/60:.1f}m | cached_total={len(cache)}", flush=True)
                    cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")

        cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")

    # Attach clean option facts to each row
    letters = "ABCDE"
    enriched_count = 0
    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            rec = dict(r)
            cat = str(r.get("category", "general"))
            facts = {}
            if cat not in SKIP_CATEGORIES:
                for l, opt in zip(letters, r.get("options_bn", [])):
                    q = clean_option_query(opt)
                    val = cache.get(q, "")
                    if val:
                        facts[l] = val
            rec["wiki_option_facts"] = facts
            if facts:
                enriched_count += 1
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print("=" * 72)
    print(f"Saved enriched disagreement file -> {out_path}")
    print(f"Rows with >=1 Wikipedia option fact: {enriched_count}/{len(rows)} ({100*enriched_count/max(len(rows),1):.1f}%)")
    print("=" * 72)


if __name__ == "__main__":
    main()
