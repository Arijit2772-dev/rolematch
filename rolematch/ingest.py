"""Download public job postings from Greenhouse's job-board API into data/jobs.jsonl.

Postings belong to the employers, so the data file is git-ignored; rerun this to rebuild it.
Usage: python -m rolematch.ingest [board ...]
"""
import html, json, pathlib, re, sys
from concurrent.futures import ThreadPoolExecutor
import httpx

DATA = pathlib.Path(__file__).resolve().parent.parent / "data"
BOARDS = ["stripe", "databricks", "agoda", "rubrik", "twilio", "inmobi", "hackerrank", "glance",
          "enterpret", "commerceiq", "alphagrepsecurities"]
BLOCK = re.compile(r"</(p|li|h\d|div|ul|ol)>|<br\s*/?>", re.I)

def clean(raw: str) -> str:
    """Greenhouse sends HTML that is itself escaped; keep one line per block so quotes stay readable."""
    text = re.sub(r"<[^>]+>", " ", BLOCK.sub("\n", html.unescape(raw or "")))
    lines = (re.sub(r"\s+", " ", line).strip() for line in html.unescape(text).split("\n"))
    return "\n".join(line for line in lines if line)

def parse(board: str, job: dict) -> dict:
    return {"id": f"{board}:{job['id']}", "company": (job.get("company_name") or board).strip(), "title": job["title"].strip(),
            "location": job["location"]["name"].strip(), "url": job["absolute_url"], "text": clean(job.get("content", ""))}

def fetch(board: str) -> list[dict]:
    r = httpx.get(f"https://boards-api.greenhouse.io/v1/boards/{board}/jobs", params={"content": "true"}, timeout=50)
    r.raise_for_status()
    return [parse(board, j) for j in r.json()["jobs"]]

def dedupe(jobs: list[dict]) -> list[dict]:
    """The same role is often posted once per city; merge those and keep every location."""
    seen: dict[tuple, dict] = {}
    for j in jobs:
        key = (j["company"], j["title"].lower(), j["text"])
        if key in seen:
            if j["location"] not in seen[key]["location"]:
                seen[key]["location"] += "; " + j["location"]
        else:
            seen[key] = dict(j)
    return list(seen.values())

def main(boards):
    DATA.mkdir(exist_ok=True)
    def safe(b):
        try: return b, fetch(b), None
        except Exception as e: return b, [], repr(e)
    jobs = []
    with ThreadPoolExecutor(4) as pool:
        for board, rows, err in pool.map(safe, boards):
            print(f"{board}: {len(rows)}" + (f" FAILED {err}" if err else ""), flush=True)
            jobs += rows
    unique = dedupe(jobs)
    with open(DATA / "jobs.jsonl", "w") as f:
        f.writelines(json.dumps(j) + "\n" for j in unique)
    print(f"{len(jobs)} postings, {len(unique)} after merging duplicates")

if __name__ == "__main__":
    main(sys.argv[1:] or BOARDS)
