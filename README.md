# RoleMatch

Describe the work you want in your own words and get matching jobs, each with a sentence copied from the posting that shows why it fits.

## How it works
1. `ingest.py` downloads public postings from Greenhouse job boards and merges the same role posted in several cities.
2. `search.py` splits each posting into passages of about 110 words and ranks jobs two ways: BM25 for exact words, and `bge-small-en-v1.5` embeddings (8-bit ONNX, on the CPU) for meaning. Reciprocal rank fusion joins the two lists.
3. Location and "avoid" words are filters applied before ranking, so a high score cannot override them.
4. `explain.py` asks an LLM for a reason and an exact quote as JSON. Code checks that the quote is really in the posting, sends a wrong one back once, then falls back to a sentence picked by word overlap. With no API key it always uses the fallback.

## Results
2,145 jobs, 16,154 passages, 38 plain-language requests (2 of the 40 written had fewer than 3 matching jobs and were skipped).

| Search | nDCG@10 | Precision@10 | MRR | Median time |
|---|---|---|---|---|
| BM25 | 0.269 | 0.216 | 0.483 | 1.9 ms |
| Embeddings | 0.394 | 0.337 | 0.574 | 4.1 ms |
| Hybrid | 0.391 | 0.332 | 0.610 | 4.6 ms |

Hybrid beats BM25 by 0.064 to 0.181 nDCG (95% paired bootstrap). Hybrid and embeddings alone are not distinguishable (-0.066 to 0.059).

## Limits
- Labels are weak: a job counts as relevant when its title matches a pattern written for the request. Good matches with unusual titles count as misses. No person judged the results.
- 38 requests is a small test, and the postings come from 11 companies.
- Times are for search only on a laptop, without the LLM call.
- The LLM step is tested with fake models. Its reasons have not been scored for quality; the check only proves that the quote is real.

## Run it
```bash
pip install -r requirements.txt
python -m rolematch.ingest
uvicorn rolematch.api:app      # open http://127.0.0.1:8000
python -m rolematch.evaluate   # first run takes about 4 minutes on a laptop CPU
python -m pytest -q
```
Set `LLM_API_KEY` for written reasons (Groq by default; `LLM_URL` and `LLM_MODEL` change it). Postings belong to the employers and are not in this repo.

Built with help from an AI coding assistant.
