FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY rolematch rolematch
COPY web web
RUN useradd -m app && mkdir data && chown app data
USER app
EXPOSE 8000
CMD ["sh", "-c", "[ -f data/jobs.jsonl ] || python -m rolematch.ingest; exec uvicorn rolematch.api:app --host 0.0.0.0 --port 8000"]
