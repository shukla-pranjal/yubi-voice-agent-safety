FROM python:3.12.3-slim-bookworm

WORKDIR /app
RUN python -m pip install --no-cache-dir --upgrade pip==25.3 \
    && python -m pip install --no-cache-dir \
       pytest==9.2.0 pluggy==1.7.0 iniconfig==2.3.1 packaging==26.4 pygments==2.21.0

COPY src/ ./src/
COPY tests/ ./tests/
COPY data/ ./data/

CMD ["sh", "-c", "python -m pytest && python -m src.pipeline --input data/sample_calls.jsonl --audit-out /app/audit_report.json"]
