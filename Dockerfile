FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml ./
COPY src ./src
COPY tests ./tests
COPY RESEARCH_MEMO.md ./

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -e . pytest ruff mypy

CMD ["pytest", "-v"]
