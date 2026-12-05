# Exact Python 3.12.0 Debian Bookworm slim base image tag
FROM python:3.12.0-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY requirements.txt requirements-dev.txt ./
RUN pip install --no-cache-dir --no-deps -r requirements.txt -r requirements-dev.txt

COPY pyproject.toml Makefile README.md ./
COPY src ./src
COPY tests ./tests
COPY data ./data
COPY benchmarks ./benchmarks

RUN pip install --no-cache-dir --no-deps -e .

CMD ["python", "-m", "pytest"]
