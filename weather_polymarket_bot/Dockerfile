FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
COPY notebooks ./notebooks
COPY tests ./tests

RUN uv pip install --system -e ".[dev]"

EXPOSE 8000

CMD ["weather-polymarket-bot", "serve", "--host", "0.0.0.0", "--port", "8000"]
