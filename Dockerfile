FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends curl make && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project
COPY . .
# Pass GROQ_API_KEY with --env-file .env ; mount ./data to keep downloads and caches between runs.
CMD ["make", "all"]
