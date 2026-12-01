# One-command reproduction. LLM steps need GROQ_API_KEY in .env (free tier works; responses are cached in data/cache/).
PY := .venv/bin/python
CSV_URL := https://huggingface.co/datasets/datastax/linkedin_job_listings/resolve/main/postings.csv

.PHONY: all setup data bench eval-fields eval-attacks test lint clean
all: setup data bench eval-fields eval-attacks

setup:
	uv sync

data: data/raw/postings.csv
data/raw/postings.csv:
	mkdir -p data/raw && curl -sL -o $@ $(CSV_URL)

# Part A: ingest + night-2 simulation, parse (fetches Common Crawl pages if not cached), hash, dedup, embed
bench: data
	$(PY) -u -m eval.bench_pipeline --stages ingest parse hash dedup embed --cc-budget 900 --resume

# Part B: labels consensus + cascade vs all-LLM baseline (seeded 45-listing paired test subset)
eval-fields: data
	$(PY) -m eval.labels.consensus
	OMP_NUM_THREADS=4 $(PY) -m eval.eval_fields --test-n 45 --large 1000 --t3-cap-large 5 --max-new-tokens 50000

# Part C: synthetic resumes + attack variants, ASR per defence layer
eval-attacks:
	$(PY) -m eval.eval_attacks

test:
	$(PY) -m pytest -q

lint:
	.venv/bin/ruff check .

clean:
	rm -rf data/cache data/resumes
