FROM python:3.12-slim

# libgomp is needed by LightGBM
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
RUN pip install --no-cache-dir ".[serve]"

# The trained model is produced by `python -m earlyalert all` before building the image.
COPY models ./models

ENV EARLYALERT_ROOT=/app
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "earlyalert.api:app", "--host", "0.0.0.0", "--port", "8000"]
