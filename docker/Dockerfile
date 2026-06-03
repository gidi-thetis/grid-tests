FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml setup.py MANIFEST.in README.md requirements.txt ./
COPY src ./src

RUN python -m pip install --upgrade pip \
    && python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
    && python -m pip install --no-cache-dir imagecodecs numpy Pillow \
    && python -m pip install --no-cache-dir --no-deps .

# Mount cached forecast-hour folders at /data (see docker/README.md).
CMD ["fastgrib-smoke", "--base-cache-dir", "/data", "--hours", "f000", "--device", "cpu", "--summaries", "--output", "/tmp/fastgrib-smoke.json"]
