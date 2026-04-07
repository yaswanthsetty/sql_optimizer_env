FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SQLITE_TEMP_STORE=memory

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc git libsqlite3-dev sqlite3 \
    && rm -rf /var/lib/apt/lists/*

# NOTE: This Dockerfile must be built from the project ROOT directory:
#   docker build -f server/Dockerfile .
# The root Dockerfile (./Dockerfile) is preferred and identical.
COPY . /app

RUN pip install --no-cache-dir -r requirements.txt

EXPOSE 8000

CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "8000"]
