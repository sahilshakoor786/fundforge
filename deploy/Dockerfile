FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 TZ=Asia/Kolkata
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends tzdata libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY fundforge ./fundforge
COPY config ./config
COPY tests ./tests
COPY pyproject.toml .
# data/, logs/, reports/ and .env are mounted as volumes (see docker-compose.yml)
HEALTHCHECK --interval=5m --timeout=20s CMD python -c "import sqlite3,datetime as d;c=sqlite3.connect('data/fundforge.db');v=c.execute(\"select updated from kv where key='heartbeat'\").fetchone();import sys;sys.exit(0 if v and (d.datetime.now(d.timezone.utc)-d.datetime.fromisoformat(v[0])).total_seconds()<900 else 1)"
CMD ["python", "-m", "fundforge", "run"]
