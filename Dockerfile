FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PAPERMIND_DB=/data/library.db
WORKDIR /srv/papermind
COPY requirements.txt requirements-service.txt requirements-neural.txt ./
RUN pip install --no-cache-dir -r requirements-service.txt -r requirements-neural.txt \
    && useradd --uid 10001 --create-home paper \
    && mkdir -p /data reports/models && chown paper:paper /data
COPY *.py index.html ./
COPY integrations ./integrations
COPY demo ./demo
USER paper
EXPOSE 8765
CMD ["python", "-m", "uvicorn", "service:api", "--host", "0.0.0.0", "--port", "8765"]
