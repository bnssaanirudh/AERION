FROM python:3.11-slim

WORKDIR /app

# Create unprivileged runtime user
RUN groupadd --system aerion && useradd --system --gid aerion --no-create-home aerion

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY aerion/ aerion/
COPY configs/ configs/
COPY evidence/ evidence/

RUN chown -R aerion:aerion /app
USER aerion

ENV AERION_HOST=0.0.0.0 \
    AERION_PORT=9126 \
    PYTHONUNBUFFERED=1

EXPOSE 9126

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:9126/healthz', timeout=3)" || exit 1

CMD ["sh", "-c", "python -m aerion.dashboard --host ${AERION_HOST} --port ${AERION_PORT}"]
