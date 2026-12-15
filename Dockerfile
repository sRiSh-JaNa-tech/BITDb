# Multi-stage production Dockerfile for BitDB Vector Database Server
FROM gcc:13-bookworm AS builder

WORKDIR /src
COPY BitDB/core /src/BitDB/core
RUN mkdir -p /out && \
    g++ -std=c++17 -O3 -fPIC -shared \
        -IBitDB/core/include -IBitDB/core/src \
        BitDB/core/src/c_api.cpp \
        -o /out/libbitdb.so -lpthread

FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    BITDB_LIB_PATH=/app/lib/libbitdb.so \
    BITDB_DATA_DIR=/var/lib/bitdb \
    BITDB_HOST=0.0.0.0 \
    BITDB_PORT=8000

WORKDIR /app
COPY --from=builder /out/libbitdb.so /app/lib/libbitdb.so
COPY pyproject.toml README.md /app/
COPY bitdb_sdk /app/bitdb_sdk
COPY bitdb_server /app/bitdb_server

RUN pip install --no-cache-dir ".[server]" && \
    mkdir -p /var/lib/bitdb

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')" || exit 1

CMD ["bitdb-server"]
