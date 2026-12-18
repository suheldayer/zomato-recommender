# FastAPI backend image (docs/deployment-plan.md §3.3).
# Self-contained: pinned dependencies are installed at build time and the processed
# dataset is copied in, so nothing is downloaded or processed when the container starts.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app

WORKDIR /app

# 1. Pinned dependencies first: this layer is rebuilt only when requirements.txt changes
COPY requirements.txt .
RUN pip install -r requirements.txt

# 2. Application code and the committed dataset (run from /app, not installed as a package)
COPY recommender/ recommender/
COPY api/ api/
COPY data/processed/ data/processed/

# 3. Fail the build, not the deploy, if the data is missing or doesn't match its metadata
RUN python -c "from recommender.data.repository import RestaurantRepository as R; print(len(R.load().dataframe()), 'restaurants')"

# Run as a non-root user
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

# This image runs behind Railway's proxy. The rate limit keys on the client address the
# proxy puts in X-Real-IP (Railway's X-Forwarded-For ends with an internal hop that changes
# per request), falling back to the last X-Forwarded-For entry. Set
# TRUST_FORWARDED_FOR=false if the container is ever reached directly, or clients could
# fake their address.
ENV TRUST_FORWARDED_FOR=true \
    CLIENT_IP_HEADER=X-Real-IP

CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
