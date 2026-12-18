# Iris model API: Flask app served by gunicorn.
#   docker build -t iris-api:1.0 .
#   docker run -d --name iris-api -p 8000:8000 iris-api:1.0

# Small official Python base image. Match the Python version used for training.
FROM python:3.12-slim

# Don't write .pyc files; send logs straight to `docker logs`.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Install dependencies first: this layer is cached until requirements.txt changes,
# so editing the code does not reinstall every package.
COPY requirements.txt .
RUN pip install -r requirements.txt

# Copy only what the API needs at runtime (.dockerignore keeps the rest out).
COPY app/ app/
COPY models/ models/
COPY wsgi.py serve.py ./

# Run as a non-root user.
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

# Docker marks the container "unhealthy" if /health stops answering.
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://localhost:' + os.environ.get('PORT', '8000') + '/health', timeout=2)"

CMD ["gunicorn", "-c", "serve.py", "wsgi:app"]
