"""Gunicorn configuration for serving the model API.

Run locally:
    gunicorn -c serve.py wsgi:app

In Docker this is the container's default command (see Dockerfile).
Settings can be changed with environment variables, e.g.
    docker run -e WEB_CONCURRENCY=4 -e PORT=9000 -p 9000:9000 iris-api
"""

import os

bind = f"0.0.0.0:{os.environ.get('PORT', '8000')}"
workers = int(os.environ.get("WEB_CONCURRENCY", "2"))  # tune with load tests
timeout = 60  # seconds per request
preload_app = True  # load the model once, then share it with the workers
accesslog = "-"  # access log to stdout (shows in `docker logs`)
errorlog = "-"  # error log to stderr
loglevel = os.environ.get("LOG_LEVEL", "info")
