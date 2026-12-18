"""WSGI entry point for production servers such as gunicorn.

    gunicorn -c serve.py wsgi:app
"""

from app.app import app

__all__ = ["app"]
