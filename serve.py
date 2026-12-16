'''
$ pip install gunicorn
$ gunicorn --workers 4 --bind 0.0.0.0:8000 app:app
$ gunicorn -c serve.py app:app
''' 
# gunicorn.conf.py
bind = "0.0.0.0:8000"
workers = 4            # tune with load tests
timeout = 60           # seconds per request
preload_app = True     # share model memory
accesslog = "-"        # access log to stdout
errorlog = "-"         # error log to stderr
loglevel = "info"
