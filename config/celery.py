"""Celery application for the Enterprise Search backend."""

import os

from celery import Celery

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")

app = Celery("enterprise_search")
app.config_from_object("django.conf:settings", namespace="CELERY")
app.autodiscover_tasks()
