from unittest import mock

import pytest
from django.urls import reverse

pytestmark = pytest.mark.django_db


def test_health_check_reports_ok_for_db_and_redis(client):
    response = client.get(reverse("search:health"))

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["checks"] == {"database": "ok", "redis": "ok"}


def test_health_check_degrades_when_redis_is_down(client):
    with mock.patch(
        "apps.search.views.HealthCheckView._check_redis", return_value="error"
    ):
        response = client.get(reverse("search:health"))

    assert response.status_code == 503
    payload = response.json()
    assert payload["status"] == "degraded"
    assert payload["checks"]["redis"] == "error"
    assert payload["checks"]["database"] == "ok"


def test_health_check_degrades_when_database_is_down(client):
    with mock.patch(
        "apps.search.views.HealthCheckView._check_database", return_value="error"
    ):
        response = client.get(reverse("search:health"))

    assert response.status_code == 503
    payload = response.json()
    assert payload["status"] == "degraded"
    assert payload["checks"]["database"] == "error"
