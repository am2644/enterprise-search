import pytest
from django.urls import reverse

pytestmark = pytest.mark.django_db


def test_openapi_schema_is_served(client):
    response = client.get(reverse("schema"))

    assert response.status_code == 200
    assert b"openapi" in response.content
    assert b"/api/health/" in response.content
    assert b"/api/search/" in response.content
    assert b"/api/ask/" in response.content


def test_swagger_docs_page_is_served(client):
    response = client.get(reverse("docs"))

    assert response.status_code == 200
    assert b"Enterprise Search API" in response.content
