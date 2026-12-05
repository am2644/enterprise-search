from django.urls import path

from .views import AskView, HealthCheckView, SearchView

app_name = "search"

urlpatterns = [
    path("health/", HealthCheckView.as_view(), name="health"),
    path("search/", SearchView.as_view(), name="search"),
    path("ask/", AskView.as_view(), name="ask"),
]
