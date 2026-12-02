import logging

from django.core.cache import cache
from django.db import connection
from drf_spectacular.utils import extend_schema
from rest_framework import serializers, status
from rest_framework.response import Response
from rest_framework.views import APIView

logger = logging.getLogger(__name__)


class HealthCheckSerializer(serializers.Serializer):
    status = serializers.ChoiceField(choices=["ok", "degraded"])
    checks = serializers.DictField(child=serializers.ChoiceField(choices=["ok", "error"]))


class HealthCheckView(APIView):
    """Liveness/readiness probe verifying database and Redis availability."""

    authentication_classes = []
    permission_classes = []

    @extend_schema(
        tags=["health"],
        responses={200: HealthCheckSerializer, 503: HealthCheckSerializer},
    )
    def get(self, request):
        checks = {
            "database": self._check_database(),
            "redis": self._check_redis(),
        }
        healthy = all(result == "ok" for result in checks.values())
        return Response(
            {"status": "ok" if healthy else "degraded", "checks": checks},
            status=status.HTTP_200_OK if healthy else status.HTTP_503_SERVICE_UNAVAILABLE,
        )

    @staticmethod
    def _check_database():
        try:
            with connection.cursor() as cursor:
                cursor.execute("SELECT 1")
            return "ok"
        except Exception:
            logger.exception("Health check failed: database unavailable")
            return "error"

    @staticmethod
    def _check_redis():
        key = "healthcheck:probe"
        try:
            cache.set(key, "ok", timeout=10)
            healthy = cache.get(key) == "ok"
            cache.delete(key)
            return "ok" if healthy else "error"
        except Exception:
            logger.exception("Health check failed: Redis cache unavailable")
            return "error"
