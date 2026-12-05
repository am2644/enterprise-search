import logging

from django.core.cache import cache
from django.db import connection
from drf_spectacular.utils import extend_schema
from rest_framework import serializers, status
from rest_framework.response import Response
from rest_framework.views import APIView

from apps.search.serializers import (
    AskRequestSerializer,
    AskResponseSerializer,
    ErrorResponseSerializer,
    SearchRequestSerializer,
    SearchResponseSerializer,
)
from apps.search.services import answer_question, search
from core_ai.llm import LLMProviderError, LLMTimeoutError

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


class SearchView(APIView):
    """Hybrid search over ingested documents."""

    authentication_classes = []
    permission_classes = []

    @extend_schema(
        tags=["search"],
        request=SearchRequestSerializer,
        responses={200: SearchResponseSerializer},
    )
    def post(self, request):
        request_serializer = SearchRequestSerializer(data=request.data)
        request_serializer.is_valid(raise_exception=True)
        params = request_serializer.validated_data

        result = search(
            query=params["query"],
            strategy=params["strategy"],
            top_k=params["top_k"],
            source_types=params.get("source_types"),
        )
        payload = {
            "query": result.query,
            "strategy": result.strategy,
            "latency_ms": result.latency_ms,
            "fallback_used": result.fallback_used,
            "total_results": len(result.results),
            "results": result.results,
        }
        return Response(SearchResponseSerializer(payload).data)


class AskView(APIView):
    """Grounded RAG answers with numbered citations over ingested documents."""

    authentication_classes = []
    permission_classes = []

    @extend_schema(
        tags=["ask"],
        request=AskRequestSerializer,
        responses={
            200: AskResponseSerializer,
            502: ErrorResponseSerializer,
            503: ErrorResponseSerializer,
        },
    )
    def post(self, request):
        request_serializer = AskRequestSerializer(data=request.data)
        request_serializer.is_valid(raise_exception=True)
        params = request_serializer.validated_data

        try:
            result = answer_question(
                query=params["query"],
                strategy=params["strategy"],
                top_k=params["top_k"],
                source_types=params.get("source_types"),
            )
        except LLMTimeoutError as exc:
            logger.warning("Ask request timed out in LLM provider: %s", exc)
            return Response(
                {"detail": str(exc)},
                status=status.HTTP_503_SERVICE_UNAVAILABLE,
            )
        except LLMProviderError as exc:
            logger.error("Ask request failed in LLM provider: %s", exc)
            return Response(
                {"detail": str(exc)},
                status=status.HTTP_502_BAD_GATEWAY,
            )

        payload = {
            "query": result.query,
            "answer": result.answer,
            "strategy": result.strategy,
            "model": result.model,
            "fallback_used": result.fallback_used,
            "citations": result.citations,
            "sources": result.sources,
            "usage": {
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "total_tokens": result.total_tokens,
            },
            "latency_ms": {
                "retrieval": result.retrieval_latency_ms,
                "llm": result.llm_latency_ms,
                "total": result.total_latency_ms,
            },
        }
        return Response(AskResponseSerializer(payload).data)
