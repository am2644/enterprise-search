from rest_framework import serializers

from apps.documents.models import Document
from apps.search.services import (
    DEFAULT_STRATEGY,
    DEFAULT_TOP_K,
    MAX_TOP_K,
    STRATEGIES,
)


class SearchRequestSerializer(serializers.Serializer):
    query = serializers.CharField(
        max_length=1000,
        allow_blank=False,
        trim_whitespace=True,
        help_text="Natural-language search query.",
    )
    strategy = serializers.ChoiceField(
        choices=STRATEGIES,
        default=DEFAULT_STRATEGY,
        help_text="Retrieval strategy to use.",
    )
    top_k = serializers.IntegerField(
        min_value=1,
        max_value=MAX_TOP_K,
        default=DEFAULT_TOP_K,
        help_text=f"Number of results to return (1-{MAX_TOP_K}).",
    )
    source_types = serializers.ListField(
        child=serializers.ChoiceField(choices=Document.SourceType.choices),
        required=False,
        allow_empty=True,
        max_length=len(Document.SourceType.values),
        help_text="Optional document source types to restrict retrieval to.",
    )


class SearchResultSerializer(serializers.Serializer):
    chunk_id = serializers.IntegerField()
    document_id = serializers.IntegerField()
    external_id = serializers.CharField()
    source_type = serializers.CharField()
    title = serializers.CharField()
    content = serializers.CharField()
    score = serializers.FloatField()
    rank = serializers.IntegerField()


class SearchResponseSerializer(serializers.Serializer):
    query = serializers.CharField()
    strategy = serializers.CharField()
    latency_ms = serializers.IntegerField()
    fallback_used = serializers.BooleanField()
    total_results = serializers.IntegerField()
    results = SearchResultSerializer(many=True)


ASK_MAX_TOP_K = 20


class AskRequestSerializer(serializers.Serializer):
    query = serializers.CharField(
        max_length=1000,
        allow_blank=False,
        trim_whitespace=True,
        help_text="Natural-language question to answer from the indexed corpus.",
    )
    strategy = serializers.ChoiceField(
        choices=STRATEGIES,
        default=DEFAULT_STRATEGY,
        help_text="Retrieval strategy to use.",
    )
    top_k = serializers.IntegerField(
        min_value=1,
        max_value=ASK_MAX_TOP_K,
        default=DEFAULT_TOP_K,
        help_text=f"Number of context chunks to retrieve (1-{ASK_MAX_TOP_K}).",
    )
    source_types = serializers.ListField(
        child=serializers.ChoiceField(choices=Document.SourceType.choices),
        required=False,
        allow_empty=True,
        max_length=len(Document.SourceType.values),
        help_text="Optional document source types to restrict retrieval to.",
    )


class CitationSerializer(serializers.Serializer):
    citation_index = serializers.IntegerField()
    chunk_id = serializers.IntegerField()
    document_id = serializers.IntegerField()
    external_id = serializers.CharField()
    source_type = serializers.CharField()
    title = serializers.CharField()
    score = serializers.FloatField()


class AskUsageSerializer(serializers.Serializer):
    prompt_tokens = serializers.IntegerField()
    completion_tokens = serializers.IntegerField()
    total_tokens = serializers.IntegerField()


class AskLatencySerializer(serializers.Serializer):
    retrieval = serializers.IntegerField()
    llm = serializers.IntegerField()
    total = serializers.IntegerField()


class AskResponseSerializer(serializers.Serializer):
    query = serializers.CharField()
    answer = serializers.CharField()
    strategy = serializers.CharField()
    model = serializers.CharField()
    fallback_used = serializers.BooleanField()
    citations = CitationSerializer(many=True)
    sources = SearchResultSerializer(many=True)
    usage = AskUsageSerializer()
    latency_ms = AskLatencySerializer()


class ErrorResponseSerializer(serializers.Serializer):
    detail = serializers.CharField()
