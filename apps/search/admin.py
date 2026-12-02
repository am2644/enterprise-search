from django.contrib import admin

from .models import SearchLog


@admin.register(SearchLog)
class SearchLogAdmin(admin.ModelAdmin):
    list_display = (
        "id",
        "query_preview",
        "strategy",
        "status",
        "results_count",
        "latency_ms",
        "created_at",
    )
    list_filter = ("strategy", "status", "created_at")
    search_fields = ("query",)
    readonly_fields = (
        "query",
        "strategy",
        "status",
        "results_count",
        "latency_ms",
        "retrieved_chunk_ids",
        "filters",
        "created_at",
    )
    ordering = ("-created_at",)

    @admin.display(description="Query")
    def query_preview(self, obj):
        return obj.query[:80]

    def has_add_permission(self, request):
        return False
