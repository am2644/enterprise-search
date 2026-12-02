from django.contrib import admin
from django.db.models import Count

from .models import Document, DocumentChunk


class DocumentChunkInline(admin.TabularInline):
    model = DocumentChunk
    extra = 0
    fields = ("chunk_index", "token_count", "embedded", "created_at")
    readonly_fields = ("embedded", "created_at")
    show_change_link = True

    @admin.display(boolean=True, description="Embedded")
    def embedded(self, obj):
        return obj.embedding is not None


@admin.register(Document)
class DocumentAdmin(admin.ModelAdmin):
    list_display = (
        "id",
        "title",
        "source_type",
        "ingestion_status",
        "chunk_count",
        "created_at",
    )
    list_filter = ("source_type", "ingestion_status", "created_at")
    search_fields = ("title", "external_id", "content")
    ordering = ("-created_at",)
    readonly_fields = ("created_at", "updated_at")
    inlines = (DocumentChunkInline,)

    def get_queryset(self, request):
        return super().get_queryset(request).annotate(_chunk_count=Count("chunks"))

    @admin.display(description="Chunks", ordering="_chunk_count")
    def chunk_count(self, obj):
        return obj._chunk_count


@admin.register(DocumentChunk)
class DocumentChunkAdmin(admin.ModelAdmin):
    list_display = (
        "id",
        "document",
        "chunk_index",
        "token_count",
        "embedded",
        "created_at",
    )
    list_filter = ("document__source_type", "created_at")
    search_fields = ("document__title", "document__external_id", "content")
    list_select_related = ("document",)
    raw_id_fields = ("document",)
    fields = ("document", "chunk_index", "content", "token_count", "metadata", "created_at")
    readonly_fields = ("created_at",)

    @admin.display(boolean=True, description="Embedded")
    def embedded(self, obj):
        return obj.embedding is not None
