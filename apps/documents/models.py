from django.conf import settings
from django.contrib.postgres.indexes import GinIndex
from django.contrib.postgres.search import SearchVectorField
from django.db import models
from pgvector.django import HnswIndex, VectorField


class Document(models.Model):
    class SourceType(models.TextChoices):
        CONFLUENCE = "confluence", "Confluence"
        FIREFLIES = "fireflies", "Fireflies"
        GITHUB = "github", "GitHub"
        GMAIL = "gmail", "Gmail"
        GOOGLE_DRIVE = "google_drive", "Google Drive"
        HUBSPOT = "hubspot", "HubSpot"
        JIRA = "jira", "Jira"
        LINEAR = "linear", "Linear"
        SLACK = "slack", "Slack"
        OTHER = "other", "Other"

    class IngestionStatus(models.TextChoices):
        PENDING = "pending", "Pending"
        PROCESSING = "processing", "Processing"
        COMPLETED = "completed", "Completed"
        FAILED = "failed", "Failed"

    source_type = models.CharField(max_length=32, choices=SourceType.choices)
    external_id = models.CharField(max_length=512)
    title = models.CharField(max_length=1024, blank=True, default="")
    content = models.TextField()
    metadata = models.JSONField(default=dict, blank=True)
    ingestion_status = models.CharField(
        max_length=16,
        choices=IngestionStatus.choices,
        default=IngestionStatus.PENDING,
        db_index=True,
    )
    error_message = models.TextField(blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=["source_type", "external_id"],
                name="uniq_document_source_external",
            ),
        ]
        indexes = [
            models.Index(fields=["source_type"], name="doc_source_type_idx"),
            models.Index(fields=["created_at"], name="doc_created_at_idx"),
            GinIndex(fields=["metadata"], name="doc_metadata_gin"),
        ]

    def __str__(self):
        return self.title or self.external_id


class DocumentChunk(models.Model):
    document = models.ForeignKey(
        Document,
        on_delete=models.CASCADE,
        related_name="chunks",
    )
    chunk_index = models.PositiveIntegerField()
    content = models.TextField()
    search_vector = SearchVectorField(null=True, blank=True)
    token_count = models.PositiveIntegerField(default=0)
    embedding = VectorField(
        dimensions=settings.EMBEDDING_DIMENSIONS,
        null=True,
        blank=True,
    )
    metadata = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=["document", "chunk_index"],
                name="uniq_chunk_document_index",
            ),
        ]
        indexes = [
            HnswIndex(
                name="chunk_embedding_hnsw",
                fields=["embedding"],
                m=16,
                ef_construction=64,
                opclasses=["vector_cosine_ops"],
            ),
            GinIndex(fields=["search_vector"], name="chunk_search_vector_gin"),
        ]

    def __str__(self):
        return f"{self.document_id}#{self.chunk_index}"
