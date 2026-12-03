"""Celery ingestion pipeline: chunk a document, embed it, store search data."""

from __future__ import annotations

import logging

from celery import shared_task
from django.conf import settings
from django.contrib.postgres.search import SearchVector
from django.db import transaction

from apps.documents.models import Document, DocumentChunk
from core_ai.chunking import chunk_text
from core_ai.embeddings import get_embedding_provider

logger = logging.getLogger(__name__)

ERROR_MESSAGE_MAX_LENGTH = 2000


def build_context_prefix(document: Document) -> str:
    """Prefix every chunk with document identity so it survives retrieval."""
    prefix = f"[{document.source_type}]"
    if document.title:
        prefix = f"{prefix} {document.title}"
    return f"{prefix}\n"


def _mark_failed(document_id, exc: Exception) -> None:
    Document.objects.filter(pk=document_id).update(
        ingestion_status=Document.IngestionStatus.FAILED,
        error_message=(str(exc) or exc.__class__.__name__)[:ERROR_MESSAGE_MAX_LENGTH],
    )


@shared_task(
    bind=True,
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_jitter=True,
    max_retries=3,
)
def ingest_document_task(
    self,
    document_id: str,
    strategy: str = "recursive",
    chunk_size: int = 500,
    chunk_overlap: int = 50,
):
    try:
        return _ingest_document(document_id, strategy, chunk_size, chunk_overlap)
    except Exception as exc:
        _mark_failed(document_id, exc)
        logger.exception("Ingestion failed for document %s", document_id)
        raise


def _ingest_document(
    document_id: str,
    strategy: str,
    chunk_size: int,
    chunk_overlap: int,
) -> dict:
    document = Document.objects.filter(pk=document_id).first()
    if document is None:
        logger.warning("Document %s no longer exists; skipping ingestion", document_id)
        return {"document_id": str(document_id), "status": "missing", "chunks": 0}

    Document.objects.filter(pk=document.pk).update(
        ingestion_status=Document.IngestionStatus.PROCESSING,
        error_message="",
    )

    chunks = chunk_text(
        document.content,
        strategy=strategy,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        context_prefix=build_context_prefix(document),
    )
    provider = get_embedding_provider()
    vectors = provider.embed_texts([chunk.content for chunk in chunks]) if chunks else []
    if len(vectors) != len(chunks):
        raise ValueError(
            f"Embedding provider returned {len(vectors)} vectors "
            f"for {len(chunks)} chunks"
        )
    for vector in vectors:
        if len(vector) != settings.EMBEDDING_DIMENSIONS:
            raise ValueError(
                f"Expected {settings.EMBEDDING_DIMENSIONS}-dim embedding, "
                f"got {len(vector)}"
            )

    with transaction.atomic():
        document.chunks.all().delete()
        DocumentChunk.objects.bulk_create(
            [
                DocumentChunk(
                    document=document,
                    chunk_index=chunk.chunk_index,
                    content=chunk.content,
                    token_count=chunk.token_count,
                    embedding=vector,
                )
                for chunk, vector in zip(chunks, vectors)
            ]
        )
        DocumentChunk.objects.filter(document=document).update(
            search_vector=SearchVector("content", config="english")
        )
        Document.objects.filter(pk=document.pk).update(
            ingestion_status=Document.IngestionStatus.COMPLETED,
            error_message="",
        )

    logger.info(
        "Ingested document %s (%s chunks)", document.pk, len(chunks)
    )
    return {
        "document_id": str(document.pk),
        "status": "completed",
        "chunks": len(chunks),
    }
