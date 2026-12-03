"""Ingest the cleaned ``reduced_corpus`` dataset into PostgreSQL.

Only the three corpus folders (``core/``, ``filler/``, ``top_level/``) are
walked. Root-level evaluation files (``questions.jsonl``,
``extra_questions.jsonl``) are never read, so there is no eval data leakage.

Split and path names are used for file discovery only; they are never written
to ``Document`` fields or chunk content.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from apps.documents.models import Document
from apps.documents.tasks import ingest_document_task

CORPUS_SPLITS = ("core", "filler")
TOP_LEVEL_DIR = "top_level"
TOP_LEVEL_SUFFIXES = {".md", ".txt"}
NON_CORPUS_FILES = (
    "questions.jsonl",
    "extra_questions.jsonl",
    "manifest.json",
    "uuid_index_filtered.json",
)


def _stringify(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return "\n".join(
            part for part in (_stringify(item) for item in value) if part
        )
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def _resolve_source_type(candidate: str | None) -> str:
    if candidate in Document.SourceType.values:
        return candidate
    return Document.SourceType.OTHER


def _json_document(path: Path, source_type: str) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    external_id = data.get("dataset_doc_uuid")
    if not external_id:
        raise ValueError("missing dataset_doc_uuid")
    title_field = data.get("title_field_name")
    title = _stringify(data.get(title_field)).strip() if title_field else ""
    content_parts = []
    for field_name in data.get("content_field_names") or []:
        text = _stringify(data.get(field_name)).strip()
        if text:
            content_parts.append(text)
    content = "\n\n".join(content_parts)
    if not content:
        raise ValueError("document has no content")
    return {
        "external_id": external_id,
        "source_type": _resolve_source_type(source_type),
        "title": title[:1024],
        "content": content,
        "metadata": {},
    }


def _top_level_document(path: Path) -> dict:
    content = path.read_text(encoding="utf-8").strip()
    if not content:
        raise ValueError("document has no content")
    title = path.stem.replace("_", " ").replace("-", " ").strip().title()
    return {
        "external_id": path.name,
        # Markdown/plain-text files carry no domain source; fall back cleanly.
        "source_type": Document.SourceType.OTHER,
        "title": title[:1024] or path.name,
        "content": content,
        "metadata": {},
    }


def iter_corpus_documents(
    corpus_path: Path,
) -> Iterator[tuple[dict | None, str | None]]:
    """Yield ``(document, None)`` or ``(None, error)`` for each corpus file."""
    for split in CORPUS_SPLITS:
        split_dir = corpus_path / split
        if not split_dir.is_dir():
            continue
        for source_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            for file_path in sorted(source_dir.rglob("*.json")):
                relative = file_path.relative_to(corpus_path).as_posix()
                try:
                    yield _json_document(file_path, source_dir.name), None
                except (OSError, ValueError) as exc:
                    yield None, f"{relative}: {exc}"

    top_dir = corpus_path / TOP_LEVEL_DIR
    if top_dir.is_dir():
        for file_path in sorted(top_dir.iterdir()):
            if not file_path.is_file() or file_path.suffix not in TOP_LEVEL_SUFFIXES:
                continue
            relative = file_path.relative_to(corpus_path).as_posix()
            try:
                yield _top_level_document(file_path), None
            except (OSError, ValueError) as exc:
                yield None, f"{relative}: {exc}"


class Command(BaseCommand):
    help = (
        "Load documents from reduced_corpus (core/, filler/, top_level/) into the "
        "database and run the ingestion pipeline."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--path",
            default="reduced_corpus",
            help="Path to the reduced_corpus directory (default: reduced_corpus).",
        )
        parser.add_argument(
            "--limit",
            type=int,
            default=None,
            help="Maximum number of documents to load (default: all).",
        )
        parser.add_argument(
            "--strategy",
            choices=("fixed", "recursive"),
            default="recursive",
            help="Chunking strategy (default: recursive).",
        )
        parser.add_argument(
            "--sync",
            action="store_true",
            help="Run ingestion synchronously instead of enqueueing Celery tasks.",
        )
        parser.add_argument(
            "--skip-completed",
            action="store_true",
            help=(
                "Resume mode: skip documents already marked completed. "
                "Completed documents are not refreshed."
            ),
        )

    def handle(self, *args, **options):
        corpus_path = Path(options["path"])
        if not corpus_path.is_absolute():
            corpus_path = Path(settings.BASE_DIR) / corpus_path
        if not corpus_path.is_dir():
            raise CommandError(f"Corpus directory not found: {corpus_path}")

        for name in NON_CORPUS_FILES:
            if (corpus_path / name).exists():
                self.stdout.write(f"Ignoring non-corpus file: {name}")

        limit = options["limit"]
        if limit is not None and limit < 0:
            raise CommandError("--limit must be non-negative")
        strategy = options["strategy"]
        sync = options["sync"]
        skip_completed = options["skip_completed"]
        completed_keys: set[tuple[str, str]] = set()
        if skip_completed:
            completed_keys = set(
                Document.objects.filter(
                    ingestion_status=Document.IngestionStatus.COMPLETED
                ).values_list("source_type", "external_id")
            )

        created = updated = skipped = already_completed = 0
        enqueued = completed = failed = 0
        for document_data, error in iter_corpus_documents(corpus_path):
            if limit is not None and created + updated >= limit:
                break
            if error:
                skipped += 1
                self.stderr.write(f"Skipped {error}")
                continue

            key = (document_data["source_type"], document_data["external_id"])
            if key in completed_keys:
                already_completed += 1
                continue

            document, was_created = Document.objects.update_or_create(
                source_type=document_data["source_type"],
                external_id=document_data["external_id"],
                defaults={
                    "title": document_data["title"],
                    "content": document_data["content"],
                    "metadata": document_data["metadata"],
                },
            )
            if was_created:
                created += 1
            else:
                updated += 1

            if sync:
                try:
                    ingest_document_task(str(document.pk), strategy=strategy)
                except Exception as exc:
                    failed += 1
                    self.stderr.write(
                        f"Failed {document.source_type}/{document.external_id}: {exc}"
                    )
                else:
                    completed += 1
            else:
                ingest_document_task.delay(str(document.pk), strategy=strategy)
                enqueued += 1

        total = created + updated
        if sync:
            outcome = f"completed {completed}, failed {failed}"
        else:
            outcome = f"enqueued {enqueued}"
        already = (
            f"; already completed {already_completed}" if skip_completed else ""
        )
        self.stdout.write(
            f"Loaded {total} documents (created {created}, updated {updated}); "
            f"skipped {skipped}{already}; {outcome}"
        )
