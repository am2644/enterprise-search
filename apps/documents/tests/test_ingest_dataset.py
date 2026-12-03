import json
from io import StringIO

import pytest
from django.conf import settings
from django.core.management import call_command
from django.core.management.base import CommandError

from apps.documents.models import Document, DocumentChunk
from apps.documents.tasks import ingest_document_task

pytestmark = pytest.mark.django_db

SLACK_DOC = {
    "dataset_doc_uuid": "dsid_slack_thread",
    "channel": "eng-ml",
    "text": "Priya: The eval runner is flaky on quantized models.",
    "title_field_name": "channel",
    "content_field_names": ["text"],
}

JIRA_DOC = {
    "dataset_doc_uuid": "dsid_jira_sup1",
    "summary": "Priority transition lag causes early 429s",
    "description": "Background and mitigation details for the incident.",
    "title_field_name": "summary",
    "content_field_names": ["description"],
}

CONFLUENCE_DOC = {
    "dataset_doc_uuid": "dsid_confluence_page",
    "title": "Office space guidelines",
    "content": "Beanbags and ambient noise considerations.",
    "title_field_name": "title",
    "content_field_names": ["content"],
}

EVAL_DOC = {
    "dataset_doc_uuid": "dsid_eval_question",
    "question": "leak?",
    "title_field_name": "question",
    "content_field_names": ["question"],
}


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture
def corpus(tmp_path):
    write_json(tmp_path / "core" / "slack" / "thread.json", SLACK_DOC)
    write_json(tmp_path / "core" / "jira" / "SUP-1.json", JIRA_DOC)
    write_json(tmp_path / "filler" / "confluence" / "page.json", CONFLUENCE_DOC)

    top_level = tmp_path / "top_level"
    top_level.mkdir()
    (top_level / "company_overview.md").write_text(
        "# Company Overview\n\nRedwood Inference builds inference infrastructure.",
        encoding="utf-8",
    )
    (top_level / "project_list.txt").write_text(
        "Project one\nProject two", encoding="utf-8"
    )

    # Root-level eval/aux files: must never become Documents.
    (tmp_path / "questions.jsonl").write_text(
        json.dumps(EVAL_DOC) + "\n", encoding="utf-8"
    )
    (tmp_path / "extra_questions.jsonl").write_text(
        json.dumps({**EVAL_DOC, "dataset_doc_uuid": "dsid_extra_question"}) + "\n",
        encoding="utf-8",
    )
    write_json(tmp_path / "rogue.json", {**EVAL_DOC, "dataset_doc_uuid": "dsid_rogue"})
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")
    (tmp_path / "uuid_index_filtered.json").write_text("{}", encoding="utf-8")
    return tmp_path


def run_command(corpus, **options):
    stdout, stderr = StringIO(), StringIO()
    call_command(
        "ingest_dataset",
        path=str(corpus),
        sync=True,
        stdout=stdout,
        stderr=stderr,
        **options,
    )
    return stdout.getvalue(), stderr.getvalue()


def test_ingests_only_corpus_folders(corpus, fake_embedding_provider):
    output, _ = run_command(corpus)

    assert Document.objects.count() == 5
    external_ids = set(Document.objects.values_list("external_id", flat=True))
    assert external_ids == {
        "dsid_slack_thread",
        "dsid_jira_sup1",
        "dsid_confluence_page",
        "company_overview.md",
        "project_list.txt",
    }
    assert not Document.objects.filter(
        external_id__in=["dsid_eval_question", "dsid_extra_question", "dsid_rogue"]
    ).exists()
    assert "questions.jsonl" in output
    assert "Loaded 5 documents" in output
    assert "completed 5" in output


def test_extracts_dataset_fields(corpus, fake_embedding_provider):
    run_command(corpus)

    slack = Document.objects.get(external_id="dsid_slack_thread")
    assert slack.source_type == "slack"
    assert slack.title == "eng-ml"
    assert slack.content == "Priya: The eval runner is flaky on quantized models."
    assert slack.metadata == {}

    jira = Document.objects.get(external_id="dsid_jira_sup1")
    assert jira.source_type == "jira"
    assert jira.title == "Priority transition lag causes early 429s"
    assert jira.content == "Background and mitigation details for the incident."

    top = Document.objects.get(external_id="company_overview.md")
    assert top.source_type == Document.SourceType.OTHER
    assert top.title == "Company Overview"
    assert "Redwood Inference" in top.content
    assert top.metadata == {}


def test_corpus_splits_and_paths_never_leak(corpus, fake_embedding_provider):
    run_command(corpus)

    split_names = ("core", "filler", "top_level")
    local_path = str(corpus)
    valid_source_types = set(Document.SourceType.values)

    for document in Document.objects.all():
        assert document.source_type in valid_source_types
        assert document.metadata == {}
        assert "split" not in document.metadata
        assert "source_path" not in document.metadata
        for name in split_names:
            assert name not in document.source_type
            assert name not in document.metadata
            assert name not in document.external_id
            assert name not in document.title
            assert name not in document.content
        assert local_path not in str(document.metadata)
        assert local_path not in document.external_id
        assert local_path not in document.title
        assert local_path not in document.content

    chunks = DocumentChunk.objects.all()
    assert chunks.exists()
    for chunk in chunks:
        assert local_path not in chunk.content
        for name in split_names:
            assert name not in chunk.content


def test_sync_ingestion_marks_documents_completed(corpus, fake_embedding_provider):
    run_command(corpus)

    assert Document.objects.filter(
        ingestion_status=Document.IngestionStatus.COMPLETED
    ).count() == 5
    for document in Document.objects.all():
        assert document.error_message == ""
        assert document.chunks.exists()
        assert all(
            len(chunk.embedding) == settings.EMBEDDING_DIMENSIONS
            for chunk in document.chunks.all()
        )
    assert len(fake_embedding_provider.calls) == 5


def test_limit_caps_loaded_documents(corpus, fake_embedding_provider):
    run_command(corpus, limit=2)

    assert Document.objects.count() == 2


def test_rerun_updates_in_place(corpus, fake_embedding_provider):
    run_command(corpus)
    first_count = Document.objects.count()
    assert first_count == 5

    write_json(
        corpus / "core" / "slack" / "thread.json",
        {**SLACK_DOC, "text": "Updated thread content about eval flakiness."},
    )
    run_command(corpus)

    assert Document.objects.count() == first_count
    slack = Document.objects.get(external_id="dsid_slack_thread")
    assert slack.content == "Updated thread content about eval flakiness."
    assert slack.chunks.exists()


def test_skip_completed_resumes_incomplete_documents(corpus, fake_embedding_provider):
    run_command(corpus)
    assert len(fake_embedding_provider.calls) == 5
    Document.objects.filter(external_id="dsid_jira_sup1").update(
        ingestion_status=Document.IngestionStatus.FAILED
    )
    fake_embedding_provider.calls.clear()

    output, _ = run_command(corpus, skip_completed=True)

    assert Document.objects.count() == 5
    assert len(fake_embedding_provider.calls) == 1
    assert "already completed 4" in output
    jira = Document.objects.get(external_id="dsid_jira_sup1")
    assert jira.ingestion_status == Document.IngestionStatus.COMPLETED

    fake_embedding_provider.calls.clear()
    output, _ = run_command(corpus, skip_completed=True)
    assert fake_embedding_provider.calls == []
    assert "already completed 5" in output


def test_enqueues_tasks_without_sync(corpus, monkeypatch):
    calls = []

    def fake_delay(document_id, strategy="recursive"):
        calls.append((document_id, strategy))

    monkeypatch.setattr(ingest_document_task, "delay", fake_delay)

    stdout = StringIO()
    call_command("ingest_dataset", path=str(corpus), stdout=stdout)

    assert Document.objects.count() == 5
    assert len(calls) == 5
    assert all(strategy == "recursive" for _, strategy in calls)
    assert Document.objects.filter(
        ingestion_status=Document.IngestionStatus.PENDING
    ).count() == 5
    assert "enqueued 5" in stdout.getvalue()


def test_invalid_files_are_skipped(corpus, fake_embedding_provider):
    (corpus / "core" / "slack" / "broken.json").write_text("{not json", encoding="utf-8")
    write_json(
        corpus / "core" / "slack" / "no_uuid.json",
        {"title": "missing id", "content": "no uuid here"},
    )

    output, errors = run_command(corpus)

    assert Document.objects.count() == 5
    assert "skipped 2" in output
    assert "broken.json" in errors
    assert "no_uuid.json" in errors


def test_missing_corpus_directory_raises(tmp_path):
    with pytest.raises(CommandError):
        call_command("ingest_dataset", path=str(tmp_path / "nope"), sync=True)
