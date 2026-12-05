from django.db import models


class SearchLog(models.Model):
    class Status(models.TextChoices):
        SUCCESS = "success", "Success"
        DEGRADED = "degraded", "Degraded"
        ERROR = "error", "Error"

    query = models.TextField()
    strategy = models.CharField(max_length=50, default="", db_index=True)
    status = models.CharField(
        max_length=16,
        choices=Status.choices,
        default=Status.SUCCESS,
    )
    results_count = models.PositiveIntegerField(default=0)
    latency_ms = models.PositiveIntegerField(null=True, blank=True)
    retrieved_chunk_ids = models.JSONField(default=list, blank=True)
    filters = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return self.query[:80]
