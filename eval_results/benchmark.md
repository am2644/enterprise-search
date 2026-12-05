# Enterprise Search Benchmark

Generated: 2026-12-05T08:52:02Z  
Questions: 100 | Top-K: 5 | Gold documents indexed: 100/100

## Retrieval Strategies

| Strategy | Recall@5 | MRR | NDCG@5 | Mean Latency (ms) | P95 Latency (ms) | Fallback Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| vector | 0.8600 | 0.7908 | 0.8082 | 962.9 | 1438.7 | 0.0% |
| keyword | 0.8700 | 0.7548 | 0.7837 | 95.2 | 129.2 | 0.0% |
| hybrid | 0.9300 | 0.8667 | 0.8829 | 790.3 | 1077.5 | 0.0% |
| hybrid_rerank | 0.9900 | 0.9833 | 0.9850 | 1757.7 | 2373.7 | 0.0% |

## Generation Evaluation

Strategy: `hybrid_rerank` | Model: `deepseek-v4-flash` | Scored: 100/100

| Metric | Mean Score (1-5) |
| --- | ---: |
| Faithfulness | 4.97 |
| Answer Relevance | 4.97 |
| Citation Accuracy | 4.98 |
