# Evaluation

## MostPop benchmark

Yambda results description [here](evaluation_protocol.md#measurements-from-benchmark-code) <br>
Mine results could be replicated by running

```bash
uv run scripts/evaluate_most_pop.py --precision 7
```

| Dataset    | Model           | ndcg@10   | ndcg@50   | ndcg@100  | dcg@10    | dcg@50    | dcg@100   | recall@10 | recall@50 | recall@100 | coverage@10 | coverage@50 | coverage@100 |
|------------|-----------------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|------------|-------------|-------------|--------------|
| Yambda-50M | MostPop(yambda) | 0.0172409 | 0.0180040 | 0.0216346 | 0.0743891 | 0.1506917 | 0.2008662 | 0.0158546 | 0.0222292 | 0.0327494  | 0.0000159   | 0.0000795   | 0.0001589    |
| Yambda-50M | MostPop(Mine)   | 0.0172409 | 0.0180040 | 0.0216346 | 0.0743891 | 0.1506917 | 0.2008662 | 0.0158546 | 0.0222292 | 0.0327494  | 0.0000159   | 0.0000795   | 0.0001589    |

Results are matched perfectly up to 7 decimal points, hence I conclude that I replicated benchmark setup and metrics right
and I could evaluate recommenders against them.