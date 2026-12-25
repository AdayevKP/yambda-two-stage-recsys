# yambda-two-stage-recsys
Two-stage music recommender on Yandex's Yambda dataset


## Evaluation

on your machine
```bash
docker build -t yambda-two-stage-recsys .
docker run --rm -it -v "$PWD/data:/app/data" yambda-two-stage-recsys
```

inside the docker container
```bash
python scripts/download_data.py --size 50m
python src/evaluation/evaluate_most_pop.py
```


## Evaluation protocol
[Protocol](./docs/evaluation_protocol.md)

## Evaluation results
[Results](./docs/evaliation_results.md)