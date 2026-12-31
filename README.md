# yambda-two-stage-recsys
Two-stage music recommender on Yandex's Yambda dataset


## Evaluation

on your machine
```bash
docker build -t yambda-two-stage-recsys .
docker run --rm -it -v "$PWD/data:/app/data" -v "$PWD/results:/app/results" yambda-two-stage-recsys
```

inside the docker container
```bash
python scripts/download_data.py --size 50m
```


## Evaluation protocol
[Protocol](./docs/evaluation_protocol.md)

## Evaluation results
[Results](./docs/evaluation_results.md)