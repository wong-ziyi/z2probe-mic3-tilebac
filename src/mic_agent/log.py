"""Flushed, append-only episode records; raw images never enter the log."""
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import numpy as np


def json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist() if value.size <= 32 else {'shape': list(value.shape), 'dtype': str(value.dtype)}
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f'Cannot serialize {type(value)}')


class ActionLogger:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open('a', encoding='utf8')

    def write(self, **record: Any) -> None:
        record.setdefault('t', datetime.now(timezone.utc).isoformat())
        self.file.write(json.dumps(record, default=json_default, allow_nan=False)+'\n')
        self.file.flush()

    def log_step(self, **record: Any) -> None:
        self.write(kind='step', **record)

    def log_header(self, task: str, instrument: str, policy: str, seed: int | None, config: dict, **kwargs: Any) -> None:
        self.write(kind='header', task=task, instrument=instrument, policy=policy, seed=seed, config=config, **kwargs)

    def log_footer(self, final_metric: float | None, ground_truth: dict, n_steps: int, **kwargs: Any) -> None:
        self.write(kind='footer', final_metric=final_metric, ground_truth=ground_truth, n_steps=n_steps, **kwargs)

    def close(self) -> None:
        self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def read_log(path: str | Path) -> list[dict]:
    with open(path, encoding='utf8') as stream:
        return [json.loads(line) for line in stream if line.strip()]
