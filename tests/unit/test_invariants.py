from pathlib import Path
from src.pipeline import run_pipeline


def test_sample_pipeline_runs() -> None:
    processed = run_pipeline(Path("data/sample_calls.jsonl"))
    assert processed == 2
