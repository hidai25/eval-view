"""The weight examples in docs/EVALUATION_METRICS.md reach the scorer."""

import re
from pathlib import Path

import yaml

from evalview.core.config import ScoringWeights
from evalview.core.loader import TestCaseLoader
from evalview.evaluators.evaluator import Evaluator

DOC = Path(__file__).resolve().parents[1] / "docs" / "EVALUATION_METRICS.md"


def _weight_examples():
    text = DOC.read_text(encoding="utf-8")
    section = text.split("## Customizing Weights", 1)[1].split("\n---", 1)[0]
    return re.findall(r"```yaml\n(.*?)```", section, re.S)


def test_global_weights_example_uses_the_key_run_reads():
    global_example, _ = _weight_examples()

    # `evalview run` reads config["scoring"]["weights"].
    weights = ScoringWeights(**yaml.safe_load(global_example)["scoring"]["weights"])

    assert weights.tool_accuracy == 0.4


def test_per_test_weights_example_overrides_the_defaults(tmp_path):
    _, per_test_example = _weight_examples()
    path = tmp_path / "my-test.yaml"
    path.write_text(per_test_example, encoding="utf-8")
    test_case = TestCaseLoader.load_from_file(path)

    weights = Evaluator(skip_llm_judge=True)._get_weights_for_test(test_case)

    assert weights == {"tool_accuracy": 0.5, "output_quality": 0.3, "sequence_correctness": 0.2}
