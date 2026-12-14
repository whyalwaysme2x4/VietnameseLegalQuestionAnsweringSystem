"""Hidden supervisor for the single-question native reranker experiment."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation_tools import launch_claude55_refusal10 as launcher


if __name__ == '__main__':
    launcher.RUN = ROOT / 'runs/claude_sonnet55_question10_with_rerank_20261213'
    original_popen = launcher.subprocess.Popen
    original_dumps = launcher.json.dumps

    def dumps(value, *args, **kwargs):
        if isinstance(value, dict) and 'fresh_outputs' in value:
            value = {**value, 'positions': [10], 'count': 1, 'reranker': True}
        return original_dumps(value, *args, **kwargs)

    def popen(command, **kwargs):
        command = list(command)
        assert command[-1] == str(ROOT / 'evaluation_tools/claude55_refusal10.py')
        command[-1] = str(ROOT / 'evaluation_tools/sonnet_question10_with_rerank.py')
        return original_popen(command, **kwargs)

    launcher.subprocess.Popen = popen
    launcher.json.dumps = dumps
    launcher.main()
