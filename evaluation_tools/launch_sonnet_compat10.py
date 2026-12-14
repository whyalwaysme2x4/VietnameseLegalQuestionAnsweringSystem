"""Use the existing hidden supervisor for the isolated Sonnet experiment."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation_tools import launch_claude55_refusal10 as launcher


if __name__ == '__main__':
    launcher.RUN = ROOT / 'runs/claude_sonnet55_compat_refusal10_20261213'
    original_popen = launcher.subprocess.Popen

    def popen(command, **kwargs):
        command = list(command)
        assert command[-1] == str(ROOT / 'evaluation_tools/claude55_refusal10.py')
        command[-1] = str(ROOT / 'evaluation_tools/sonnet_compat_refusal10.py')
        return original_popen(command, **kwargs)

    launcher.subprocess.Popen = popen
    launcher.main()
