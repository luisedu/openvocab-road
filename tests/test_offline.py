import subprocess
import sys


def test_importing_ovroad_disables_ultralytics_analytics():
    code = "import ovroad; from ultralytics.utils import ONLINE; from ultralytics.utils.events import Events; print(ONLINE, Events().enabled)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split()[-2:]
    assert out == ["False", "False"]
