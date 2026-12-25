import subprocess
import sys


def test_cli_does_not_load_the_gui_toolkit():
    code = "import sys, bbstrader.__main__; sys.exit('tkinter' in sys.modules)"

    result = subprocess.run([sys.executable, "-c", code], capture_output=True)

    assert result.returncode == 0, result.stderr.decode()
