"""Use the installed CLI unchanged, allowing slow large-file transfers."""
import os
import sys

os.environ.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
# The upstream CLI uses open(file) without encoding; UTF-8 mode must be set
# at interpreter startup, not only by changing the environment after startup.
if not sys.flags.utf8_mode:
    os.execv(sys.executable, [sys.executable, "-X", "utf8", *sys.argv])

from colab_cli import contents
from colab_cli.cli import main

contents.REQUEST_TIMEOUT = (300, 600)
main()
