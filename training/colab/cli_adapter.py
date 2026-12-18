"""Use the installed CLI unchanged, allowing slow large-file transfers."""
from colab_cli import contents
from colab_cli.cli import main

contents.REQUEST_TIMEOUT = (300, 600)
main()
