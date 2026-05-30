# ruff: noqa: I001
from multiprocessing import freeze_support

from qwen3_live_tts.__main__ import main


if __name__ == "__main__":
    freeze_support()
    main()
