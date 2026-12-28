"""The process in which the letters are read: the video goes on while a sheet is read.

It lives as long as the application (as in ar_wordsearch.__main__.start_tracker). This file is also
loaded by that process, so it must not import Qt.
"""
import multiprocessing as mp
import os
import threading
from concurrent.futures import ProcessPoolExecutor

from ar_wordsearch import arabic, letters


def _end_with_parent():
    """Runs in the new process. If the application is killed, the process must not stay behind."""
    def watch():
        mp.parent_process().join()
        os._exit(0)
    threading.Thread(target=watch, daemon=True).start()


def reading_process():
    """(the process, its first two tasks: they build the letter pictures for both languages)"""
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[name] = "1"
    pool = ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"), initializer=_end_with_parent)
    return pool, [pool.submit(letters.warm_up), pool.submit(arabic.warm_up)]
