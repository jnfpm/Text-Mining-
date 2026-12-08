# Keep awake - stops Windows from sleeping during long GPU runs

import ctypes
import sys


def keep_computer_awake():
    """Asks Windows not to sleep while this script runs (does nothing on macOS)."""
    if sys.platform != 'win32':
        return
    ES_CONTINUOUS = 0x80000000
    ES_SYSTEM_REQUIRED = 0x00000001
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    print('Windows will not go to sleep while the experiments run.')
