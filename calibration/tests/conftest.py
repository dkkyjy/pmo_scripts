"""把仓库根放进 sys.path，使测试能 import ``calibration.rtk_positions`` 与 ``logger_config``。"""

import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
