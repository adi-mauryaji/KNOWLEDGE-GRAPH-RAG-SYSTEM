"""Test setup for the frontend.

The pages import `utils.*` and `components.*`, which resolve because
`streamlit run app.py` puts the entry script's directory on `sys.path`. Nothing
does that for pytest, so this does.
"""

from __future__ import annotations

import sys
from pathlib import Path

FRONTEND = Path(__file__).resolve().parent.parent
if str(FRONTEND) not in sys.path:
    sys.path.insert(0, str(FRONTEND))
