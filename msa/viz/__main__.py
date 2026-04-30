"""Entry point: ``python -m msa.viz`` -> ``streamlit run msa/viz/app.py``."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def main() -> int:
    try:
        from streamlit.web import cli as stcli
    except ImportError:
        print("Streamlit is not installed. Run:  pip install -e \".[viz]\"",
              file=sys.stderr)
        return 1
    app = Path(__file__).with_name("app.py")
    sys.argv = ["streamlit", "run", str(app), "--browser.gatherUsageStats=false",
                *sys.argv[1:]]
    return stcli.main()


if __name__ == "__main__":
    raise SystemExit(main())
