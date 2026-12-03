"""shade-adp-gui: start the SHADE Streamlit app locally (needs: pip install "shade-adp[gui]")."""

import os
import subprocess
import sys


def main(argv=None):
    try:
        import streamlit  # noqa: F401
    except ImportError:
        print('The graphical interface needs Streamlit:  pip install "shade-adp[gui]"', file=sys.stderr)
        return 1
    entry = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_streamlit_entry.py')
    cmd = [sys.executable, '-m', 'streamlit', 'run', entry,
           '--browser.gatherUsageStats', 'false'] + list(argv if argv is not None else sys.argv[1:])
    return subprocess.call(cmd)


if __name__ == '__main__':
    sys.exit(main())
