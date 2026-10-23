"""Print what RUN-NEWSROOM-TEST.cmd needs: this PC's office-network address
and the tester passcode, creating the passcode the first time.

    python scripts/newsroom_test_setup.py ip      -> 192.168.4.84
    python scripts/newsroom_test_setup.py code    -> willo-482913
    python scripts/newsroom_test_setup.py code --new   (a fresh passcode)

The passcode lives in NEWSROOM-PASSCODE.txt at the project root, outside
version control. Change it whenever it has gone further than the newsroom.
"""

from __future__ import annotations

import secrets
import socket
import sys
from pathlib import Path

CODE_FILE = Path(__file__).resolve().parent.parent / "NEWSROOM-PASSCODE.txt"


def lan_ip() -> str:
    # A UDP "connect" sends nothing; it only asks the OS which interface would
    # be used, which is the address colleagues on the same network can reach.
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("192.168.0.1", 9))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def code(new: bool = False) -> str:
    if CODE_FILE.exists() and not new:
        existing = CODE_FILE.read_text(encoding="utf-8").strip()
        if existing:
            return existing
    fresh = f"willo-{secrets.randbelow(900000) + 100000}"
    CODE_FILE.write_text(fresh + "\n", encoding="utf-8")
    return fresh


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "ip":
        print(lan_ip())
    elif what == "code":
        print(code(new="--new" in sys.argv))
    else:
        print(__doc__.strip())
        sys.exit(2)
