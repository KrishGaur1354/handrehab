"""Pull the screenshots and benchmark results the app captured on a Pi, then rebuild the slides on this laptop.

  python tools/sync_pi_and_build.py --host lps-pi4@10.121.117.35 --deck RAW.pptx [--out DECK.pptx]

The app takes the screenshots itself (F12, and automatically on Finish and save); this only copies them.
It never starts the app or the camera on the Pi. Copied files go to data/evidence and data/bench, existing files
are kept, and the deck is rebuilt from the newest captures with tools/build_final_deck.py.
"""
import argparse
import subprocess
import sys
import tarfile
import io
from pathlib import Path


def pull(host: str, remote_dir: str) -> int:
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host,
           f"cd {remote_dir} && tar czf - data/evidence data/bench/*.json 2>/dev/null"]
    res = subprocess.run(cmd, capture_output=True, timeout=300)
    if res.returncode != 0 or not res.stdout:
        sys.exit(f"could not reach {host}: {res.stderr.decode(errors='replace').strip() or 'no data'}")
    n = 0
    with tarfile.open(fileobj=io.BytesIO(res.stdout), mode="r:gz") as tar:
        for member in tar.getmembers():
            if not member.isfile() or ".." in member.name:
                continue
            if Path(member.name).exists():
                continue
            tar.extract(member, ".")
            n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="lps-pi4@10.121.117.35")
    ap.add_argument("--remote-dir", default="~/handrehab")
    ap.add_argument("--deck", help="source deck (.pptx) to rebuild from; omit to only copy files")
    ap.add_argument("--out", default=str(Path.home() / "Downloads" / "M11502801_M11402822_final.pptx"))
    ap.add_argument("--date", default=None)
    a = ap.parse_args()
    print(f"copied {pull(a.host, a.remote_dir)} new files from {a.host}")
    if a.deck:
        cmd = [sys.executable, str(Path(__file__).with_name("build_final_deck.py")), a.deck, a.out]
        if a.date:
            cmd += ["--date", a.date]
        sys.exit(subprocess.run(cmd).returncode)


if __name__ == "__main__":
    main()
