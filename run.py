from pathlib import Path
import subprocess
import sys


def main() -> None:
    root = Path(__file__).resolve().parent
    script = root / "DrowsinessDetector.py"
    subprocess.run([sys.executable, str(script)], check=False)


if __name__ == "__main__":
    main()
