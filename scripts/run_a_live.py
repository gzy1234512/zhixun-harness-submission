"""Load a local ignored credential file and use the project's existing shared ledger."""
import os
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    env_file = root / ".env"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8-sig").splitlines():
            if line.strip() and not line.lstrip().startswith("#"):
                name, value = line.split("=", 1)
                os.environ.setdefault(name.strip(), value.strip())
    ledger = os.environ.get("CONTEST_104_LEDGER_DIRECTORY")
    if not ledger or not (Path(ledger) / "cost-ledger.json").is_file():
        raise ValueError("point CONTEST_104_LEDGER_DIRECTORY at the existing authorized project ledger")
    from scripts.check_contest_104 import main as check
    check()


if __name__ == "__main__":
    main()
