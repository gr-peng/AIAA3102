"""Run interactively: save a course key locally without echoing or logging it."""
import getpass
import os
from pathlib import Path


def main():
    key = getpass.getpass("Course AIGC API key (hidden): ").strip()
    if not key or any(c.isspace() for c in key):
        raise SystemExit("Key is empty or contains whitespace; nothing saved.")
    directory = Path(__file__).resolve().parent / ".secrets"
    directory.mkdir(mode=0o700, exist_ok=True)
    directory.chmod(0o700)
    path = directory / "school_api_key"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.fchmod(fd, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(key + "\n")
    print("Key saved locally with mode 600. Its value has not been printed.")


if __name__ == "__main__":
    main()
