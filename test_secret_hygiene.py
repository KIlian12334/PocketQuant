import re
import subprocess
from pathlib import Path


OPENAI_KEY_PATTERN = re.compile(r"sk-[A-Za-z0-9_-]{20,}")


def test_repository_contains_no_openai_secret_values():
    tracked = subprocess.check_output(
        ["git", "ls-files", "-z"],
        text=False,
    ).decode("utf-8").split("\0")
    findings = []
    for filename in tracked:
        if not filename:
            continue
        path = Path(filename)
        if not path.is_file() or path.suffix.lower() in {
            ".ico",
            ".jpg",
            ".jpeg",
            ".png",
            ".pyc",
        }:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if OPENAI_KEY_PATTERN.search(text):
            findings.append(filename)
    assert findings == []


def test_local_settings_and_hardcoded_beta_code_are_not_shipped():
    assert not Path("settings.json").exists()
    frontend = Path("frontend.py").read_text(encoding="utf-8")
    assert "DEFAULT_BETA_ACCESS_CODE" not in frontend
    assert 'os.getenv("POCKETQUANT_ACCESS_CODE", "")' in frontend
