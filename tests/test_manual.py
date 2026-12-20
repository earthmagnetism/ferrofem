"""Execute the worked numerical examples verbatim from the source distribution."""
from pathlib import Path
import re


def test_manual_worked_examples():
    guide = Path(__file__).resolve().parents[1] / "docs" / "USER_MANUAL.md"
    text = guide.read_text(encoding="utf-8").split("## 8. ", 1)[1].split("## 12. ", 1)[0]
    snippets = re.findall(r"```python\n(.*?)\n```", text, re.S)
    assert len(snippets) == 4
    namespace = {}
    for i, snippet in enumerate(snippets, 8):
        if i < 11:
            namespace = {}
        exec(compile(snippet, f"{guide} section {i}", "exec"), namespace)
        print(f"PASS manual section {i}")


if __name__ == "__main__":
    test_manual_worked_examples()
