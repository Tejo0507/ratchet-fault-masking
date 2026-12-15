from __future__ import annotations

import re
import sys
from pathlib import Path

WORD_LIMIT, FLOAT_LIMIT = 12_000, 15
MAIN = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "paper/manuscript/main.tex"


def strip_comments(s: str) -> str:
    return re.sub(r"(?<!\\)%.*", "", s)


def expand(path: Path, base: Path) -> str:
    s = strip_comments(path.read_text(encoding="utf-8"))

    def sub(m):
        p = (base / m[1]).with_suffix(".tex") if not m[1].endswith(".tex") else base / m[1]
        return expand(p, base) if p.exists() else ""
    return re.sub(r"\\input\{([^}]+)\}", sub, s)


def words(s: str) -> int:
    s = re.sub(r"\\cite[pt]?\*?(\[[^\]]*\])*\{([^}]*)\}", lambda m: " ".join(["CIT"] * len(m[2].split(","))), s)
    s = re.sub(r"\\label\{[^}]*\}", " ", s)
    s = re.sub(r"\\(ref|eqref|autoref)\{[^}]*\}", " X ", s)
    s = re.sub(r"\\begin\{(equation|align)\*?\}.*?\\end\{\1\*?\}", " ", s, flags=re.S)
    s = re.sub(r"\$[^$]*\$", " M ", s)
    s = re.sub(r"\\[a-zA-Z@]+\*?(\[[^\]]*\])?", " ", s)
    s = re.sub(r"[{}~\\]", " ", s)
    return len([w for w in s.split() if re.search(r"[A-Za-z0-9]", w)])


def main():
    full = expand(MAIN, MAIN.parent)
    body = full.split(r"\begin{document}", 1)[-1]
    n_fig = len(re.findall(r"\\begin\{figure\*?\}", body))
    n_tab = len(re.findall(r"\\begin\{table\*?\}", body))
    body = re.sub(r"\\begin\{abstractbox\}.*?\\end\{abstractbox\}", " ", body, flags=re.S)
    body = re.sub(r"\\begin\{(figure|table|algorithm)\*?\}.*?\\end\{\1\*?\}", " ", body, flags=re.S)
    body = body.split(r"\section*{", 1)[0]
    parts = re.split(r"\\section\{([^}]*)\}", body)
    print(f"{'section':<26}{'words':>7}")
    total = 0
    for title, text in zip(parts[1::2], parts[2::2]):
        text = re.sub(r"\\(sub)*section\*?\{[^}]*\}", " ", text)
        n = words(text)
        total += n
        print(f"{title:<26}{n:>7}")
    print(f"{'TOTAL main text':<26}{total:>7}   limit {WORD_LIMIT:,}  ({'OK' if total <= WORD_LIMIT else 'OVER'})")
    print(f"figures {n_fig} + tables {n_tab} = {n_fig + n_tab}   limit {FLOAT_LIMIT}  "
          f"({'OK' if n_fig + n_tab <= FLOAT_LIMIT else 'OVER'})")


if __name__ == "__main__":
    main()
