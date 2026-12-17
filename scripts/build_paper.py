from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MS = REPO / "paper" / "manuscript"
TEX_BIN = os.environ.get("TEX_BIN") or os.environ.get("TINYTEX_BIN")
ENV = {**os.environ, "PATH": TEX_BIN + os.pathsep + os.environ["PATH"]} if TEX_BIN else dict(os.environ)


def run(cmd, cwd):
    return subprocess.run(cmd, cwd=cwd, env=ENV, capture_output=True, text=True, shell=os.name == "nt")


def latex(cwd: Path, name: str, bib: bool):
    steps = [["pdflatex", "-interaction=nonstopmode", f"{name}.tex"]]
    if bib:
        steps += [["bibtex", name]] + steps * 2
    else:
        steps = steps * 2
    for cmd in steps:
        run(cmd, cwd)
    log = (cwd / f"{name}.log").read_text(encoding="latin-1")
    errors = re.findall(r"^! .*", log, flags=re.M)
    undef = sorted(set(re.findall(r"(?:Citation|Reference) `([^']+)' .*undefined", log)))
    pdf = cwd / f"{name}.pdf"
    print(f"{name}.pdf: {'built' if pdf.exists() else 'NOT built'}; errors {len(errors)}; undefined {len(undef)}")
    for line in errors[:5] + [f"undefined: {u}" for u in undef[:10]]:
        print("  ", line)
    return not errors and pdf.exists()


def main():
    subprocess.run([sys.executable, str(REPO / "scripts" / "captions_to_tex.py")], check=True)
    ok = latex(MS, "main", bib=True) & latex(MS / "supplementary", "supplementary", bib=False)
    subprocess.run([sys.executable, str(REPO / "scripts" / "paper_wordcount.py")])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
