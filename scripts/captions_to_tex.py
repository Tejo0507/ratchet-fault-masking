from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CAPTIONS = REPO / "paper" / "figures" / "RATCHET_CAPTIONS.md"
WIDTH = {"method_block": "0.88\\textwidth"}
MAIN = ["architecture", "method_block", "masking", "mechanism", "benchmarks", "matched", "localisation"]
SUPP = []


def tex(s: str) -> str:
    s = s.replace("\\", r"\textbackslash{}")
    s = re.sub(r"`([^`]*)`", r"\\texttt{\1}", s)
    s = re.sub(r"\bh_c\b", r"$h_c$", s)
    s = s.replace("_", r"\_").replace("$h\\_c$", "$h_c$").replace("%", r"\%").replace("&", r"\&")
    s = s.replace(" vs ", " vs.\\ ").replace("-SD", "-SD")
    s = re.sub(r"(?<![A-Za-z\d])(\d+(?:\.\d+)?)-(\d)", r"\1--\2", s)
    return s


def block(name: str, cap: str, prefix: str = "fig") -> str:
    width = WIDTH.get(name, "\\textwidth")
    return (f"\\begin{{figure}}[tbp]\n\\centering\n\\includegraphics[width={width}]{{ratchet_{name}}}\n"
            f"\\caption{{{tex(cap)}}}\n\\label{{{prefix}:{name}}}\n\\end{{figure}}\n")


def main():
    text = CAPTIONS.read_text(encoding="utf-8")
    caps = dict(re.findall(r"^## (\w+)\n\n(.+?)(?=\n\n## |\Z)", text, flags=re.S | re.M))
    caps = {k: " ".join(v.split()) for k, v in caps.items()}
    fig_dir = REPO / "paper" / "manuscript" / "sections" / "figures"
    fig_dir.mkdir(exist_ok=True)
    for n in MAIN:
        (fig_dir / f"fig_{n}.tex").write_text(block(n, caps[n]), encoding="utf-8")
    sup = REPO / "paper" / "manuscript" / "supplementary" / "figures_supp.tex"
    sup.write_text("\n".join(block(n, caps[n], "sfig") for n in SUPP), encoding="utf-8")
    print(f"wrote {len(MAIN)} figure files in sections/figures and {sup.name}")


if __name__ == "__main__":
    main()
