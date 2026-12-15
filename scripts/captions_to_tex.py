from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CAPTIONS = REPO / "paper" / "figures" / "RATCHET_CAPTIONS.md"
MAIN = ["architecture", "masking", "mechanism", "benchmarks", "matched", "localisation"]
SUPP = ["method_block"]


def tex(s: str) -> str:
    s = s.replace("\\", r"\textbackslash{}")
    s = re.sub(r"`([^`]*)`", r"\\texttt{\1}", s)
    s = re.sub(r"\bh_c\b", r"$h_c$", s)
    s = s.replace("_", r"\_").replace("$h\\_c$", "$h_c$").replace("%", r"\%").replace("&", r"\&")
    s = s.replace(" vs ", " vs.\\ ").replace("-SD", "-SD")
    s = re.sub(r"(\d)-(\d)", r"\1--\2", s)
    return s


def block(name: str, cap: str, width: str = r"\textwidth") -> str:
    return (f"\\begin{{figure}}[h!]\n\\centering\n\\includegraphics[width={width}]{{ratchet_{name}}}\n"
            f"\\caption{{{tex(cap)}}}\n\\label{{fig:{name}}}\n\\end{{figure}}\n")


def main():
    text = CAPTIONS.read_text(encoding="utf-8")
    caps = dict(re.findall(r"^## (\w+)\n\n(.+?)(?=\n\n## |\Z)", text, flags=re.S | re.M))
    caps = {k: " ".join(v.split()) for k, v in caps.items()}
    out = REPO / "paper" / "manuscript" / "sections" / "95_figures.tex"
    out.write_text("\\section*{Figure Captions}\n\n" + "\n".join(block(n, caps[n]) for n in MAIN), encoding="utf-8")
    sup = REPO / "paper" / "manuscript" / "supplementary" / "figures_supp.tex"
    sup.write_text("\n".join(block(n, caps[n]).replace("{fig:", "{sfig:") for n in SUPP), encoding="utf-8")
    print("wrote", out.name, "and", sup.name, f"({len(MAIN)} + {len(SUPP)} captions)")


if __name__ == "__main__":
    main()
