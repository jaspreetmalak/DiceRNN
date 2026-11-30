# CalcExpert Paper (LaTeX / Overleaf / arXiv Ready)

- **Main manuscript**: [main.tex](file:///C:/Users/jassm/Desktop/Projects/RNN/paper/main.tex)
- **Bibliography**: [references.bib](file:///C:/Users/jassm/Desktop/Projects/RNN/paper/references.bib)
- **Author**: Jaspreet Singh (Independent Researcher)

## How to Compile to PDF
All figures (architecture diagram + comparison and evolution charts) are **100% native vector TikZ / PGFPlots** inside `main.tex` — zero external image files needed.

### Option 1: Overleaf (Fastest, Zero Local Setup)
1. Upload `paper/main.tex` and `paper/references.bib` to a new Overleaf project.
2. Click **Recompile** (`pdfLaTeX`).

### Option 2: Local TeX Live / MiKTeX
```powershell
cd paper
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```
