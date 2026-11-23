# Regenerate numbers from result files, then build. Fails if a source file or a selection is missing.
all: numbers/macros.tex
	latexmk -pdf -interaction=nonstopmode main.tex
numbers/macros.tex: numbers/sources.json numbers/gen_macros.py
	python3 numbers/gen_macros.py
.PHONY: all
