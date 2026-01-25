.PHONY: main clean FORCE

main: poster.pdf presentation.pdf

poster.pdf: FORCE
	cd poster && latexmk -pdflatex='lualatex -interaction nonstopmode' -pdf poster.tex
	mv poster/poster.pdf .

# presentation.pdf: FORCE
# 	cd presentation && latexmk -pdflatex='lualatex -interaction nonstopmode' -pdf presentation.tex
# 	mv presentation/presentation.pdf .

clean:
	cd poster && latexmk -C
	cd presentation && latexmk -C
	rm -f poster.pdf presentation.pdf
