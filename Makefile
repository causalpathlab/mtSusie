PKG := $(shell cat DESCRIPTION | awk '$$1 == "Package:" { print $$2 }')
VER := $(shell cat DESCRIPTION | awk '$$1 == "Version:" { print $$2 }')

SRC := $(wildcard src/*.cc)
HDR := $(wildcard src/*.hh)

all: $(PKG)_$(VER).tar.gz

clean:
	rm -f src/*.o src/*.so
	rm -f $(PKG)_$(VER).tar.gz
	rm -f man/*.Rd

$(PKG)_$(VER).tar.gz: $(SRC) $(HDR) .Rbuildignore
	rm -f src/*.so $@
	R -e "Rcpp::compileAttributes(verbose=TRUE)"
	R -e "usethis::use_roxygen_md(); roxygen2md::roxygen2md(); devtools::document()"
	R CMD build .

check: $(PKG)_$(VER).tar.gz
	R CMD check $<

install: $(PKG)_$(VER).tar.gz
	R CMD INSTALL $<

site:
	R -e "pkgdown::build_site(); pkgdown::build_articles()"

EIGEN_INC := $(shell Rscript -e 'cat(system.file("include", package="RcppEigen"))')

test-cpp: tests/cpp/test_mt_bf.cc src/mtSusie_mt_bf.hh
	$(CXX) -std=c++14 -O2 -Wall -Wextra -isystem $(EIGEN_INC) $< -o tests/cpp/test_mt_bf
	./tests/cpp/test_mt_bf

# fails if RcppExports or man/ differ from what the sources generate; needs the
# package installed, and prints the files to commit
check-generated:
	Rscript -e 'Rcpp::compileAttributes()' -e 'roxygen2::roxygenise(load_code = "installed")'
	git status --porcelain -- R src man
	test -z "$$(git status --porcelain -- R src man)"
