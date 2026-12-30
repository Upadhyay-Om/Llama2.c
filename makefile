CC      ?= gcc
CPPFLAGS = -Iinclude
CFLAGS  ?= -O3 -march=native -fno-math-errno -Wall -Wextra
LDLIBS  = -lm
OPENMP  ?= -fopenmp

SRCS = src/main.c src/model.c src/tokenizer.c src/sample.c src/generate.c src/utils.c
HDRS = $(wildcard include/*.h)

.PHONY: all run rundebug runfast runomp clean bench bench-micro profile
all: run

run: $(SRCS) $(HDRS)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(OPENMP) -o run $(SRCS) $(LDLIBS)

bench: bench/bench.c $(HDRS)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(OPENMP) -include bench/compat.h -o bench/bench bench/bench.c src/model.c src/tokenizer.c src/sample.c src/utils.c $(LDLIBS)

# Profiling build: same benchmark with per-phase forward timings (define PROFILE)
profile: bench/bench.c $(HDRS)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(OPENMP) -DPROFILE -include bench/compat.h -o bench/bench-profile bench/bench.c src/model.c src/tokenizer.c src/sample.c src/utils.c $(LDLIBS)

bench-micro: bench/microbench.c $(HDRS)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(OPENMP) -include bench/compat.h -o bench/bench-micro bench/microbench.c src/model.c $(LDLIBS)

clean:
	rm -f run  bench/bench bench/bench-micro bench/bench-profile
