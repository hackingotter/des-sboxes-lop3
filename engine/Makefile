# Copyright (c) 2026 hackingotter
# SPDX-License-Identifier: MIT

# lop3synth engine. `make -C engine mac` -> build/lop3synth
CC ?= cc
SRC := $(wildcard *.c)
HDR := $(wildcard *.h)
CFLAGS_COMMON := -std=c11 -Wall -Wextra -Werror
OUT := ../build/lop3synth

.PHONY: mac test clean bsl64 bsl64-win
mac: $(OUT)

$(OUT): $(SRC) $(HDR)
	mkdir -p ../build
	clang $(CFLAGS_COMMON) -O3 -mcpu=native -o $@ $(SRC) -lm

test: mac
	$(OUT) selftest

MINGW_CC ?= x86_64-w64-mingw32-gcc
bsl64: ../build/bsl64
bsl64-win: ../build/win/bsl64.exe

BSL64_SRC := bsl64/main.c closure.c circ.c build.c

../build/bsl64: $(BSL64_SRC) $(HDR)
	mkdir -p ../build
	$(CC) $(CFLAGS_COMMON) -I. -O3 -o $@ $(BSL64_SRC) -lm

../build/win/bsl64.exe: $(BSL64_SRC) $(HDR)
	mkdir -p ../build/win
	$(MINGW_CC) $(CFLAGS_COMMON) -I. -O3 -mpopcnt -o $@ $(BSL64_SRC) -lm

clean:
	rm -f $(OUT) ../build/bsl64 ../build/win/bsl64.exe
