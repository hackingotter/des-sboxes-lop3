# Copyright (c) 2026 hackingotter
# SPDX-License-Identifier: MIT

CC = cc
CFLAGS = -O3 -std=c11 -Wall -Wextra -Werror
all: ../build/cgp.so
../build/cgp.so: core.c
	mkdir -p ../build
	$(CC) $(CFLAGS) -shared -fPIC $< -o $@

# The Windows target requires a CPU with POPCNT support.
MINGW_CC ?= x86_64-w64-mingw32-gcc
win-popcnt: ../build/win/cgp-popcnt.dll
../build/win/cgp-popcnt.dll: core.c win_compat.h
	mkdir -p ../build/win
	$(MINGW_CC) $(CFLAGS) -mpopcnt -static -shared -include win_compat.h core.c -o $@

# Zen 3 tuned variant for the 5900X (not the default DLL; same source, same -Werror).
win-znver3: ../build/win/cgp-znver3.dll
../build/win/cgp-znver3.dll: core.c win_compat.h
	mkdir -p ../build/win
	$(MINGW_CC) $(CFLAGS) -march=znver3 -static -shared -include win_compat.h core.c -o $@
