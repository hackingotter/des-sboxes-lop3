/*
 * Copyright (c) 2026 hackingotter
 * SPDX-License-Identifier: MIT
 */

/* Forced include (-include win_compat.h) for the mingw-w64 Windows DLL build.
   POSIX clock() is process CPU time, but the Windows CRT clock() is wall time,
   so budgets and checkpoints use thread CPU time (each trial is one thread).
   Windows rename() fails when the target exists; checkpoints replace it. */
#ifndef CGP_WIN_COMPAT_H
#define CGP_WIN_COMPAT_H
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#undef near /* legacy empty macros from windows.h; core.c uses these names */
#undef far
#include <stdio.h>
#include <time.h>
static clock_t cgp_cpu_clock(void) {
    FILETIME c, e, k, u;
    if (!GetThreadTimes(GetCurrentThread(), &c, &e, &k, &u)) return (clock_t)-1;
    ULARGE_INTEGER kt = {.LowPart = k.dwLowDateTime, .HighPart = k.dwHighDateTime};
    ULARGE_INTEGER ut = {.LowPart = u.dwLowDateTime, .HighPart = u.dwHighDateTime};
    return (clock_t)((kt.QuadPart + ut.QuadPart) / (10000000ULL / CLOCKS_PER_SEC));
}
/* Retry for up to ~30 s: a reader holding the old checkpoint open (scp, copy,
   antivirus) makes the replace fail, and a failed save aborts the trial. */
static int cgp_rename(const char *from, const char *to) {
    for (int i = 0; i < 300; i++) {
        if (MoveFileExA(from, to, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) return 0;
        Sleep(100);
    }
    return -1;
}
/* msvcrt's getenv reads a copy of the environment taken at CRT start, so it
   never sees os.environ changes Python makes later (DESBOXES_CGP_SLACK and
   DESBOXES_CGP_CHECKPOINT are set per trial). Read the live process block. */
#include <stdlib.h>
static char *cgp_getenv(const char *name) {
    static __thread char buf[2][4096];
    static __thread int i;
    i ^= 1;
    DWORD n = GetEnvironmentVariableA(name, buf[i], sizeof buf[i]);
    return n && n < sizeof buf[i] ? buf[i] : NULL;
}
#define clock() cgp_cpu_clock()
#define rename(a, b) cgp_rename(a, b)
#define getenv(n) cgp_getenv(n)
#endif
#endif
