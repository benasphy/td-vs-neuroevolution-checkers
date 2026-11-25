/* Thin wrapper around Cake 1.22 (GPL, M. Fierz / P. Chiochetti) for ctypes.
   Book disabled: booklookup/initbook are stubbed here, book.c is not linked. */
#include <stdio.h>
#include "structs.h"
#include "consts.h"
#include "cakepp.h"

int32 booklookup(struct pos *p, int color) { (void)p; (void)color; return 0; }
int initbook(char fn[1024]) { fn[0] = 0; return 0; }

static int ready = 0;
int cw_init(void) { if (!ready) { initcake(0); ready = 1; } return 1; }

/* depth-based search; returns value, writes the new position */
int cw_move(unsigned *bm, unsigned *bk, unsigned *wm, unsigned *wk, int color, int depth,
            int reset, char *info) {
  struct pos p; int playnow = 0, v;
  cw_init();
  p.bm = *bm; p.bk = *bk; p.wm = *wm; p.wk = *wk;
  v = cake_getmove(&p, color, 1, 1e9, depth, 0x7fffffff, info, &playnow, 0, reset);
  *bm = p.bm; *bk = p.bk; *wm = p.wm; *wk = p.wk;
  return v;
}
