// Majorana kernel speed: mj_matmul on one expert matrix of a packed layer file. OMP_NUM_THREADS selects the threads.
#define MJ_FULL
#define CATS_INFER_ONLY
#include "../../catseye.h"
#include "../majorana.h"
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
int main(int argc, char **argv)
{
	if (argc < 4) { fprintf(stderr, "usage: mj_bench MODEL.safetensors layer nt [reps]\n"); return 1; }
	mj_init();
	cats_st st;
	if (cats_st_open(&st, argv[1])) return 1;
	char nm[64];
	const int L = atoi(argv[2]), nt = atoi(argv[3]), reps = argc > 4 ? atoi(argv[4]) : 50;
	snprintf(nm, sizeof(nm), "blk.%d.xe", L); const uint8_t *xe = cats_st_raw(&st, cats_st_find(&st, nm));
	snprintf(nm, sizeof(nm), "blk.%d.xi", L); const uint8_t *xi = cats_st_raw(&st, cats_st_find(&st, nm));
	mj_xhdr h; memcpy(&h, xi, sizeof(h));
	mj_xent *x = (mj_xent*)malloc(128 * sizeof(mj_xent)); memcpy(x, xi + sizeof(h), 128 * sizeof(mj_xent));
	mj_book *bk = (mj_book*)malloc(sizeof(mj_book)); memcpy(bk, cats_st_raw(&st, cats_st_find(&st, "mj_book")), sizeof(mj_book));
	float *in = (float*)calloc((size_t)nt * 2304, 4), *out = (float*)calloc((size_t)nt * 2304, 4), *xr = (float*)calloc((size_t)nt * 2304, 4), *yr = (float*)calloc((size_t)nt * 2304, 4);
	for (int i = 0; i < nt * 2304; i++) in[i] = (float)(i % 17) / 17 - 0.5f;
	int seen[64] = { 0 };
	for (int e = 0; e < 128; e++) {
		mj_mat W[3];
		mj_expert_bind(W, xe, &h, x, e, 2304, 1152, bk);
		for (int p = 0; p < 3; p++) {
			if (seen[W[p].code] || (W[p].code != 0 && W[p].code != 2 && W[p].code != 4 && W[p].code != 17 && W[p].code != 18)) continue;
			seen[W[p].code] = 1;
			mj_matmul(&W[p], out, 2304, in, 2304, nt, xr, yr);
			const double t0 = now();
			for (int r = 0; r < reps; r++) mj_matmul(&W[p], out, 2304, in, 2304, nt, xr, yr);
			const double ms = (now() - t0) / reps;
			printf("expert %d proj %d code %2d  m=%d n=%d nt=%d: %.3f ms  (%.1f M weights/s)\n", e, p, W[p].code, W[p].m, W[p].n, nt, ms, (double)W[p].m * W[p].n / ms / 1e3);
		}
	}
	return 0;
}
