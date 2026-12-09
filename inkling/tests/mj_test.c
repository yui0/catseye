// Majorana kernel check: decodes one expert matrix of a packed layer file with mj_decode_full / mj_matmul and dumps
// W (float32) and W x to files, for tests/check_majorana.py to compare with decode.py.
#define MJ_FULL
#define CATS_INFER_ONLY
#include "../../catseye.h"
#include "../majorana.h"
static const uint8_t *raw(cats_st *s, const char *fmt, const char *a, const char *b, const char *c, const cats_st_tensor **tt)
{
	char nm[256]; snprintf(nm, sizeof(nm), fmt, a, b, c);
	const cats_st_tensor *t = cats_st_find(s, nm);
	if (!t) { fprintf(stderr, "missing %s\n", nm); exit(1); }
	if (tt) *tt = t;
	return cats_st_raw(s, t);
}
int main(int argc, char **argv)
{
	if (argc < 7) { fprintf(stderr, "usage: mj_test LAYER.safetensors CODEBOOK.safetensors proj code idx outprefix\n"); return 1; }
	mj_init();
	cats_st L, C;
	if (cats_st_open(&L, argv[1]) || cats_st_open(&C, argv[2])) { fprintf(stderr, "open failed\n"); return 1; }
	const char *proj = argv[3], *code = argv[4];
	const int idx = atoi(argv[5]);
	const int gate = strcmp(proj, "down");
	const int m = gate ? 1152 : 2304, n = gate ? 2304 : 1152;
	mj_book *bk = (mj_book*)calloc(1, sizeof(*bk));
	uint8_t tlo[2][4][64];
	char nm[64];
	for (int k = 0; k < 4; k++) {
		snprintf(nm, sizeof(nm), "v1.e.k%d", k + 1); memcpy(tlo[0][k], cats_st_raw(&C, cats_st_find(&C, nm)), 64);
		snprintf(nm, sizeof(nm), "v1.s.k%d", k + 1); memcpy(tlo[1][k], cats_st_raw(&C, cats_st_find(&C, nm)), 64);
	}
	mj_book_build(bk, cats_st_raw(&C, cats_st_find(&C, "v4cc.t256")), tlo);
	const cats_st_tensor *tt;
	mj_mat W = { m, n, 0, gate ? 768 : 384, gate ? 384 : 768, 0, 0, 0, 0, 0, 0 };
	int vsz = 4, K = 0;
	if (!strncmp(code, "v4_", 3)) { const int v = atoi(code + 3); W.code = (v - 50) / 25; W.tab = bk->t256; }
	else { K = atoi(code + 3) / 100; W.code = MJ_V1 + K - 1; W.tab = bk->v1[0][K - 1]; vsz = 1; }
	const int nw = mj_words(W.code), tiles = (m / 16) * (n / 16);
	const uint8_t *tr = raw(&L, "%s.%s.%s", proj, code, "trellis", &tt);
	W.tr = tr + (size_t)idx * tiles * nw * 2;
	const uint8_t *g = raw(&L, "%s.%s.%s", proj, code, "wave_gamma", &tt);
	W.gamma = g + (size_t)idx * tt->shape[1] * 2;
	const uint8_t *su = raw(&L, "%s.%s.%s", proj, code, "su_bits", &tt);
	W.su = su + (size_t)idx * tt->shape[1];
	const uint8_t *sv = raw(&L, "%s.%s.%s", proj, code, "sv_bits", &tt);
	W.sv = sv + (size_t)idx * tt->shape[1];
	const uint8_t *ws = raw(&L, "%s.%s.%s", proj, code, "wscale", NULL);
	memcpy(&W.ws, ws + 4 * idx, 4);
	(void)vsz;
	float *Wf = (float*)malloc((size_t)m * n * 4);
	mj_decode_full(&W, Wf, 0);
	srand(7);
	const int nt = 3;
	float *x = (float*)malloc((size_t)nt * n * 4), *y = (float*)malloc((size_t)nt * m * 4), *xr = (float*)malloc((size_t)nt * n * 4), *yr = (float*)malloc((size_t)nt * m * 4);
	for (int i = 0; i < nt * n; i++) x[i] = (float)rand() / RAND_MAX - 0.5f;
	mj_matmul(&W, y, m, x, n, nt, xr, yr);
	double err = 0, ref = 0;
	for (int t = 0; t < nt; t++) for (int r = 0; r < m; r++) {
		double s = 0;
		for (int c = 0; c < n; c++) s += (double)Wf[(size_t)r * n + c] * x[(size_t)t * n + c];
		err += (s - y[(size_t)t * m + r]) * (s - y[(size_t)t * m + r]); ref += s * s;
	}
	fprintf(stderr, "matmul vs full decode: rel err %.3g (ws=%g, code=%d)\n", sqrt(err / ref), W.ws, W.code);
	char p[512];
	snprintf(p, sizeof(p), "%s.W.f32", argv[6]); FILE *f = fopen(p, "wb"); fwrite(Wf, 4, (size_t)m * n, f); fclose(f);
	snprintf(p, sizeof(p), "%s.x.f32", argv[6]); f = fopen(p, "wb"); fwrite(x, 4, (size_t)nt * n, f); fclose(f);
	snprintf(p, sizeof(p), "%s.y.f32", argv[6]); f = fopen(p, "wb"); fwrite(y, 4, (size_t)nt * m, f); fclose(f);
	return 0;
}
