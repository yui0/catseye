//---------------------------------------------------------
//	Cat's eye - trellis-coded weight encoder (the encoder of the "inkling_packed_v1" format of ../inkling/majorana.h)
//
//		W [m][n]  ->  one record: W ~= diag(SV) Rout (ws C) Rin^T diag(SU), C = tiles of 16x16 values coded by a bitshift trellis
//
//	Majorana-1 ships only the decoder, so this is a clean re-implementation of the quantizer side:
//	  1. incoherence processing: random signs and block Hadamard rotations make every entry ~ Gaussian with one variance,
//	  2. a global scale ws and one gamma per wavefront of tiles (fp16, as the decoder reads them),
//	  3. every tile (64 states of 4 weights, or 256 states of 1 weight) is encoded by a Viterbi search over the 2^16 trellis
//	     states: the state after a step is ((state << tb) | tb new bits) & 0xFFFF, so the best predecessor of s only depends
//	     on h = s >> tb: m[h] = min over the 2^tb states (j << (16 - tb)) | h, which is a vector min over 2^tb slabs, and
//	     cost'[s] = m[s >> tb] + |code(s) - target|^2. The bit stream of a tile is circular (the decoder wraps), so the search
//	     runs twice: free, then with the start / end overlap fixed to the value the first pass ended with.
//	Used by `mme2 quantize -X`. Record layout: mj_rec_* of majorana.h, with byte 1 / 2 = log2 of the rotation blocks.
//---------------------------------------------------------

#ifndef MJ_ENCODE_H
#define MJ_ENCODE_H

#ifndef MJ_FULL
#define MJ_FULL
#endif
#include "../inkling/majorana.h"

#define MJ_NS	65536

typedef struct {
	int code, V4, TB, D, T;		// code id, 4-weight code?, bits per step, weights per state, steps per tile
	float *val[4];			// val[d][s]: d-th weight of state s
	double var;			// mean square of the code values
} mj_cb;

static void mj_cb_init(mj_cb *c, int code, const mj_book *bk)
{
	memset(c, 0, sizeof(*c));
	c->code = code; c->V4 = mj_is_v4(code); c->TB = mj_tbits(code); c->D = c->V4 ? 4 : 1; c->T = c->V4 ? 64 : 256;
	for (int d = 0; d < c->D; d++) c->val[d] = (float*)malloc(MJ_NS * sizeof(float));
	double sq = 0;
	for (uint32_t s = 0; s < MJ_NS; s++) {
		if (c->V4) {
			const uint32_t x1 = s * 0x9E3779B1u, x2 = s * 0x85EBCA6Bu;
			c->val[0][s] = bk->t256[(x1 >> 16) & 255]; c->val[1][s] = bk->t256[x1 >> 24];
			c->val[2][s] = bk->t256[(x2 >> 16) & 255]; c->val[3][s] = bk->t256[x2 >> 24];
		} else {
			const uint32_t a0 = mj_s1[c->TB - 1][0], a1 = mj_s1[c->TB - 1][1];
			c->val[0][s] = bk->v1[0][c->TB - 1][(((s * a0) & 0xFFFF) >> 10) + (((s * a1) & 0xFFFF) >> 10)];
		}
		for (int d = 0; d < c->D; d++) sq += (double)c->val[d][s] * c->val[d][s];
	}
	c->var = sq / ((double)MJ_NS * c->D);
}
static void mj_cb_free(mj_cb *c) { for (int d = 0; d < 4; d++) free(c->val[d]); }

typedef struct { float *cost, *cost2, *dist, *m; uint16_t *bp; } mj_work;
static void mj_work_init(mj_work *w, const mj_cb *c)
{
	w->cost = (float*)malloc(MJ_NS * sizeof(float)); w->cost2 = (float*)malloc(MJ_NS * sizeof(float));
	w->dist = (float*)malloc(MJ_NS * sizeof(float)); w->m = (float*)malloc(MJ_NS * sizeof(float));
	w->bp = (uint16_t*)malloc((size_t)c->T << (16 - c->TB) << 1);
}
static void mj_work_free(mj_work *w) { free(w->cost); free(w->cost2); free(w->dist); free(w->m); free(w->bp); }

// One pass. ov < 0: free start and end; else the start states have s >> TB == ov and the end states s & (H - 1) == ov.
// Returns the cost of the best path; st[T] receives its states.
static float mj_viterbi(const mj_cb *c, const float *tgt, mj_work *w, int ov, uint16_t *st)
{
	const int TB = c->TB, T = c->T, D = c->D, H = 1 << (16 - TB), J = 1 << TB;
	const float INF = 1e30f;
	float *cost = w->cost, *cost2 = w->cost2, *dist = w->dist, *m = w->m;
	for (int i = 0; i < T; i++) {
		const float *t = tgt + (size_t)i * D;
		for (int s = 0; s < MJ_NS; s++) dist[s] = (c->val[0][s] - t[0]) * (c->val[0][s] - t[0]);
		for (int d = 1; d < D; d++) { const float *v = c->val[d]; const float td = t[d]; for (int s = 0; s < MJ_NS; s++) dist[s] += (v[s] - td) * (v[s] - td); }
		if (i == 0) {
			for (int s = 0; s < MJ_NS; s++) cost[s] = dist[s];
			if (ov >= 0) for (int s = 0; s < MJ_NS; s++) if ((s >> TB) != ov) cost[s] = INF;
			continue;
		}
		uint16_t *bj = w->bp + (size_t)i * H;
		for (int h = 0; h < H; h++) { m[h] = cost[h]; bj[h] = 0; }
		for (int j = 1; j < J; j++) {
			const float *slab = cost + (size_t)j * H;
			for (int h = 0; h < H; h++) { const int lt = slab[h] < m[h]; m[h] = lt ? slab[h] : m[h]; bj[h] = lt ? (uint16_t)j : bj[h]; }
		}
		for (int h = 0; h < H; h++) { float *o = cost2 + ((size_t)h << TB); const float *dd = dist + ((size_t)h << TB); const float mh = m[h]; for (int k = 0; k < J; k++) o[k] = mh + dd[k]; }
		float *tmp = cost; cost = cost2; cost2 = tmp;
	}
	int best = -1;
	float bc = INF * 2;
	for (int s = 0; s < MJ_NS; s++) {
		if (ov >= 0 && (s & (H - 1)) != ov) continue;
		if (cost[s] < bc) { bc = cost[s]; best = s; }
	}
	st[T - 1] = (uint16_t)best;
	for (int i = T - 1; i > 0; i--) { const int h = st[i] >> TB; st[i - 1] = (uint16_t)((w->bp[(size_t)i * H + h] << (16 - TB)) | h); }
	return bc;
}
// circular bit stream of a tile from its states (see the decoder, mj_state): B[0..16) = s0, then the low TB bits of s1, s2 ...
static void mj_pack_tile(const mj_cb *c, const uint16_t *st, uint8_t *out)
{
	const int TB = c->TB, T = c->T, nw = mj_words(c->code), total = T * TB;
	memset(out, 0, (size_t)nw * 2);
	uint8_t bits[2048];
	int n = 0;
	for (int b = 15; b >= 0; b--) bits[n++] = (st[0] >> b) & 1;
	for (int i = 1; i < T; i++) for (int b = TB - 1; b >= 0; b--) bits[n++] = (st[i] >> b) & 1;
	for (int k = 0; k < total; k++) if (bits[k]) { uint16_t *wd = (uint16_t*)(out + 2 * (k >> 4)); *wd |= (uint16_t)(0x8000u >> (k & 15)); }
}

static uint32_t mj_hash(uint32_t x) { x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return x; }
static inline int mj_is_pow2(int x) { return x > 0 && (x & (x - 1)) == 0; }

// rate code of "rate" bits per weight: 0.5 .. 2.5 in steps of 0.25 (4 weights per state), or 1 .. 4 (one weight per state)
static int mj_code_from_rate(double rate, int one_weight)
{
	if (one_weight) { const int k = (int)(rate + 0.5); return k >= 1 && k <= 4 ? MJ_V1 + k - 1 : -1; }
	const int i = (int)((rate - 0.5) / 0.25 + 0.5);
	return i >= 0 && i <= 8 ? MJ_V4 + i : -1;
}
static int mj_block_for(int n, int cap) { int b = n & -n; return b > cap ? cap : b; }	// largest power of two dividing n

// Error feedback (GPTQ / LDLQ style, one 16-column tile at a time). H = E[x x^T] of the layer input (n x n, original domain) is
// carried into the rotated domain, H' = M^T H M with M = diag(SU) Rin; then U = upper Cholesky factor of (H' + damp*mean(diag)*I)^-1.
// After a tile column b is coded with error E, the columns to its right take W_rest -= E Ubb^-1 U[b, rest]: the later tiles
// compensate what the earlier ones got wrong in the directions the layer input really uses. Returns U [n][n] or NULL.
static float *mj_feedback_u(const float *H, int n, const uint8_t *su, int rin, double damp)
{
	float *B = (float*)malloc((size_t)n * n * sizeof(float));
	if (!B) return NULL;
	memcpy(B, H, (size_t)n * n * sizeof(float));
	for (int pass = 0; pass < 2; pass++) {
		#pragma omp parallel for schedule(static)
		for (int i = 0; i < n; i++) {
			float *r = B + (size_t)i * n;
			for (int j = 0; j < n; j++) r[j] *= mj_sign(su, j);
			mj_rot(r, n, rin, 1);
		}
		if (pass == 0) for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) { const float t = B[(size_t)i * n + j]; B[(size_t)i * n + j] = B[(size_t)j * n + i]; B[(size_t)j * n + i] = t; }
	}
	double md = 0;
	for (int i = 0; i < n; i++) md += B[(size_t)i * n + i];
	md = md / n * damp + 1e-12;
	double *L = (double*)malloc((size_t)n * n * sizeof(double));
	if (!L) { free(B); return NULL; }
	#pragma omp parallel for schedule(static)
	for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) L[(size_t)i * n + j] = B[(size_t)(n - 1 - i) * n + (n - 1 - j)] + (i == j ? md : 0.0);
	for (int j = 0; j < n; j++) {		// lower Cholesky of the reversed matrix, in place
		double d = L[(size_t)j * n + j];
		for (int k = 0; k < j; k++) d -= L[(size_t)j * n + k] * L[(size_t)j * n + k];
		d = sqrt(d > 1e-30 ? d : 1e-30);
		L[(size_t)j * n + j] = d;
		#pragma omp parallel for schedule(static)
		for (int i = j + 1; i < n; i++) {
			double s = L[(size_t)i * n + j];
			const double *a = L + (size_t)i * n, *b = L + (size_t)j * n;
			for (int k = 0; k < j; k++) s -= a[k] * b[k];
			L[(size_t)i * n + j] = s / d;
		}
	}
	double *X = (double*)calloc((size_t)n * n, sizeof(double));	// X[j][i] = (L^-1)[i][j]
	if (!X) { free(B); free(L); return NULL; }
	#pragma omp parallel for schedule(dynamic, 8)
	for (int j = 0; j < n; j++) {
		double *x = X + (size_t)j * n;
		x[j] = 1.0 / L[(size_t)j * n + j];
		for (int i = j + 1; i < n; i++) {
			const double *l = L + (size_t)i * n;
			double s = 0;
			for (int k = j; k < i; k++) s += l[k] * x[k];
			x[i] = -s / l[i];
		}
	}
	float *U = B;				// reuse: U[i][j] = (L^-1)[n-1-i][n-1-j] = X[n-1-j][n-1-i]
	#pragma omp parallel for schedule(static)
	for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) U[(size_t)i * n + j] = j >= i ? (float)X[(size_t)(n - 1 - j) * n + (n - 1 - i)] : 0.0f;
	free(L); free(X);
	return U;
}

// Encodes W [rows][n] (n % 16 == 0) into *rec (malloc'd, *bytes long); rows are padded with zeros to a multiple of 16.
// rin / rout: rotation blocks (powers of two). Returns the relative error of the encoded matrix (|W - What|^2 / |W|^2, in
// the rotated domain, which equals the error of the weights) or -1.
static double mj_encode_h(const float *W, int rows, int n, int code, int rin, int rout, const mj_book *bk, uint8_t **rec, size_t *bytes, uint32_t seed, const float *H, double damp)
{
	const int m = (rows + 15) / 16 * 16, rb = m / 16, cb = n / 16;
	if (n % 16 || !mj_code_ok(code) || !mj_is_pow2(rin) || !mj_is_pow2(rout) || n % rin || m % rout) return -1;
	mj_cb cbk;
	mj_cb_init(&cbk, code, bk);
	const int nw = mj_words(code);
	uint8_t *su = (uint8_t*)calloc((size_t)(n + 7) / 8, 1), *sv = (uint8_t*)calloc((size_t)(m + 7) / 8, 1);
	for (int j = 0; j < n; j++) if (mj_hash(seed * 2654435761u + (uint32_t)j * 7919u + 1) & 0x100) su[j >> 3] |= (uint8_t)(0x80 >> (j & 7));
	for (int i = 0; i < m; i++) if (mj_hash(seed * 40503u + (uint32_t)i * 104729u + 5) & 0x100) sv[i >> 3] |= (uint8_t)(0x80 >> (i & 7));
	// rotated matrix A = Rout^T diag(SV) W diag(SU) Rin
	float *A = (float*)calloc((size_t)m * n, sizeof(float));
	double wnorm = 0;
	#pragma omp parallel for schedule(static) reduction(+:wnorm)
	for (int i = 0; i < rows; i++) {
		float *r = A + (size_t)i * n;
		const float sg = mj_sign(sv, i);
		for (int j = 0; j < n; j++) { const float v = W[(size_t)i * n + j]; wnorm += (double)v * v; r[j] = v * sg * mj_sign(su, j); }
		mj_rot(r, n, rin, 1);
	}
	#pragma omp parallel
	{
		float *col = (float*)malloc((size_t)m * sizeof(float));
		#pragma omp for schedule(static)
		for (int j = 0; j < n; j++) {
			for (int i = 0; i < m; i++) col[i] = A[(size_t)i * n + j];
			mj_rot(col, m, rout, 1);
			for (int i = 0; i < m; i++) A[(size_t)i * n + j] = col[i];
		}
		free(col);
	}
	double ssq = 0;
	#pragma omp parallel for schedule(static) reduction(+:ssq)
	for (long i = 0; i < (long)m * n; i++) ssq += (double)A[i] * A[i];
	const float ws = (float)sqrt(ssq / ((double)rows * n)) + 1e-12f;
	// gamma per wavefront
	const int nwv = rb + cb;
	double *wsum = (double*)calloc((size_t)nwv, sizeof(double)), *wcnt = (double*)calloc((size_t)nwv, sizeof(double));
	for (int r = 0; r < rb; r++) for (int c = 0; c < cb; c++) {
		const int wv = mj_wave(r, c, rb, cb);
		double s = 0;
		for (int i = 0; i < 16; i++) for (int j = 0; j < 16; j++) { const float v = A[(size_t)(r * 16 + i) * n + c * 16 + j]; s += (double)v * v; }
		wsum[wv] += s; wcnt[wv] += 256;
	}
	uint16_t *gam = (uint16_t*)calloc((size_t)nwv, sizeof(uint16_t));
	float *gf = (float*)malloc((size_t)nwv * sizeof(float));
	for (int w = 0; w < nwv; w++) {
		float g = wcnt[w] > 0 && wsum[w] > 0 ? (float)(sqrt(wsum[w] / wcnt[w]) / ((double)ws * sqrt(cbk.var))) : 1.0f;
		if (g < 1e-4f) g = 1e-4f;
		gam[w] = cats_float_to_half(g); gf[w] = cats_half_to_float(gam[w]);
	}
	const size_t recb = mj_rec_bytes(code, m, n);
	uint8_t *out = (uint8_t*)calloc(recb, 1);
	out[0] = (uint8_t)code; out[1] = (uint8_t)__builtin_ctz((unsigned)rin); out[2] = (uint8_t)__builtin_ctz((unsigned)rout);
	memcpy(out + 4, &ws, 4);
	uint8_t *q = out + 8;
	memcpy(q, gam, (size_t)nwv * 2); q += MJ_PAD((size_t)nwv * 2, 8);
	memcpy(q, su, (size_t)(n + 7) / 8); q += MJ_PAD((size_t)(n + 7) / 8, 8);
	memcpy(q, sv, (size_t)(m + 7) / 8); q += MJ_PAD((size_t)(m + 7) / 8, 8);
	uint8_t *tr = q;
	double err = 0;
	float *U = H ? mj_feedback_u(H, n, su, rin, damp) : NULL;
	if (U) {
		#pragma omp parallel
		{
			mj_work wk;
			mj_work_init(&wk, &cbk);
			float *tg = (float*)malloc((size_t)cbk.T * cbk.D * sizeof(float)), *Wr = (float*)malloc((size_t)16 * n * sizeof(float));
			uint16_t st[256], st2[256];
			const int Hh = 1 << (16 - cbk.TB);
			#pragma omp for schedule(dynamic, 1) reduction(+:err)
			for (int r = 0; r < rb; r++) {
				memcpy(Wr, A + (size_t)r * 16 * n, (size_t)16 * n * sizeof(float));
				for (int c = 0; c < cb; c++) {
					const double sc = (double)ws * gf[mj_wave(r, c, rb, cb)];
					const float inv = (float)(1.0 / sc);
					for (int i = 0; i < cbk.T; i++) for (int d = 0; d < cbk.D; d++) {
						const int row = cbk.V4 ? i >> 2 : i >> 4, col = cbk.V4 ? (i & 3) * 4 + d : i & 15;
						tg[(size_t)i * cbk.D + d] = Wr[(size_t)row * n + c * 16 + col] * inv;
					}
					mj_viterbi(&cbk, tg, &wk, -1, st);
					mj_viterbi(&cbk, tg, &wk, st[cbk.T - 1] & (Hh - 1), st2);
					mj_pack_tile(&cbk, st2, tr + ((size_t)r * cb + c) * nw * 2);
					float E[16][16], X[16][16];
					for (int i = 0; i < cbk.T; i++) for (int d = 0; d < cbk.D; d++) {
						const int row = cbk.V4 ? i >> 2 : i >> 4, col = cbk.V4 ? (i & 3) * 4 + d : i & 15;
						const float qv = (float)(cbk.val[d][st2[i]] * sc);
						const double e0 = (double)A[(size_t)(r * 16 + row) * n + c * 16 + col] - qv;
						err += e0 * e0;
						E[row][col] = Wr[(size_t)row * n + c * 16 + col] - qv;
					}
					if (c + 1 < cb) {
						const float *ub = U + (size_t)(c * 16) * n + c * 16;	// Ubb[k][j] = ub[k * n + j]
						for (int row = 0; row < 16; row++) for (int j = 0; j < 16; j++) {
							float s = E[row][j];
							for (int k = 0; k < j; k++) s -= X[row][k] * ub[(size_t)k * n + j];
							X[row][j] = s / ub[(size_t)j * n + j];
						}
						for (int row = 0; row < 16; row++) for (int k = 0; k < 16; k++) {
							const float x = X[row][k];
							const float *ur = U + (size_t)(c * 16 + k) * n;
							float *w = Wr + (size_t)row * n;
							for (int col = (c + 1) * 16; col < n; col++) w[col] -= x * ur[col];
						}
					}
				}
			}
			free(tg); free(Wr);
			mj_work_free(&wk);
		}
		free(U);
	} else
	#pragma omp parallel
	{
		mj_work wk;
		mj_work_init(&wk, &cbk);
		float *tg = (float*)malloc((size_t)cbk.T * cbk.D * sizeof(float));
		uint16_t st[256], st2[256];
		#pragma omp for schedule(dynamic, 4) reduction(+:err)
		for (long tile = 0; tile < (long)rb * cb; tile++) {
			const int r = (int)(tile / cb), c = (int)(tile % cb);
			const float inv = 1.0f / (ws * gf[mj_wave(r, c, rb, cb)]);
			for (int i = 0; i < cbk.T; i++) for (int d = 0; d < cbk.D; d++) {
				const int row = cbk.V4 ? i >> 2 : i >> 4, col = cbk.V4 ? (i & 3) * 4 + d : i & 15;
				tg[(size_t)i * cbk.D + d] = A[(size_t)(r * 16 + row) * n + c * 16 + col] * inv;
			}
			const int H = 1 << (16 - cbk.TB);
			mj_viterbi(&cbk, tg, &wk, -1, st);
			const int ov = st[cbk.T - 1] & (H - 1);
			const float cst = mj_viterbi(&cbk, tg, &wk, ov, st2);
			mj_pack_tile(&cbk, st2, tr + (size_t)tile * nw * 2);
			const double sc = (double)ws * gf[mj_wave(r, c, rb, cb)];
			err += (double)cst * sc * sc;
		}
		free(tg);
		mj_work_free(&wk);
	}
	free(A); free(su); free(sv); free(wsum); free(wcnt); free(gam); free(gf);
	mj_cb_free(&cbk);
	*rec = out; *bytes = recb;
	return wnorm > 0 ? err / wnorm : 0;
}

static double mj_encode(const float *W, int rows, int n, int code, int rin, int rout, const mj_book *bk, uint8_t **rec, size_t *bytes, uint32_t seed)
{
	return mj_encode_h(W, rows, n, code, rin, rout, bk, rec, bytes, seed, NULL, 0);
}

#endif
