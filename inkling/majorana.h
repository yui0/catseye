//---------------------------------------------------------
//	Cat's eye
//
//		©2026 Yuichiro Nakada
//---------------------------------------------------------

// Majorana-1 (SyzygyResearch, Inkling-2-Mini at 1.716 bits per weight, "inkling_packed_v1") kernels.
//
// A weight matrix W [m][n] is stored as trellis-coded quantization (QTIP style):
//   W = diag(SV) . Rout . (ws * C) . Rin^T . diag(SU)
// C is cut into 16x16 tiles. A tile is a circular bit stream of 16-bit trellis states (tbits bits per step); a state
// is turned into weights by a computed code (4 weights per state for the "v4" rates, 1 for "v1"), and every tile has a
// scale taken from a per-matrix table along a wavefront order. Rin / Rout are random-sign Hadamard rotations (block
// diagonal), SU / SV the sign vectors (1 bit each).
//
// Nothing here ever builds W. mj_matmul() rotates the input, walks the tiles of C one at a time (decoding 256 weights
// into a stack buffer and multiplying them with every token of the batch) and rotates the output back, so an expert
// costs its packed size in memory traffic and a few KB of scratch. The file is memory-mapped, so only the experts a
// token routes to are ever resident.

#ifndef MAJORANA_H
#define MAJORANA_H

#include <stdint.h>
#include <string.h>
#include <math.h>

#define MJ_TILE		16
#define MJ_MAXT		32		// tokens handled per pass of the tile loop

// code ids of a matrix
#define MJ_V4		0		// MJ_V4 + i: v4_050 + 0.25 * i bits per weight (i = 0..8, 0.50 .. 2.50)
#define MJ_V1		16		// MJ_V1 + K - 1: K bits per weight, one weight per state (K = 1..4)
#define MJ_FP4		32		// E2M1 codes + E4M3 scales per 16, no rotation (8 expert matrices of the checkpoint)

static inline int mj_is_v4(int code)	{ return code >= MJ_V4 && code < MJ_V1; }
static inline int mj_is_v1(int code)	{ return code >= MJ_V1 && code < MJ_V1 + 4; }
static inline int mj_tbits(int code)	{ return mj_is_v1(code) ? code - MJ_V1 + 1 : 2 + code; }	// bits per trellis step
static inline int mj_words(int code)	{ return mj_is_v1(code) ? 16 * mj_tbits(code) : 4 * mj_tbits(code); }	// 16-bit words per tile
static inline int mj_code_ok(int code)	{ return mj_is_v1(code) || (mj_is_v4(code) && code <= 8); }

// lookup tables of the computed codes (built from codebook.safetensors by the converter, stored in the model file)
typedef struct {
	float t256[256];		// v4: value of one byte of the multiplicative hash
	float v1[2][4][128];		// v1: [0] experts, [1] everything else; [K - 1][sum of two 6-bit hashes, 0..126]
} mj_book;

typedef struct {
	int m, n, code, rin, rout;	// matrix shape, code id, rotation block sizes (0 = whole dimension)
	float ws;			// matrix scale (FP4: the whole gain)
	const uint8_t *gamma;		// fp16 [rb + cb] tile scales
	const uint8_t *su, *sv;		// sign bits, MSB first
	const uint8_t *tr;		// trellis words [rb * cb][mj_words(code)] (FP4: codes [m][n / 2], scales follow)
	const float *tab;		// the code table of this matrix (t256 or v1[..][K - 1])
} mj_mat;

static inline uint16_t mj_ld16(const uint8_t *p) { uint16_t v; memcpy(&v, p, 2); return v; }

//---------------------------------------------------------
// Hadamard rotations. A block of b = 12 * 2^k elements is (H12 x FWHT_(2^k)) / sqrt(b); a power of two is a plain
// FWHT. tr = 1 applies the transpose (H12 is not symmetric), which is what the input side of a product needs.
static float mj_h12[144];
static int mj_h12_ready;
static void mj_init(void)
{
	if (mj_h12_ready) return;
	const int chi[5] = { 0, 1, -1, -1, 1 };
	int C[6][6];
	for (int i = 0; i < 6; i++) for (int j = 0; j < 6; j++)
		C[i][j] = i == 0 ? (j == 0 ? 0 : 1) : j == 0 ? 1 : chi[((i - j) % 5 + 5) % 5];
	const int A[2][2] = { { 1, 1 }, { 1, -1 } }, B[2][2] = { { 1, -1 }, { -1, -1 } };
	for (int i = 0; i < 6; i++) for (int j = 0; j < 6; j++) for (int a = 0; a < 2; a++) for (int b = 0; b < 2; b++)
		mj_h12[(2 * i + a) * 12 + 2 * j + b] = (float)(C[i][j] * A[a][b] + (i == j ? B[a][b] : 0));
	mj_h12_ready = 1;
}
static void mj_fwht(float *x, int n)
{
	for (int h = 1; h < n; h <<= 1)
		for (int i = 0; i < n; i += 2 * h)
			for (int j = i; j < i + h; j++) { const float a = x[j], b = x[j + h]; x[j] = a + b; x[j + h] = a - b; }
}
static void mj_rot_block(float *x, int b, int tr)
{
	const float s = 1.0f / sqrtf((float)b);
	if ((b & (b - 1)) == 0) { mj_fwht(x, b); for (int i = 0; i < b; i++) x[i] *= s; return; }
	const int M = b / 12;		// b = 12 * 2^k (the only other size the checkpoint uses)
	for (int c = 0; c < 12; c++) mj_fwht(x + (size_t)c * M, M);
	for (int j = 0; j < M; j++) {
		float v[12];
		for (int c = 0; c < 12; c++) v[c] = x[(size_t)c * M + j];
		for (int a = 0; a < 12; a++) {
			float t = 0;
			if (tr) for (int c = 0; c < 12; c++) t += mj_h12[c * 12 + a] * v[c];
			else for (int c = 0; c < 12; c++) t += mj_h12[a * 12 + c] * v[c];
			x[(size_t)a * M + j] = t * s;
		}
	}
}
static void mj_rot(float *x, int N, int blk, int tr)
{
	if (blk <= 0 || blk >= N) blk = N;
	for (int o = 0; o < N; o += blk) mj_rot_block(x + o, blk, tr);
}
static inline float mj_sign(const uint8_t *bits, int i) { return (bits[i >> 3] >> (7 - (i & 7))) & 1 ? 1.0f : -1.0f; }

//---------------------------------------------------------
// tile decoding
static inline unsigned mj_state(const uint8_t *tw, int nw, int tbits, int i)
{
	const int o = i * tbits, w = o >> 4, sh = o & 15;
	const uint32_t hi = mj_ld16(tw + 2 * w), lo = mj_ld16(tw + 2 * (w + 1 == nw ? 0 : w + 1));
	return (((hi << 16) | lo) >> (16 - sh)) & 0xFFFF;
}
static const uint16_t mj_s1[4][2] = { { 0x9097, 0x97AE }, { 0x7AE6, 0xC8B3 }, { 0x7474, 0xAB1D }, { 0x6A78, 0x85CF } };

// One tile into tl[c * 16 + r] (column major, so that the matmul below vectorizes over the 16 rows).
static void mj_tile(float *tl, const uint8_t *tw, int code, const float *tab)
{
	const int tb = mj_tbits(code), nw = mj_words(code);
	if (mj_is_v4(code)) {
		for (int i = 0; i < 64; i++) {
			const uint32_t s = mj_state(tw, nw, tb, i), x1 = s * 0x9E3779B1u, x2 = s * 0x85EBCA6Bu;
			const int r = i >> 2, c = (i & 3) * 4;
			tl[(c + 0) * 16 + r] = tab[(x1 >> 16) & 255];
			tl[(c + 1) * 16 + r] = tab[x1 >> 24];
			tl[(c + 2) * 16 + r] = tab[(x2 >> 16) & 255];
			tl[(c + 3) * 16 + r] = tab[x2 >> 24];
		}
	} else {
		const uint32_t a0 = mj_s1[tb - 1][0], a1 = mj_s1[tb - 1][1];
		for (int i = 0; i < 256; i++) {
			const uint32_t s = mj_state(tw, nw, tb, i);
			tl[(i & 15) * 16 + (i >> 4)] = tab[(((s * a0) & 0xFFFF) >> 10) + (((s * a1) & 0xFFFF) >> 10)];
		}
	}
}
// scale index of tile (r, c) in a matrix of rb x cb tiles (wavefront order; index rb - 1 is never used)
static inline int mj_wave(int r, int c, int rb, int cb)
{
	const int s = r + c;
	return s == cb - 1 ? rb : s > cb - 1 ? rb + cb - 2 - s : rb + cb - 1 - s;
}

//---------------------------------------------------------
// y = W x for nt tokens.
// A tile is decoded into 64 vectors of 4 weights (row r, columns 4q .. 4q + 3 = wt[4r + q]; a v4 state is exactly one
// vector, a v1 tile takes 4 consecutive states), then multiplied with the 16 inputs of its columns (already scaled by
// the tile's gamma): acc[r] += wt[4r + q] * x[4q ..]. The 4 lanes of acc[r] are summed once per 16 rows, so there is no
// transposition and no horizontal add per tile. The decoding is specialized for every code (bits per step known at
// compile time: the bit offsets of all states fold into constants) and shared by all tokens of the batch.
typedef float mj_v4f __attribute__((vector_size(16), aligned(4)));
#if defined(__clang__)
#define MJ_UNROLL(n)	_Pragma("unroll")
#else
#define MJ_UNROLL(n)	_Pragma("GCC unroll 256")
#endif
#define MJ_INL		static inline __attribute__((always_inline))

MJ_INL unsigned mj_st(const uint16_t *w, int i, int TB, int NW)
{
	const int o = i * TB, a = o >> 4, sh = o & 15, b = a + 1 == NW ? 0 : a + 1;
	return ((((uint32_t)w[a] << 16) | w[b]) >> (16 - sh)) & 0xFFFF;
}
MJ_INL void mj_decode_t(mj_v4f *wt, const uint8_t *tr, const float *tab, const int V4, const int TB)
{
	const int NW = V4 ? 4 * TB : 16 * TB;
	uint16_t w[NW];
	memcpy(w, tr, sizeof(w));
	if (V4) {
		MJ_UNROLL(64) for (int i = 0; i < 64; i++) {
			const uint32_t s = mj_st(w, i, TB, NW), x1 = s * 0x9E3779B1u, x2 = s * 0x85EBCA6Bu;
			wt[i] = (mj_v4f){ tab[(x1 >> 16) & 255], tab[x1 >> 24], tab[(x2 >> 16) & 255], tab[x2 >> 24] };
		}
	} else {
		const uint32_t a0 = mj_s1[TB - 1][0], a1 = mj_s1[TB - 1][1];
#define MJ_H(j) ({ const uint32_t s_ = mj_st(w, 4 * i + (j), TB, NW); tab[(((s_ * a0) & 0xFFFF) >> 10) + (((s_ * a1) & 0xFFFF) >> 10)]; })
		MJ_UNROLL(64) for (int i = 0; i < 64; i++) wt[i] = (mj_v4f){ MJ_H(0), MJ_H(1), MJ_H(2), MJ_H(3) };
#undef MJ_H
	}
}
MJ_INL void mj_fma16(mj_v4f *acc, const mj_v4f *wt, const mj_v4f *xg)
{
	MJ_UNROLL(16) for (int r = 0; r < 16; r++) {
		mj_v4f s = acc[r];
		s += wt[4 * r + 0] * xg[0]; s += wt[4 * r + 1] * xg[1]; s += wt[4 * r + 2] * xg[2]; s += wt[4 * r + 3] * xg[3];
		acc[r] = s;
	}
}
typedef struct { const mj_mat *W; const float *xr; float *yr; int nt; } mj_ctx;

MJ_INL void mj_rows_t(const mj_ctx *k, long lo, long hi, const int V4, const int TB)
{
	const mj_mat *W = k->W;
	const int n = W->n, m = W->m, cb = n / MJ_TILE, rb = m / MJ_TILE, tb = (V4 ? 4 * TB : 16 * TB) * 2;
	float g[1024];
	for (int i = 0; i < rb + cb; i++) g[i] = cats_half_to_float(mj_ld16(W->gamma + 2 * i));
	mj_v4f wt[64];
	for (long r = lo; r < hi; r++) {
		const uint8_t *row = W->tr + (size_t)r * cb * tb;
		if (k->nt == 1) {		// decode: the 16 accumulators stay in registers
			mj_v4f acc[16], xg[4];
			for (int i = 0; i < 16; i++) acc[i] = (mj_v4f){ 0, 0, 0, 0 };
			for (int c = 0; c < cb; c++) {
				mj_decode_t(wt, row + (size_t)c * tb, W->tab, V4, TB);
				const float gm = g[mj_wave((int)r, c, rb, cb)];
				const float *x = k->xr + (size_t)c * MJ_TILE;
				for (int q = 0; q < 4; q++) xg[q] = *(const mj_v4f*)(x + 4 * q) * gm;
				mj_fma16(acc, wt, xg);
			}
			for (int i = 0; i < 16; i++) k->yr[(size_t)r * MJ_TILE + i] = (acc[i][0] + acc[i][1]) + (acc[i][2] + acc[i][3]);
			continue;
		}
		for (int t0 = 0; t0 < k->nt; t0 += MJ_MAXT) {
			const int nt = k->nt - t0 < MJ_MAXT ? k->nt - t0 : MJ_MAXT;
			mj_v4f acc[MJ_MAXT][16], xg[4];
			for (int t = 0; t < nt; t++) for (int i = 0; i < 16; i++) acc[t][i] = (mj_v4f){ 0, 0, 0, 0 };
			for (int c = 0; c < cb; c++) {
				mj_decode_t(wt, row + (size_t)c * tb, W->tab, V4, TB);
				const float gm = g[mj_wave((int)r, c, rb, cb)];
				for (int t = 0; t < nt; t++) {
					const float *x = k->xr + (size_t)(t0 + t) * n + (size_t)c * MJ_TILE;
					for (int q = 0; q < 4; q++) xg[q] = *(const mj_v4f*)(x + 4 * q) * gm;
					mj_fma16(acc[t], wt, xg);
				}
			}
			for (int t = 0; t < nt; t++) for (int i = 0; i < 16; i++)
				k->yr[(size_t)(t0 + t) * m + (size_t)r * MJ_TILE + i] = (acc[t][i][0] + acc[t][i][1]) + (acc[t][i][2] + acc[t][i][3]);
		}
	}
}
static void mj_rows(void *vp, long lo, long hi)
{
	const mj_ctx *k = (const mj_ctx*)vp;
	switch (k->W->code) {
	case MJ_V4 + 0: mj_rows_t(k, lo, hi, 1, 2); break;
	case MJ_V4 + 1: mj_rows_t(k, lo, hi, 1, 3); break;
	case MJ_V4 + 2: mj_rows_t(k, lo, hi, 1, 4); break;
	case MJ_V4 + 3: mj_rows_t(k, lo, hi, 1, 5); break;
	case MJ_V4 + 4: mj_rows_t(k, lo, hi, 1, 6); break;
	case MJ_V4 + 5: mj_rows_t(k, lo, hi, 1, 7); break;
	case MJ_V4 + 6: mj_rows_t(k, lo, hi, 1, 8); break;
	case MJ_V4 + 7: mj_rows_t(k, lo, hi, 1, 9); break;
	case MJ_V4 + 8: mj_rows_t(k, lo, hi, 1, 10); break;
	case MJ_V1 + 0: mj_rows_t(k, lo, hi, 0, 1); break;
	case MJ_V1 + 1: mj_rows_t(k, lo, hi, 0, 2); break;
	case MJ_V1 + 2: mj_rows_t(k, lo, hi, 0, 3); break;
	case MJ_V1 + 3: mj_rows_t(k, lo, hi, 0, 4); break;
	}
}

static inline float mj_e4m3(uint8_t v)
{
	const int e = (v >> 3) & 15, m = v & 7;
	const float x = e == 0 ? ldexpf((float)m / 8.0f, -6) : ldexpf(1.0f + (float)m / 8.0f, e - 7);
	return v & 0x80 ? -x : x;
}
static const float mj_fp4_lut[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
// FP4 row lookup uses the same codes and scales as the batched matmul.
static inline void mj_fp4_row(const mj_mat *W, size_t row, float *out)
{
	const size_t n = (size_t)W->n;
	const uint8_t *codes = W->tr + row*(n/2);
	const uint8_t *scales = W->tr + (size_t)W->m*(n/2) + row*(n/16);
	for (size_t b = 0; b < n/16; ++b) {
		float scale = mj_e4m3(scales[b])*W->ws;
		for (size_t j = 0; j < 8; ++j) {
			unsigned packed = codes[b*8+j], lo = packed & 15, hi = packed >> 4;
			out[b*16+2*j] = (lo & 8 ? -mj_fp4_lut[lo & 7] : mj_fp4_lut[lo & 7])*scale;
			out[b*16+2*j+1] = (hi & 8 ? -mj_fp4_lut[hi & 7] : mj_fp4_lut[hi & 7])*scale;
		}
	}
}
typedef struct { const mj_mat *W; const float *x; float *y; int nt; } mj_fp4_ctx;
static void mj_fp4_rows(void *vp, long lo, long hi)
{
	const mj_fp4_ctx *k = (const mj_fp4_ctx*)vp;
	const mj_mat *W = k->W;
	const int n = W->n, nb = n / 16;
	const uint8_t *codes = W->tr, *scales = W->tr + (size_t)W->m * (n / 2);
	float row[4096];
	for (long r = lo; r < hi; r++) {
		for (int b = 0; b < nb; b++) {
			const float sc = mj_e4m3(scales[(size_t)r * nb + b]);
			for (int j = 0; j < 8; j++) {
				const uint8_t q = codes[(size_t)r * (n / 2) + (size_t)b * 8 + j];
				const int lo4 = q & 15, hi4 = q >> 4;
				row[b * 16 + 2 * j] = (lo4 & 8 ? -mj_fp4_lut[lo4 & 7] : mj_fp4_lut[lo4 & 7]) * sc;
				row[b * 16 + 2 * j + 1] = (hi4 & 8 ? -mj_fp4_lut[hi4 & 7] : mj_fp4_lut[hi4 & 7]) * sc;
			}
		}
		for (int t = 0; t < k->nt; t++) {
			float s = 0;
			for (int i = 0; i < n; i++) s += row[i] * k->x[(size_t)t * n + i];
			k->y[(size_t)t * W->m + r] = s * W->ws;
		}
	}
}

// y[t * ldy ...] = W x[t * ldx ...], t < nt. xr / yr: scratch of nt * n / nt * m floats.
static void mj_matmul(const mj_mat *W, float *y, int ldy, const float *x, int ldx, int nt, float *xr, float *yr)
{
	const int m = W->m, n = W->n;
	if (W->code == MJ_FP4) {
		for (int t = 0; t < nt; t++) memcpy(xr + (size_t)t * n, x + (size_t)t * ldx, (size_t)n * sizeof(float));
		mj_fp4_ctx k = { W, xr, yr, nt };
		cats_pfor(m, 16, mj_fp4_rows, &k);
		for (int t = 0; t < nt; t++) memcpy(y + (size_t)t * ldy, yr + (size_t)t * m, (size_t)m * sizeof(float));
		return;
	}
	#pragma omp parallel for schedule(static) if(nt > 1)
	for (int t = 0; t < nt; t++) {
		float *p = xr + (size_t)t * n;
		for (int i = 0; i < n; i++) p[i] = x[(size_t)t * ldx + i] * mj_sign(W->su, i);
		mj_rot(p, n, W->rin, 1);
	}
	mj_ctx k = { W, xr, yr, nt };
	cats_pfor(m / MJ_TILE, 2, mj_rows, &k);
	#pragma omp parallel for schedule(static) if(nt > 1)
	for (int t = 0; t < nt; t++) {
		float *p = yr + (size_t)t * m;
		for (int i = 0; i < m; i++) p[i] *= W->ws;
		mj_rot(p, m, W->rout, 0);
		for (int i = 0; i < m; i++) y[(size_t)t * ldy + i] = p[i] * mj_sign(W->sv, i);
	}
}

//---------------------------------------------------------
// Expert storage in the model file. Per layer two U8 tensors:
//   blk.L.xi  mj_xhdr, then E x mj_xent: where expert e starts in blk.L.xe and the code of its three matrices
//   blk.L.xe  the experts back to back; one expert = gate, up, down records, each padded to 16 bytes
// Record of a trellis matrix: u8 code, 3 pad, f32 ws | fp16 gamma[rb + cb] | su bits | sv bits | trellis words
// (every part padded to 8 bytes). Record of an FP4 matrix: u8 code, 3 pad, f32 gain | codes [m][n / 2] | scales [m][n / 16].
// One expert is a single contiguous 0.5 - 4 MB range, which is what a drive (or the page cache) reads well.
#define MJ_XMAGIC	0x3158584Du		// "MXX1"
typedef struct { uint32_t magic, E; int32_t rot[3][2]; } mj_xhdr;	// 32 bytes; rot: (in, out) block of gate, up, down
typedef struct { uint64_t off; uint8_t code[3], pad[5]; } mj_xent;	// 16 bytes
#define MJ_PAD(x, a)	(((x) + (a) - 1) / (a) * (a))
static inline size_t mj_rec_bytes(int code, int m, int n)
{
	if (code == MJ_FP4) return MJ_PAD(8 + (size_t)m * n / 2 + (size_t)m * n / 16, 16);
	const int rb = m / MJ_TILE, cb = n / MJ_TILE;
	return MJ_PAD(8 + MJ_PAD(2 * (size_t)(rb + cb), 8) + MJ_PAD((size_t)(n + 7) / 8, 8) + MJ_PAD((size_t)(m + 7) / 8, 8) + (size_t)rb * cb * mj_words(code) * 2, 16);
}
// W of a record (m x n); tabs: [0] = t256, [1..4] = experts' v1 tables
static inline void mj_rec_bind(mj_mat *W, const uint8_t *r, int m, int n, int rin, int rout, const mj_book *bk)
{
	const int code = r[0], rb = m / MJ_TILE, cb = n / MJ_TILE;
	memset(W, 0, sizeof(*W));
	W->m = m; W->n = n; W->code = code; W->rin = rin; W->rout = rout;
	memcpy(&W->ws, r + 4, 4);
	if (code == MJ_FP4) { W->tr = r + 8; return; }
	W->gamma = r + 8;
	W->su = W->gamma + MJ_PAD(2 * (size_t)(rb + cb), 8);
	W->sv = W->su + MJ_PAD((size_t)(n + 7) / 8, 8);
	W->tr = W->sv + MJ_PAD((size_t)(m + 7) / 8, 8);
	if (bk) W->tab = mj_is_v1(code) ? bk->v1[0][code - MJ_V1] : bk->t256;
}
// Bind an independently stored FP4 matrix after checking its record bounds.
static inline int mj_fp4_bind(mj_mat *W, const uint8_t *record, size_t size, int rows, int cols)
{
	if (rows < 1 || cols < 16 || cols % 16 || size != mj_rec_bytes(MJ_FP4, rows, cols) ||
	    record[0] != MJ_FP4) return -1;
	mj_rec_bind(W, record, rows, cols, 0, 0, NULL);
	return W->ws > 0 && isfinite(W->ws) ? 0 : -1;
}

// Fixed Gaussian codebook for dense matrices converted with the v4_200 trellis.
#define MJ_DENSE_V4_CODE (MJ_V4 + 6)
static const float mj_dense_v4_table[256] = {
	-2.88563491f, -2.52050222f, -2.33523304f, -2.20657522f, -2.10655409f, -2.02401362f, -1.95332371f, -1.89122924f,
	-1.83567154f, -1.78526249f, -1.73901997f, -1.69622251f, -1.65632387f, -1.61890014f, -1.58361548f, -1.55019904f,
	-1.51842914f, -1.48812190f, -1.45912303f, -1.43130176f, -1.40454625f, -1.37876004f, -1.35385936f, -1.32977095f,
	-1.30643035f, -1.28378055f, -1.26177086f, -1.24035599f, -1.21949532f, -1.19915225f, -1.17929369f, -1.15988962f,
	-1.14091271f, -1.12233801f, -1.10414268f, -1.08630574f, -1.06880788f, -1.05163128f, -1.03475948f, -1.01817721f,
	-1.00187028f, -0.98582550f, -0.97003058f, -0.95447403f, -0.93914510f, -0.92403374f, -0.90913049f, -0.89442648f,
	-0.87991335f, -0.86558324f, -0.85142871f, -0.83744274f, -0.82361870f, -0.80995028f, -0.79643154f, -0.78305681f,
	-0.76982072f, -0.75671813f, -0.74374419f, -0.73089425f, -0.71816387f, -0.70554884f, -0.69304510f, -0.68064879f,
	-0.66835620f, -0.65616378f, -0.64406814f, -0.63206600f, -0.62015423f, -0.60832982f, -0.59658985f, -0.58493154f,
	-0.57335220f, -0.56184923f, -0.55042012f, -0.53906247f, -0.52777394f, -0.51655226f, -0.50539526f, -0.49430081f,
	-0.48326688f, -0.47229148f, -0.46137268f, -0.45050861f, -0.43969745f, -0.42893744f, -0.41822687f, -0.40756407f,
	-0.39694740f, -0.38637529f, -0.37584619f, -0.36535859f, -0.35491102f, -0.34450206f, -0.33413028f, -0.32379433f,
	-0.31349285f, -0.30322454f, -0.29298810f, -0.28278227f, -0.27260580f, -0.26245750f, -0.25233615f, -0.24224058f,
	-0.23216965f, -0.22212221f, -0.21209714f, -0.20209335f, -0.19210973f, -0.18214524f, -0.17219879f, -0.16226935f,
	-0.15235588f, -0.14245737f, -0.13257279f, -0.12270115f, -0.11284146f, -0.10299272f, -0.09315396f, -0.08332421f,
	-0.07350251f, -0.06368789f, -0.05387940f, -0.04407609f, -0.03427702f, -0.02448124f, -0.01468780f, -0.00489578f,
	0.00489578f, 0.01468780f, 0.02448124f, 0.03427702f, 0.04407609f, 0.05387940f, 0.06368789f, 0.07350251f,
	0.08332421f, 0.09315396f, 0.10299272f, 0.11284146f, 0.12270115f, 0.13257279f, 0.14245737f, 0.15235588f,
	0.16226935f, 0.17219879f, 0.18214524f, 0.19210973f, 0.20209335f, 0.21209714f, 0.22212221f, 0.23216965f,
	0.24224058f, 0.25233615f, 0.26245750f, 0.27260580f, 0.28278227f, 0.29298810f, 0.30322454f, 0.31349285f,
	0.32379433f, 0.33413028f, 0.34450206f, 0.35491102f, 0.36535859f, 0.37584619f, 0.38637529f, 0.39694740f,
	0.40756407f, 0.41822687f, 0.42893744f, 0.43969745f, 0.45050861f, 0.46137268f, 0.47229148f, 0.48326688f,
	0.49430081f, 0.50539526f, 0.51655226f, 0.52777394f, 0.53906247f, 0.55042012f, 0.56184923f, 0.57335220f,
	0.58493154f, 0.59658985f, 0.60832982f, 0.62015423f, 0.63206600f, 0.64406814f, 0.65616378f, 0.66835620f,
	0.68064879f, 0.69304510f, 0.70554884f, 0.71816387f, 0.73089425f, 0.74374419f, 0.75671813f, 0.76982072f,
	0.78305681f, 0.79643154f, 0.80995028f, 0.82361870f, 0.83744274f, 0.85142871f, 0.86558324f, 0.87991335f,
	0.89442648f, 0.90913049f, 0.92403374f, 0.93914510f, 0.95447403f, 0.97003058f, 0.98582550f, 1.00187028f,
	1.01817721f, 1.03475948f, 1.05163128f, 1.06880788f, 1.08630574f, 1.10414268f, 1.12233801f, 1.14091271f,
	1.15988962f, 1.17929369f, 1.19915225f, 1.21949532f, 1.24035599f, 1.26177086f, 1.28378055f, 1.30643035f,
	1.32977095f, 1.35385936f, 1.37876004f, 1.40454625f, 1.43130176f, 1.45912303f, 1.48812190f, 1.51842914f,
	1.55019904f, 1.58361548f, 1.61890014f, 1.65632387f, 1.69622251f, 1.73901997f, 1.78526249f, 1.83567154f,
	1.89122924f, 1.95332371f, 2.02401362f, 2.10655409f, 2.20657522f, 2.33523304f, 2.52050222f, 2.88563491f,
};

static inline int mj_dense_v4_bind(mj_mat *W, const uint8_t *record, size_t size, int rows, int cols)
{
	if (rows < 16 || cols < 16 || rows % 16 || cols % 16 ||
	    size != mj_rec_bytes(MJ_DENSE_V4_CODE, rows, cols) || record[0] != MJ_DENSE_V4_CODE) return -1;
	mj_rec_bind(W, record, rows, cols, 16, 16, NULL);
	W->tab = mj_dense_v4_table;
	return W->ws > 0 && isfinite(W->ws) ? 0 : -1;
}

// Decode one 16-row group when both rotations are blocks of 16.
static inline void mj_dense_v4_rows16(const mj_mat *W, int group, float *out)
{
	const int n = W->n, cb = n/16, rb = W->m/16;
	float tile[256];
	for (int c = 0; c < cb; ++c) {
		const int words = mj_words(W->code);
		mj_tile(tile, W->tr+((size_t)group*cb+c)*words*2, W->code, W->tab);
		float scale = W->ws*cats_half_to_float(mj_ld16(W->gamma+2*mj_wave(group,c,rb,cb)));
		for (int i = 0; i < 16; ++i) {
			float row[16];
			for (int j = 0; j < 16; ++j) row[j] = tile[j*16+i];
			mj_fwht(row, 16);
			for (int j = 0; j < 16; ++j)
				tile[j*16+i] = row[j]*mj_sign(W->su,c*16+j);
		}
		for (int j = 0; j < 16; ++j) {
			mj_fwht(tile+j*16, 16);
			for (int i = 0; i < 16; ++i)
				out[(size_t)i*n+c*16+j] = tile[j*16+i]*(scale/16)*mj_sign(W->sv,group*16+i);
		}
	}
}

// the three matrices of expert e
static inline void mj_expert_bind(mj_mat W[3], const uint8_t *xe, const mj_xhdr *h, const mj_xent *x, int e, int H, int I, const mj_book *bk)
{
	size_t o = x[e].off;
	for (int p = 0; p < 3; p++) {
		const int m = p == 2 ? H : I, n = p == 2 ? I : H;
		mj_rec_bind(&W[p], xe + o, m, n, h->rot[p][0], h->rot[p][1], bk);
		o += mj_rec_bytes(xe[o], m, n);
	}
}
static inline size_t mj_expert_bytes(const mj_xent *x, int e, int H, int I)	// size of expert e in blk.L.xe
{
	size_t o = 0;
	for (int p = 0; p < 3; p++) o += mj_rec_bytes(x[e].code[p], p == 2 ? H : I, p == 2 ? I : H);
	return o;
}

// One row of a matrix whose output rotation block is 16 (embedding tables): decodes the 16 rows of its tile row, rotates
// them back and keeps one. out: n floats. Costs 16 * n weights, so a token lookup is a fraction of a millisecond.
static void mj_row_f32(const mj_mat *W, int row, float *out)
{
	const int n = W->n, cb = n / MJ_TILE, rb = W->m / MJ_TILE, nw = mj_words(W->code), r0 = row / 16, ri = row % 16;
	float *F = (float*)malloc((size_t)16 * n * sizeof(float)), tl[256];
	for (int c = 0; c < cb; c++) {
		mj_tile(tl, W->tr + ((size_t)r0 * cb + c) * nw * 2, W->code, W->tab);
		const float gm = cats_half_to_float(mj_ld16(W->gamma + 2 * mj_wave(r0, c, rb, cb))) * W->ws;
		for (int i = 0; i < 16; i++) for (int j = 0; j < 16; j++) F[(size_t)i * n + c * 16 + j] = tl[j * 16 + i] * gm;
	}
	for (int i = 0; i < 16; i++) {
		float *r = F + (size_t)i * n;
		mj_rot(r, n, W->rin, 0);
		for (int j = 0; j < n; j++) r[j] *= mj_sign(W->su, j);
	}
	const float sv = mj_sign(W->sv, row);
	for (int j = 0; j < n; j++) {
		float col[16];
		for (int i = 0; i < 16; i++) col[i] = F[(size_t)i * n + j];
		mj_rot_block(col, 16, 0);
		out[j] = col[ri] * sv;
	}
	free(F);
}

//---------------------------------------------------------
// Whole-matrix decoding (converter only): out [m][n]. fp16 = the dense (attention) variant, which rounds SV * ws to half.
#ifdef MJ_FULL
static void mj_decode_full(const mj_mat *W, float *out, int fp16)
{
	const int m = W->m, n = W->n, cb = n / MJ_TILE, rb = m / MJ_TILE, nw = mj_words(W->code);
	float g[1024];
	for (int i = 0; i < rb + cb; i++) g[i] = cats_half_to_float(mj_ld16(W->gamma + 2 * i));
	const float ws = fp16 ? 1.0f : W->ws;
	#pragma omp parallel for schedule(static)
	for (int r = 0; r < rb; r++) {
		float tl[256];
		for (int c = 0; c < cb; c++) {
			mj_tile(tl, W->tr + ((size_t)r * cb + c) * nw * 2, W->code, W->tab);
			const float gm = g[mj_wave(r, c, rb, cb)] * ws;
			for (int i = 0; i < 16; i++) for (int j = 0; j < 16; j++) out[(size_t)(r * 16 + i) * n + (size_t)c * 16 + j] = tl[j * 16 + i] * gm;
		}
	}
	#pragma omp parallel for schedule(static)
	for (int r = 0; r < m; r++) {
		float *row = out + (size_t)r * n;
		mj_rot(row, n, W->rin, 0);
		for (int j = 0; j < n; j++) row[j] *= mj_sign(W->su, j);
	}
	#pragma omp parallel
	{
		float *col = (float*)malloc((size_t)m * sizeof(float)), *sc = (float*)malloc((size_t)m * sizeof(float));
		for (int i = 0; i < m; i++) {
			const float v = mj_sign(W->sv, i) * (fp16 ? W->ws : 1.0f);
			sc[i] = fp16 ? cats_half_to_float(cats_float_to_half(v)) : v;
		}
		#pragma omp for schedule(static)
		for (int j = 0; j < n; j++) {
			for (int i = 0; i < m; i++) col[i] = out[(size_t)i * n + j];
			mj_rot(col, m, W->rout, 0);
			for (int i = 0; i < m; i++) out[(size_t)i * n + j] = col[i] * sc[i];
		}
		free(col); free(sc);
	}
}
static float mj_e2m5(uint8_t u)		// 1 sign, 2 exponent, 5 mantissa bits, divided by 2
{
	const int e = (u & 0x7F) >> 5, mn = u & 31;
	const float v = e == 0 ? (float)mn / 32.0f : (1.0f + (float)mn / 32.0f) * (float)(1 << (e - 1));
	return (u & 0x80 ? -v : v) / 2.0f;
}
// tlo[sel][K - 1][64]: the low half of the symmetric 127-entry table of each v1 code (sel 0 = experts, 1 = the rest)
static void mj_book_build(mj_book *b, const uint8_t *t256_f16, const uint8_t tlo[2][4][64])
{
	for (int i = 0; i < 256; i++) b->t256[i] = cats_half_to_float(mj_ld16(t256_f16 + 2 * i));
	memset(b->v1, 0, sizeof(b->v1));
	for (int s = 0; s < 2; s++) for (int k = 0; k < 4; k++) {
		float lo[64];
		for (int i = 0; i < 64; i++) lo[i] = mj_e2m5(tlo[s][k][i]);
		for (int i = 0; i < 64; i++) b->v1[s][k][i] = lo[i];
		for (int i = 0; i < 63; i++) b->v1[s][k][64 + i] = -lo[62 - i];
	}
}
#endif

#endif
