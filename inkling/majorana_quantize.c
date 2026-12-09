//---------------------------------------------------------
//	Cat's eye
//
//		©2026 Yuichiro Nakada
//---------------------------------------------------------

// Majorana-1 (Inkling-2-Mini at 1.716 bits per weight) -> ONE file for `inkling`.
//
// Input: the Hugging Face repo SyzygyResearch/Majorana-1 ("inkling_packed_v1": packed/experts/L*.safetensors,
// packed/ne/*.safetensors, packed/head/unembed.safetensors, extras.safetensors, config.json, tokenizer.json).
// Output: the same safetensors container inkling_quantize writes (tokenizer and config embedded), except that
//   - the routed experts (89% of the weights) are NOT decoded: their trellis-coded bits are copied as they are, regrouped
//     per expert (blk.L.xe / blk.L.xi, see majorana.h), so the file stays at ~1.7 bits per expert weight and `inkling`
//     expands one 16x16 tile at a time while it multiplies;
//   - the attention matrices, embedding table and output head (which the checkpoint stores at 4 / 2-4 bits with their own
//     codes) are decoded and stored as Q8_0 / Q4_0 blocks like inkling_quantize does.
// Nothing is held in memory longer than one tensor, so a machine with 8 GB can convert: tensors are generated while
// the file is written.

#ifndef _GNU_SOURCE
#define _GNU_SOURCE 1
#endif
#define CATS_INFER_ONLY
#include "../catseye.h"
#define MJ_FULL
#include "majorana.h"

#define NL_MAX		64
#define E_MAX		256

static int H = 2304, NL = 24, E = 128, I = 1152, V = 200058, LS = 6, LE = 18, V_PAD = 201024;
static int refine = 1, dense_only;
static const char *dir;
static mj_book book;

//---------------------------------------------------------
// safetensors header metadata (cats_st skips it): value of a string key as a malloc'd, unescaped C string
static char *meta_get(const cats_st *s, const char *key)
{
	uint64_t hl;
	memcpy(&hl, s->map, 8);
	const char *j = (const char*)s->map + 8, *end = j + hl;
	char pat[96];
	snprintf(pat, sizeof(pat), "\"%s\":\"", key);
	const char *mp = strstr(j, "\"__metadata__\"");
	if (!mp || mp >= end) return NULL;
	const char *p = strstr(mp, pat);
	if (!p || p >= end) return NULL;
	p += strlen(pat);
	char *o = (char*)malloc((size_t)(end - p) + 1);
	size_t n = 0;
	while (p < end && *p != '"') {
		if (*p == '\\' && p + 1 < end) p++;
		o[n++] = *p++;
	}
	o[n] = 0;
	return o;
}
// "key":"value" / "key":number inside a flat JSON object chunk
static int fld_str(const char *c, const char *key, char *out, size_t cap)
{
	char pat[64];
	snprintf(pat, sizeof(pat), "\"%s\":\"", key);
	const char *p = strstr(c, pat);
	if (!p) return -1;
	p += strlen(pat);
	size_t n = 0;
	while (*p && *p != '"' && n + 1 < cap) out[n++] = *p++;
	out[n] = 0;
	return 0;
}
static long fld_num(const char *c, const char *key, long def)
{
	char pat[64];
	snprintf(pat, sizeof(pat), "\"%s\":", key);
	const char *p = strstr(c, pat);
	if (!p) return def;
	p += strlen(pat);
	if (!strncmp(p, "true", 4)) return 1;
	if (!strncmp(p, "false", 5)) return 0;
	return strtol(p, NULL, 10);
}
// calls fn(chunk) for every {...} of a flat JSON array
static void each_obj(const char *arr, void (*fn)(const char*, void*), void *ctx)
{
	const char *p = arr;
	while ((p = strchr(p, '{'))) {
		const char *q = strchr(p, '}');
		if (!q) break;
		char *c = (char*)malloc((size_t)(q - p) + 2);
		memcpy(c, p, (size_t)(q - p) + 1);
		c[q - p + 1] = 0;
		fn(c, ctx);
		free(c);
		p = q + 1;
	}
}

static const uint8_t *must_raw(const cats_st *s, const char *nm, const cats_st_tensor **tt)
{
	const cats_st_tensor *t = cats_st_find(s, nm);
	if (!t) { fprintf(stderr, "missing tensor: %s\n", nm); exit(1); }
	if (tt) *tt = t;
	return cats_st_raw(s, t);
}
static void open_st(cats_st *s, const char *rel)
{
	char p[1024];
	snprintf(p, sizeof(p), "%s/%s", dir, rel);
	if (cats_st_open(s, p)) { fprintf(stderr, "cannot open %s\n", p); exit(1); }
}

//---------------------------------------------------------
// dense tensors of the checkpoint, decoded on demand under their Hugging Face names
typedef struct { char key[192], pfx[16]; int kind, m, n, rin, rout, rc; } dense_t;	// kind: 0 attn trellis, 1 spine mxfp8, 2 spine trellis
static dense_t *dense; static int ndense, dcap;
static cats_st ST_attn, ST_spine, ST_embed, ST_head, ST_extras;
static void add_dense(const char *chunk, void *ctx)
{
	if (ndense == dcap) { dcap = dcap ? dcap * 2 : 512; dense = (dense_t*)realloc(dense, (size_t)dcap * sizeof(dense_t)); }
	dense_t *d = &dense[ndense++];
	memset(d, 0, sizeof(*d));
	fld_str(chunk, "key", d->key, sizeof(d->key));
	fld_str(chunk, "pfx", d->pfx, sizeof(d->pfx));
	d->kind = (int)(intptr_t)ctx;
	d->m = (int)fld_num(chunk, "m", 0); d->n = (int)fld_num(chunk, "n", 0);
	d->rin = (int)fld_num(chunk, "rot_in", 0); d->rout = (int)fld_num(chunk, "rot_out", 0);
	d->rc = (int)fld_num(chunk, "has_rc", 0);
}
static float dq_u8(uint8_t q, float lo, float hi)
{
	const float span = hi - lo;
	return span < 1e-12f ? lo : lo + ((float)q / 255.0f) * span;
}
static float f16_at(const cats_st *s, const char *nm)
{
	return cats_half_to_float(mj_ld16(must_raw(s, nm, NULL)));
}
// A trellis matrix of ne/attn or ne/spine (4-bit "v1" code, one matrix per tensor group `pfx`), decoded in full.
static float *decode_ne(const cats_st *s, const char *pfx, int m, int n, int rin, int rout)
{
	char nm[96];
	mj_mat W;
	memset(&W, 0, sizeof(W));
	W.m = m; W.n = n; W.code = MJ_V1 + 3; W.rin = rin; W.rout = rout; W.tab = book.v1[1][3];
#define T(suffix) (snprintf(nm, sizeof(nm), "%s." suffix, pfx), must_raw(s, nm, NULL))
	W.tr = T("trellis"); W.gamma = T("wave_gamma"); W.su = T("su_bits"); W.sv = T("sv_bits");
	memcpy(&W.ws, T("wscale"), 4);
#undef T
	float *w = (float*)malloc((size_t)m * n * sizeof(float));
	mj_decode_full(&W, w, 1);
	return w;
}
// shape: up to 3 dims; returns a malloc'd float array
static float *get_tensor(const char *name, int *ndim, int64_t shape[3])
{
	shape[0] = shape[1] = shape[2] = 0;
	const cats_st_tensor *t = cats_st_find(&ST_extras, name);
	if (t) {
		const int64_t n = cats_st_numel(t);
		float *d = (float*)malloc((size_t)n * sizeof(float));
		if (cats_st_read_f32(&ST_extras, t, d)) { fprintf(stderr, "cannot read %s\n", name); exit(1); }
		*ndim = t->ndim;
		for (int i = 0; i < t->ndim && i < 3; i++) shape[i] = t->shape[i];
		return d;
	}
	for (int i = 0; i < ndense; i++) {
		if (strcmp(dense[i].key, name)) continue;
		const dense_t *d = &dense[i];
		char nm[96];
		*ndim = 2;
		if (d->kind == 1) {		// MXFP8: E4M3 values, one power-of-two scale per 32
			snprintf(nm, sizeof(nm), "%s.v", d->pfx);
			const cats_st_tensor *tv = NULL;
			const uint8_t *v = must_raw(&ST_spine, nm, &tv);
			snprintf(nm, sizeof(nm), "%s.s", d->pfx);
			const uint8_t *sc = must_raw(&ST_spine, nm, NULL);
			const int64_t r = tv->shape[0], c = tv->shape[1];
			float *o = (float*)malloc((size_t)(r * c) * sizeof(float));
			for (int64_t y = 0; y < r; y++) for (int64_t x = 0; x < c; x++)
				o[y * c + x] = mj_e4m3(v[y * c + x]) * ldexpf(1.0f, (int)sc[y * (c / 32) + x / 32] - 127);
			shape[0] = r; shape[1] = c;
			return o;
		}
		const cats_st *s = d->kind == 0 ? &ST_attn : &ST_spine;
		float *o = decode_ne(s, d->pfx, d->m, d->n, d->rin, d->rout);
		if (d->rc) {		// per-row and per-16-column rescaling
			char a[96], b[96];
			snprintf(nm, sizeof(nm), "%s.r_u8", d->pfx); const uint8_t *ru = must_raw(s, nm, NULL);
			snprintf(nm, sizeof(nm), "%s.c_u8", d->pfx); const uint8_t *cu = must_raw(s, nm, NULL);
			snprintf(a, sizeof(a), "%s.r_lo", d->pfx); snprintf(b, sizeof(b), "%s.r_hi", d->pfx);
			const float rlo = f16_at(s, a), rhi = f16_at(s, b);
			snprintf(a, sizeof(a), "%s.c_lo", d->pfx); snprintf(b, sizeof(b), "%s.c_hi", d->pfx);
			const float clo = f16_at(s, a), chi = f16_at(s, b);
			#pragma omp parallel for schedule(static)
			for (int r = 0; r < d->m; r++) {
				const float rs = dq_u8(ru[r], rlo, rhi);
				for (int c = 0; c < d->n; c++) o[(size_t)r * d->n + c] *= rs * dq_u8(cu[c / 16], clo, chi);
			}
		}
		shape[0] = d->m; shape[1] = d->n;
		return o;
	}
	fprintf(stderr, "missing tensor: %s\n", name);
	exit(1);
}
// shape of a tensor without decoding it
static void tensor_shape(const char *name, int *ndim, int64_t shape[3])
{
	shape[0] = shape[1] = shape[2] = 0;
	const cats_st_tensor *t = cats_st_find(&ST_extras, name);
	if (t) { *ndim = t->ndim; for (int i = 0; i < t->ndim && i < 3; i++) shape[i] = t->shape[i]; return; }
	for (int i = 0; i < ndense; i++) {
		if (strcmp(dense[i].key, name)) continue;
		*ndim = 2;
		if (dense[i].kind == 1) {
			char nm[96];
			snprintf(nm, sizeof(nm), "%s.v", dense[i].pfx);
			const cats_st_tensor *tv = cats_st_find(&ST_spine, nm);
			shape[0] = tv->shape[0]; shape[1] = tv->shape[1];
		} else { shape[0] = dense[i].m; shape[1] = dense[i].n; }
		return;
	}
	fprintf(stderr, "missing tensor: %s\n", name);
	exit(1);
}
static float *must_tensor(const char *fmt, int a, int *nd, int64_t sh[3])
{
	char nm[256];
	snprintf(nm, sizeof(nm), fmt, a);
	return get_tensor(nm, nd, sh);
}
static int has_tensor(const char *fmt, int a)
{
	char nm[256];
	snprintf(nm, sizeof(nm), fmt, a);
	if (cats_st_find(&ST_extras, nm)) return 1;
	for (int i = 0; i < ndense; i++) if (!strcmp(dense[i].key, nm)) return 1;
	return 0;
}

//---------------------------------------------------------
// output: the entries are planned first (names, shapes, sizes), then generated one by one while the file is written
typedef struct ent ent_t;
struct ent {
	char name[96];
	const char *dtype;
	int ndim;
	int64_t shape[4];
	uint64_t bytes;
	void *(*gen)(const ent_t *);		// malloc'd bytes (the writer frees them), or NULL: use data
	const void *data;
	int a, b, c;				// generator arguments
	float *f;
};
static ent_t *ents; static int nent, ecap;
static double total_bytes;
static ent_t *ent_new(const char *name, const char *dtype, int ndim, int64_t s0, int64_t s1, int64_t s2, uint64_t bytes)
{
	if (nent == ecap) { ecap = ecap ? ecap * 2 : 512; ents = (ent_t*)realloc(ents, (size_t)ecap * sizeof(ent_t)); }
	ent_t *e = &ents[nent++];
	memset(e, 0, sizeof(*e));
	snprintf(e->name, sizeof(e->name), "%s", name);
	e->dtype = dtype; e->ndim = ndim; e->shape[0] = s0; e->shape[1] = s1; e->shape[2] = s2; e->bytes = bytes;
	total_bytes += (double)bytes;
	return e;
}

static int parse_type(const char *s)
{
	if (!strcmp(s, "f16")) return CATS_ST_F16;
	if (!strcmp(s, "q8")) return CATS_ST_Q8_0;
	if (!strcmp(s, "q4")) return CATS_ST_Q4_0;
	if (!strcmp(s, "q3")) return CATS_ST_Q3_0;
	return -1;
}
static const char *type_name(int t) { return t == CATS_ST_F16 ? "F16" : t == CATS_ST_Q8_0 ? "Q8_0" : t == CATS_ST_Q3_0 ? "Q3_0" : "Q4_0"; }
static void quantize_row(int type, const float *row, int64_t cols, uint8_t *o)
{
	if (type == CATS_ST_Q4_0) cats_q4_0_quantize_row(row, (size_t)cols, o, refine);
	else if (type == CATS_ST_Q3_0) cats_q3_0_quantize_row(row, (size_t)cols, o, refine);
	else if (type == CATS_ST_Q8_0) cats_q8_0w_quantize_row(row, (size_t)cols, o);
	else for (int64_t k = 0; k < cols; k++) { uint16_t h = cats_float_to_half(row[k]); o[2 * k] = (uint8_t)h; o[2 * k + 1] = (uint8_t)(h >> 8); }
}

// F32 tensor, taken from the checkpoint under HF name `src` when the entry is written (target shape may drop singleton dims)
static void *gen_f32(const ent_t *e)
{
	char nm[256];
	snprintf(nm, sizeof(nm), "%s", (const char*)e->data);
	int nd; int64_t sh[3];
	float *d = get_tensor(nm, &nd, sh);
	return d;
}
static void put_f32(const char *newname, const char *src, int ndim, int64_t s0, int64_t s1, int64_t s2)
{
	int64_t n = s0 * (ndim > 1 ? s1 : 1) * (ndim > 2 ? s2 : 1);
	ent_t *e = ent_new(newname, "F32", ndim, s0, s1, s2, (uint64_t)n * 4);
	e->gen = gen_f32;
	e->data = strdup(src);
}
// the source's own shape, dropping nothing
static void put_same_nm(const char *newname, const char *src)
{
	int nd; int64_t sh[3];
	tensor_shape(src, &nd, sh);
	put_f32(newname, src, nd, sh[0], sh[1], sh[2]);
}
// a 2-D source quantized row by row to `type`
static void *gen_matrix(const ent_t *e)
{
	char nm[256];
	snprintf(nm, sizeof(nm), "%s", (const char*)e->data);
	int nd; int64_t sh[3];
	float *w = get_tensor(nm, &nd, sh);
	const int type = e->a, rows = (int)e->shape[0], cols = (int)e->shape[1];
	const size_t rb = (size_t)cats_st_bytes(type, cols);
	uint8_t *o = (uint8_t*)malloc(rb * (size_t)rows);
	#pragma omp parallel for schedule(static)
	for (int r = 0; r < rows; r++) quantize_row(type, w + (size_t)r * cols, cols, o + (size_t)r * rb);
	free(w);
	return o;
}
static void put_matrix(const char *newname, const char *src, int type, int64_t rows, int64_t cols)
{
	if (type != CATS_ST_F16 && cols % CATS_Q4_0_BLOCK) { fprintf(stderr, "%s: %lld columns are not a multiple of 32\n", src, (long long)cols); exit(1); }
	ent_t *e = ent_new(newname, type_name(type), 2, rows, cols, 0, cats_st_bytes(type, cols) * (uint64_t)rows);
	e->gen = gen_matrix; e->data = strdup(src); e->a = type;
}

//---------------------------------------------------------
// embedding table: 9 groups of 256 trellis states per row (1-4 bits), 9-point DCT across the groups, FWHT, signs
static uint8_t *emb_fmt; static const uint8_t *emb_signs; static int *emb_idx;	// per row: K, index among the rows of that K
static const uint16_t *emb_scale;
static const uint8_t *emb_pk[5];
static void *gen_embed(const ent_t *e)
{
	const int type = e->a, rows = (int)e->shape[0], cols = H;
	const size_t rb = (size_t)cats_st_bytes(type, cols);
	uint8_t *o = (uint8_t*)malloc(rb * (size_t)rows);
	double dct[9][9];
	for (int k = 0; k < 9; k++) for (int n = 0; n < 9; n++) dct[k][n] = cos(M_PI * k * (n + 0.5) / 9) * sqrt((k ? 2.0 : 1.0) / 9);
	#pragma omp parallel
	{
		float *hat = (float*)malloc((size_t)H * sizeof(float)), *y = (float*)malloc((size_t)H * sizeof(float));
		#pragma omp for schedule(static)
		for (int r = 0; r < rows; r++) {
			const int K = emb_fmt[r], nw = 16 * K;
			const float sc = cats_half_to_float(emb_scale[r]);
			const float *tab = book.v1[1][K - 1];
			const uint8_t *pk = emb_pk[K] + (size_t)emb_idx[r] * 9 * nw * 2;
			const uint32_t a0 = mj_s1[K - 1][0], a1 = mj_s1[K - 1][1];
			for (int j = 0; j < 9; j++) for (int i = 0; i < 256; i++) {
				const uint32_t s = mj_state(pk + (size_t)j * nw * 2, nw, K, i);
				hat[j * 256 + i] = tab[(((s * a0) & 0xFFFF) >> 10) + (((s * a1) & 0xFFFF) >> 10)] * sc;
			}
			for (int j = 0; j < 9; j++) for (int d = 0; d < 256; d++) {
				double t = 0;
				for (int i = 0; i < 9; i++) t += dct[i][j] * hat[i * 256 + d];
				y[j * 256 + d] = (float)t;
			}
			for (int j = 0; j < 9; j++) mj_rot_block(y + j * 256, 256, 0);
			for (int i = 0; i < H; i++) y[i] *= mj_sign(emb_signs, i);
			quantize_row(type, y, cols, o + (size_t)r * rb);
		}
		free(hat); free(y);
	}
	return o;
}

// output head: rows sorted by importance in groups of 16 (one of 2-4 bits per group), 16x16 tiles with per-column-block
// gammas, rotation, signs and per-row scales; then an 8-bit per-256-column gain; the 58 chat-token rows are plain bf16
static const uint8_t *hd_signs, *hd_chat, *hd_pk[5], *hd_hgs, *hd_kgrp;
static const uint16_t *hd_sv, *hd_lo, *hd_hi, *hd_cg[5];
static const int32_t *hd_order;
static int *hd_pos, *hd_gidx, hd_nrows, hd_rot, hd_grp, hd_hgs_rows, hd_ngrp;
static void *gen_unembed(const ent_t *e)
{
	const int type = e->a, rows = (int)e->shape[0], cols = H, nb = H / MJ_TILE;
	const size_t rb = (size_t)cats_st_bytes(type, cols);
	uint8_t *o = (uint8_t*)malloc(rb * (size_t)rows);
	#pragma omp parallel
	{
		float *row = (float*)malloc((size_t)H * sizeof(float));
		#pragma omp for schedule(static)
		for (int v = 0; v < rows; v++) {
			if (v >= 200000) {	// chat tokens: bf16 rows
				for (int i = 0; i < H; i++) { uint16_t b = mj_ld16(hd_chat + ((size_t)(v - 200000) * H + i) * 2); uint32_t u = (uint32_t)b << 16; memcpy(&row[i], &u, 4); }
			} else if (hd_pos[v] < 0) memset(row, 0, (size_t)H * sizeof(float));
			else {
				const int p = hd_pos[v], g = p / 16, tr = p % 16, K = hd_kgrp[g], nw = 16 * K;
				const uint8_t *pk = hd_pk[K] + (size_t)hd_gidx[g] * nb * nw * 2;
				const float *tab = book.v1[1][K - 1];
				const uint32_t a0 = mj_s1[K - 1][0], a1 = mj_s1[K - 1][1];
				for (int cb = 0; cb < nb; cb++) {
					float gam = cats_half_to_float(mj_ld16((const uint8_t*)hd_cg[K] + 2 * cb));
					if (gam < 1e-7f) gam = 1e-7f;
					for (int j = 0; j < 16; j++) {
						const uint32_t s = mj_state(pk + (size_t)cb * nw * 2, nw, K, tr * 16 + j);
						row[cb * 16 + j] = tab[(((s * a0) & 0xFFFF) >> 10) + (((s * a1) & 0xFFFF) >> 10)] * gam;
					}
				}
				mj_rot(row, H, hd_rot, 0);
				const float sv = cats_half_to_float(hd_sv[p]);
				for (int i = 0; i < H; i++) row[i] *= mj_sign(hd_signs, i) * sv;
			}
			if (hd_hgs && v < hd_hgs_rows && v < 200000) {
				const float lo = cats_half_to_float(hd_lo[v]), hi = cats_half_to_float(hd_hi[v]);
				for (int i = 0; i < H; i++) row[i] *= dq_u8(hd_hgs[(size_t)v * (H / hd_grp) + i / hd_grp], lo, hi);
			}
			quantize_row(type, row, cols, o + (size_t)v * rb);
		}
		free(row);
	}
	return o;
}

//---------------------------------------------------------
// routed experts of one layer -> blk.L.xe / blk.L.xi
typedef struct { char proj[8], code[16]; int pj, cid; int cnt; const uint8_t *eids, *tr, *gam, *su, *sv, *ws; size_t ne, trs, gams, sus, svs, wss; } grp_t;
typedef struct { grp_t g[64]; int ng; int rot[3][2]; int fp4_n; int fp4_e[16], fp4_p[16]; cats_st st; int L; mj_xent x[E_MAX]; size_t total; int slot_g[3][E_MAX], slot_i[3][E_MAX]; } layer_t;
static layer_t LY[NL_MAX];
static int proj_id(const char *s) { return !strcmp(s, "gate") ? 0 : !strcmp(s, "up") ? 1 : 2; }
static int code_id(const char *s)
{
	if (!strncmp(s, "v4_", 3)) { const int r = atoi(s + 3); return (r - 50) / 25; }	// v4_050 .. v4_250
	if (!strncmp(s, "v1_", 3)) return MJ_V1 + atoi(s + 3) / 100 - 1;
	return -1;
}
static void add_group(const char *chunk, void *ctx)
{
	layer_t *y = (layer_t*)ctx;
	grp_t *g = &y->g[y->ng++];
	memset(g, 0, sizeof(*g));
	fld_str(chunk, "proj", g->proj, sizeof(g->proj)); fld_str(chunk, "code", g->code, sizeof(g->code));
	g->pj = proj_id(g->proj); g->cid = code_id(g->code);
	if (g->cid < 0 || !mj_code_ok(g->cid)) { fprintf(stderr, "unsupported code %s\n", g->code); exit(1); }
}
static void add_fp4(const char *chunk, void *ctx)
{
	layer_t *y = (layer_t*)ctx;
	char pr[8];
	fld_str(chunk, "proj", pr, sizeof(pr));
	y->fp4_p[y->fp4_n] = proj_id(pr); y->fp4_e[y->fp4_n] = (int)fld_num(chunk, "e", -1); y->fp4_n++;
}
static size_t proj_m(int p) { return p == 2 ? H : I; }
static size_t proj_n(int p) { return p == 2 ? I : H; }

static void plan_layer(int L)
{
	layer_t *y = &LY[L];
	char rel[64];
	y->L = L;
	snprintf(rel, sizeof(rel), "packed/experts/L%02d.safetensors", L);
	open_st(&y->st, rel);
	char *groups = meta_get(&y->st, "groups"), *fp4 = meta_get(&y->st, "fp4"), *rot = meta_get(&y->st, "rot_blocks");
	if (!groups || !rot) { fprintf(stderr, "%s: no expert metadata\n", rel); exit(1); }
	each_obj(groups, add_group, y);
	if (fp4) each_obj(fp4, add_fp4, y);
	static const char *pn[3] = { "gate", "up", "down" };
	for (int p = 0; p < 3; p++) {		// "gate":[768,384]
		char pat[32];
		snprintf(pat, sizeof(pat), "\"%s\":[", pn[p]);
		const char *q = strstr(rot, pat);
		if (!q) { fprintf(stderr, "%s: bad rot_blocks\n", rel); exit(1); }
		y->rot[p][0] = atoi(q + strlen(pat));
		const char *c = strchr(q + strlen(pat), ',');
		y->rot[p][1] = atoi(c + 1);
	}
	free(groups); free(fp4); free(rot);
	memset(y->slot_g, -1, sizeof(y->slot_g));
	for (int gi = 0; gi < y->ng; gi++) {
		grp_t *g = &y->g[gi];
		const cats_st_tensor *t;
		char nm[128];
#define F(suffix, var, sz) do { snprintf(nm, sizeof(nm), "%s.%s." suffix, g->proj, g->code); g->var = must_raw(&y->st, nm, &t); g->sz = (size_t)(t->end - t->begin); } while (0)
		F("e_ids", eids, ne); g->cnt = (int)g->ne;
		F("trellis", tr, trs); F("wave_gamma", gam, gams); F("su_bits", su, sus); F("sv_bits", sv, svs); F("wscale", ws, wss);
#undef F
		for (int i = 0; i < g->cnt; i++) { y->slot_g[g->pj][g->eids[i]] = gi; y->slot_i[g->pj][g->eids[i]] = i; }
	}
	for (int k = 0; k < y->fp4_n; k++) y->slot_g[y->fp4_p[k]][y->fp4_e[k]] = -2;
	size_t off = 0;
	for (int e = 0; e < E; e++) {
		mj_xent *x = &y->x[e];
		memset(x, 0, sizeof(*x));
		x->off = off;
		for (int p = 0; p < 3; p++) {
			const int gi = y->slot_g[p][e];
			if (gi == -1) { fprintf(stderr, "layer %d: expert %d has no %s matrix\n", L, e, pn[p]); exit(1); }
			x->code[p] = gi == -2 ? MJ_FP4 : (uint8_t)y->g[gi].cid;
			off += mj_rec_bytes(x->code[p], (int)proj_m(p), (int)proj_n(p));
		}
	}
	y->total = off;
}
static void *gen_xi(const ent_t *e)
{
	const layer_t *y = &LY[e->a];
	uint8_t *o = (uint8_t*)calloc(1, e->bytes);
	mj_xhdr h;
	memset(&h, 0, sizeof(h));
	h.magic = MJ_XMAGIC; h.E = (uint32_t)E;
	for (int p = 0; p < 3; p++) { h.rot[p][0] = y->rot[p][0]; h.rot[p][1] = y->rot[p][1]; }
	memcpy(o, &h, sizeof(h));
	memcpy(o + sizeof(h), y->x, (size_t)E * sizeof(mj_xent));
	return o;
}
static void *gen_xe(const ent_t *en)
{
	layer_t *y = &LY[en->a];
	uint8_t *o = (uint8_t*)calloc(1, en->bytes);
	char nm[160];
	#pragma omp parallel for schedule(dynamic, 1) private(nm)
	for (int e = 0; e < E; e++) {
		size_t off = y->x[e].off;
		for (int p = 0; p < 3; p++) {
			const int m = (int)proj_m(p), n = (int)proj_n(p), code = y->x[e].code[p];
			uint8_t *r = o + off;
			r[0] = (uint8_t)code;
			if (code == MJ_FP4) {	// fp4.<proj>.<e>.{codes, scales, amax, mult}
				static const char *pn[3] = { "gate", "up", "down" };
				const cats_st_tensor *t;
				float amax, mult = 1.0f;
				snprintf(nm, sizeof(nm), "fp4.%s.%d.amax", pn[p], e); memcpy(&amax, must_raw(&y->st, nm, NULL), 4);
				snprintf(nm, sizeof(nm), "fp4.%s.%d.mult", pn[p], e);
				if ((t = cats_st_find(&y->st, nm))) memcpy(&mult, cats_st_raw(&y->st, t), 4);
				const float gain = amax / 2688.0f * mult;
				memcpy(r + 4, &gain, 4);
				snprintf(nm, sizeof(nm), "fp4.%s.%d.codes", pn[p], e); memcpy(r + 8, must_raw(&y->st, nm, NULL), (size_t)m * n / 2);
				snprintf(nm, sizeof(nm), "fp4.%s.%d.scales", pn[p], e); memcpy(r + 8 + (size_t)m * n / 2, must_raw(&y->st, nm, NULL), (size_t)m * n / 16);
			} else {
				const grp_t *g = &y->g[y->slot_g[p][e]];
				const int i = y->slot_i[p][e], rb = m / MJ_TILE, cb = n / MJ_TILE, nw = mj_words(code);
				memcpy(r + 4, g->ws + 4 * (size_t)i, 4);
				uint8_t *q = r + 8;
				const size_t gb = 2 * (size_t)(rb + cb), sub = (size_t)(n + 7) / 8, svb = (size_t)(m + 7) / 8, trb = (size_t)rb * cb * nw * 2;
				if (g->gams != (size_t)g->cnt * gb || g->trs != (size_t)g->cnt * trb) { fprintf(stderr, "layer %d %s.%s: unexpected tensor size\n", y->L, g->proj, g->code); exit(1); }
				memcpy(q, g->gam + (size_t)i * gb, gb); q += MJ_PAD(gb, 8);
				memcpy(q, g->su + (size_t)i * sub, sub); q += MJ_PAD(sub, 8);
				memcpy(q, g->sv + (size_t)i * svb, svb); q += MJ_PAD(svb, 8);
				memcpy(q, g->tr + (size_t)i * trb, trb);
			}
			off += mj_rec_bytes(code, m, n);
		}
	}
	return o;
}

static void *gen_book(const ent_t *e) { (void)e; return memcpy(malloc(sizeof(book)), &book, sizeof(book)); }

static const char *name2(char *buf, size_t cap, const char *fmt, int a) { snprintf(buf, cap, fmt, a); return buf; }
#define NAME2(fmt, a) name2((char[96]){ 0 }, 96, fmt, a)
// cross-pass message queries: (loop layer, [query, key, value, mlp], H) from the two checkpoint tensors
static void *gen_msgq(const ent_t *e)
{
	(void)e;
	const int nl = LE - LS;
	int nd; int64_t sh[3];
	float *a = get_tensor("model.llm.middle_cycle_cross_pass_queries", &nd, sh), *b = get_tensor("model.llm.middle_cycle_cross_pass_kv_queries", &nd, sh);
	float *m = (float*)malloc((size_t)nl * 4 * H * 4);
	for (int i = 0; i < nl; i++) {
		memcpy(m + ((size_t)i * 4 + 0) * H, a + (size_t)(2 * i) * H, (size_t)H * 4);
		memcpy(m + ((size_t)i * 4 + 1) * H, b + (size_t)(2 * i) * H, (size_t)H * 4);
		memcpy(m + ((size_t)i * 4 + 2) * H, b + (size_t)(2 * i + 1) * H, (size_t)H * 4);
		memcpy(m + ((size_t)i * 4 + 3) * H, a + (size_t)(2 * i + 1) * H, (size_t)H * 4);
	}
	free(a); free(b);
	return m;
}

static void write_file(const char *path)
{
	size_t cap = 4096;
	for (int i = 0; i < nent; i++) cap += strlen(ents[i].name) + strlen(ents[i].dtype) + 256;
	char *js = (char*)malloc(cap + 8);
	size_t n = (size_t)snprintf(js, cap, "{\"__metadata__\":{\"format\":\"pt\"}");
	uint64_t off = 0;
	for (int i = 0; i < nent; i++) {
		const ent_t *e = &ents[i];
		n += (size_t)snprintf(js + n, cap - n, ",\"%s\":{\"dtype\":\"%s\",\"shape\":[", e->name, e->dtype);
		for (int d = 0; d < e->ndim; d++) n += (size_t)snprintf(js + n, cap - n, "%s%lld", d ? "," : "", (long long)e->shape[d]);
		n += (size_t)snprintf(js + n, cap - n, "],\"data_offsets\":[%llu,%llu]}", (unsigned long long)off, (unsigned long long)(off + e->bytes));
		off += e->bytes;
	}
	n += (size_t)snprintf(js + n, cap - n, "}");
	while (n % 8) js[n++] = ' ';
	FILE *f = fopen(path, "wb");
	if (!f) { fprintf(stderr, "cannot write %s\n", path); exit(1); }
	const uint64_t hl = n;
	if (fwrite(&hl, 8, 1, f) != 1 || fwrite(js, 1, n, f) != n) { fprintf(stderr, "write failed\n"); exit(1); }
	free(js);
	for (int i = 0; i < nent; i++) {
		const ent_t *e = &ents[i];
		void *buf = e->gen ? e->gen(e) : NULL;
		const void *src = e->gen ? buf : e->data;
		if (fwrite(src, 1, (size_t)e->bytes, f) != e->bytes) { fprintf(stderr, "write failed: %s\n", path); exit(1); }
		free(buf);
		if (e->bytes > (1 << 20)) fprintf(stderr, "%-24s %-5s %9.1f MB\n", e->name, e->dtype, (double)e->bytes / 1048576.0);
	}
	if (fclose(f)) { fprintf(stderr, "write failed: %s\n", path); exit(1); }
}

int main(int argc, char **argv)
{
	const char *out = NULL;
	int attn = CATS_ST_Q8_0, emb = CATS_ST_Q4_0;
	dir = NULL;
	for (int i = 1; i < argc; i++) {
		if (!strcmp(argv[i], "-i") && i + 1 < argc) dir = argv[++i];
		else if (!strcmp(argv[i], "-o") && i + 1 < argc) out = argv[++i];
		else if (!strcmp(argv[i], "-a") && i + 1 < argc) attn = parse_type(argv[++i]);
		else if (!strcmp(argv[i], "-e") && i + 1 < argc) emb = parse_type(argv[++i]);
		else if (!strcmp(argv[i], "--fast")) refine = 0;
		else if (!strcmp(argv[i], "--dense-only")) dense_only = 1;	// test: skip the experts (use with -a f16 -e f16)
		else dir = NULL;
	}
	if (!dir || !out || attn < 0 || emb < 0) {
		fprintf(stderr,
			"Usage: %s -i MAJORANA_DIR -o OUT.safetensors [-a TYPE] [-e TYPE] [--fast]\n"
			"  MAJORANA_DIR  hf download SyzygyResearch/Majorana-1 (packed/, extras.safetensors, config.json, tokenizer.json)\n"
			"  -a  attention matrices (q8 | q4 | q3 | f16, default q8)\n"
			"  -e  embedding / output tables (q4 | q8 | f16, default q4)\n"
			"  The routed experts are copied in their 1.7-bit packed form (about 5.0 GB); the whole file is about 6.1 GB.\n", argv[0]);
		return 1;
	}
	mj_init();
	char path[1024];
	snprintf(path, sizeof(path), "%s/config.json", dir);
	size_t cfg_size;
	char *cfg = cats_read_file(path, &cfg_size);
	if (!cfg) { fprintf(stderr, "cannot read %s\n", path); return 1; }
	double v;
#define CFG(var, key) do { if (!cats_json_num(cfg, key, &v)) var = (int)v; } while (0)
	CFG(H, "hidden_size"); CFG(NL, "num_hidden_layers"); CFG(E, "n_routed_experts"); CFG(I, "intermediate_size");
	CFG(V, "unpadded_vocab_size"); CFG(V_PAD, "vocab_size"); CFG(LS, "core_start"); CFG(LE, "core_end");
#undef CFG
	fprintf(stderr, "hidden %d layers %d experts %d x %d vocab %d loop [%d,%d)\n", H, NL, E, I, V, LS, LE);
	if (E > E_MAX || NL > NL_MAX || H % 256 || I % 16) { fprintf(stderr, "unsupported configuration\n"); return 1; }

	cats_st CB;
	open_st(&CB, "packed/experts/codebook.safetensors");
	{
		uint8_t tlo[2][4][64];
		char nm[32];
		for (int k = 0; k < 4; k++) {
			snprintf(nm, sizeof(nm), "v1.e.k%d", k + 1); memcpy(tlo[0][k], must_raw(&CB, nm, NULL), 64);
			snprintf(nm, sizeof(nm), "v1.s.k%d", k + 1); memcpy(tlo[1][k], must_raw(&CB, nm, NULL), 64);
		}
		mj_book_build(&book, must_raw(&CB, "v4cc.t256", NULL), tlo);
	}
	open_st(&ST_attn, "packed/ne/attn.safetensors"); open_st(&ST_spine, "packed/ne/spine.safetensors");
	open_st(&ST_embed, "packed/ne/embed.safetensors"); open_st(&ST_head, "packed/head/unembed.safetensors");
	open_st(&ST_extras, "extras.safetensors");
	{
		char *m;
		if ((m = meta_get(&ST_attn, "entries"))) { each_obj(m, add_dense, (void*)0); free(m); }
		if ((m = meta_get(&ST_spine, "mxfp8"))) { each_obj(m, add_dense, (void*)1); free(m); }
		if ((m = meta_get(&ST_spine, "trellis"))) { each_obj(m, add_dense, (void*)2); free(m); }
	}
	fprintf(stderr, "%d decoded tensors, %d extras\n", ndense, ST_extras.count);

	// embedding and head decoders
	{
		const cats_st_tensor *t;
		emb_fmt = (uint8_t*)must_raw(&ST_embed, "row_format", &t);
		if (t->shape[0] != V_PAD) { fprintf(stderr, "embedding has %lld rows, expected %d\n", (long long)t->shape[0], V_PAD); return 1; }
		emb_signs = must_raw(&ST_embed, "signs_bits", NULL);
		emb_scale = (const uint16_t*)must_raw(&ST_embed, "row_scale", NULL);
		emb_idx = (int*)malloc((size_t)V_PAD * sizeof(int));
		int cnt[5] = { 0 };
		for (int r = 0; r < V_PAD; r++) {
			if (emb_fmt[r] < 1 || emb_fmt[r] > 4) { fprintf(stderr, "bad embedding row format\n"); return 1; }
			emb_idx[r] = cnt[emb_fmt[r]]++;
		}
		for (int K = 1; K <= 4; K++) {
			char nm[16];
			snprintf(nm, sizeof(nm), "pk.k%d", K);
			if (cnt[K]) { emb_pk[K] = must_raw(&ST_embed, nm, &t); if ((int64_t)t->shape[0] != (int64_t)cnt[K] * 9) { fprintf(stderr, "embedding pk.k%d size mismatch\n", K); return 1; } }
		}
		char *m;
		hd_rot = (m = meta_get(&ST_head, "rot_blk")) ? atoi(m) : 256; free(m);
		hd_nrows = (m = meta_get(&ST_head, "n_rows")) ? atoi(m) : 200000; free(m);
		hd_grp = (m = meta_get(&ST_head, "hgs_group")) ? atoi(m) : 256; free(m);
		hd_hgs_rows = (m = meta_get(&ST_head, "hgs_rows")) ? atoi(m) : 0; free(m);
		hd_signs = must_raw(&ST_head, "signs_bits", NULL);
		hd_chat = must_raw(&ST_head, "chat_bf16", NULL);
		hd_order = (const int32_t*)must_raw(&ST_head, "active_order", NULL);
		hd_kgrp = must_raw(&ST_head, "k_grp", &t); hd_ngrp = (int)t->shape[0];
		hd_sv = (const uint16_t*)must_raw(&ST_head, "sv_f16", NULL);
		hd_pos = (int*)malloc((size_t)V_PAD * sizeof(int));
		for (int i = 0; i < V_PAD; i++) hd_pos[i] = -1;
		for (int p = 0; p < hd_nrows; p++) hd_pos[hd_order[p]] = p;
		hd_gidx = (int*)malloc((size_t)hd_ngrp * sizeof(int));
		int gc[5] = { 0 };
		for (int g = 0; g < hd_ngrp; g++) { if (hd_kgrp[g] < 1 || hd_kgrp[g] > 4) { fprintf(stderr, "bad head group\n"); return 1; } hd_gidx[g] = gc[hd_kgrp[g]]++; }
		for (int K = 1; K <= 4; K++) {
			char nm[32];
			if (!gc[K]) continue;
			snprintf(nm, sizeof(nm), "pk.k%d", K); hd_pk[K] = must_raw(&ST_head, nm, NULL);
			snprintf(nm, sizeof(nm), "col_gammas.k%d", K); hd_cg[K] = (const uint16_t*)must_raw(&ST_head, nm, NULL);
		}
		if (cats_st_find(&ST_head, "hgs_u8")) {
			hd_hgs = must_raw(&ST_head, "hgs_u8", NULL); hd_lo = (const uint16_t*)must_raw(&ST_head, "hgs_lo", NULL); hd_hi = (const uint16_t*)must_raw(&ST_head, "hgs_hi", NULL);
		}
	}

	// ---- plan: names and order as inkling_quantize
	{
		ent_t *e = ent_new("embed", type_name(emb), 2, V, H, 0, cats_st_bytes(emb, H) * (uint64_t)V);
		e->gen = gen_embed; e->a = emb;
		e = ent_new("unembed", type_name(emb), 2, V, H, 0, cats_st_bytes(emb, H) * (uint64_t)V);
		e->gen = gen_unembed; e->a = emb;
	}
	put_same_nm("embed_norm", "model.llm.embed_norm.weight");
	put_same_nm("final_norm", "model.llm.norm.weight");
	put_same_nm("out_query", "model.llm.attn_res.output_query");
	{
		const int nl = LE - LS;
		ent_t *e = ent_new("msg_query", "F32", 3, nl, 4, H, (uint64_t)nl * 4 * H * 4);
		e->gen = gen_msgq;
	}
	for (int l = 0; l < NL; l++) {
		char nm[96], src[192], src2[192];
		int nd; int64_t sh[3];
#define NAME(suffix) (snprintf(nm, sizeof(nm), "blk.%d." suffix, l), nm)
#define SRC(fmt) (snprintf(src, sizeof(src), "model.llm.layers.%d." fmt, l), src)
		const int full = has_tensor("model.llm.layers.%d.attn.k_sconv.static_w", l);
#define PM(name, fmt) do { SRC(fmt); tensor_shape(src, &nd, sh); put_matrix(NAME(name), src, attn, sh[0], sh[1]); } while (0)
#define PS(name, fmt) put_same_nm(NAME(name), SRC(fmt))
		PM("wq", "attn.wq_du.weight"); PM("wk", "attn.wk_dv.weight"); PM("wv", "attn.wv_dv.weight");
		PM("wo", "attn.wo_ud.weight"); PM("wgate", "attn.gate_attn.weight");
		PS("wr", "attn.wr_du.weight"); PS("sink", "attn.attn_sink_proj.weight"); PS("qscale", "attn.q_l2_clip.scale");
		PS("rscale", "attn.rel_l2_clip.scale"); PS("relproj", "attn.rel_logits_proj.proj");
		if (full) {
			PS("k_static", "attn.k_sconv.static_w"); PS("k_wproj", "attn.k_sconv.weight_proj");
			PS("v_static", "attn.v_sconv.static_w"); PS("v_wproj", "attn.v_sconv.weight_proj");
			PS("q_in_norm", "q_input_norm.weight"); PS("k_in_norm", "k_input_norm.weight"); PS("v_in_norm", "v_input_norm.weight");
		} else {
			SRC("attn.k_sconv.weight"); tensor_shape(src, &nd, sh); put_f32(NAME("k_conv"), src, 2, sh[0], sh[2], 0);
			SRC("attn.v_sconv.weight"); tensor_shape(src, &nd, sh); put_f32(NAME("v_conv"), src, 2, sh[0], sh[2], 0);
			PS("attn_norm", "attn_norm.weight");
		}
		SRC("attn_sconv.weight"); tensor_shape(src, &nd, sh); put_f32(NAME("attn_sconv"), src, 2, H, sh[2], 0);
		SRC("mlp_sconv.weight"); tensor_shape(src, &nd, sh); put_f32(NAME("mlp_sconv"), src, 2, H, sh[2], 0);
		PS("post_norm", "mlp_norm.weight"); PS("router", "mlp.gate.weight"); PS("router_bias", "mlp.gate.bias");
		if (l > 0) { snprintf(src2, sizeof(src2), "model.llm.attn_res.attn_queries.%d", l - 1); put_same_nm(NAME("attn_res_q"), src2); }
		snprintf(src2, sizeof(src2), "model.llm.attn_res.mlp_queries.%d", l); put_same_nm(NAME("mlp_res_q"), src2);
		if (has_tensor("model.llm.layers.%d.controllers.attn.down_weight", l)) {
			static const char *sn[4] = { "attn", "k", "v", "mlp" }, *dn[4] = { "q", "k", "v", "m" }, *part[3] = { "down", "forget", "gain" };
			for (int c = 0; c < 4; c++) for (int p = 0; p < 3; p++) {
				char dst[96];
				snprintf(src2, sizeof(src2), "model.llm.layers.%d.controllers.%s.%s_weight", l, sn[c], part[p]);
				snprintf(dst, sizeof(dst), "blk.%d.ctrl_%s_%s", l, dn[c], part[p]);
				put_same_nm(dst, src2);
			}
		}
#undef PM
#undef PS
#undef NAME
#undef SRC
		if (dense_only) continue;
		plan_layer(l);
		const size_t xi_bytes = sizeof(mj_xhdr) + (size_t)E * sizeof(mj_xent);
		ent_t *e = ent_new(NAME2("blk.%d.xi", l), "U8", 1, (int64_t)xi_bytes, 0, 0, xi_bytes);
		e->gen = gen_xi; e->a = l;
		e = ent_new(NAME2("blk.%d.xe", l), "U8", 1, (int64_t)LY[l].total, 0, 0, LY[l].total);
		e->gen = gen_xe; e->a = l;
		fprintf(stderr, "layer %2d: experts %.1f MB\n", l, (double)LY[l].total / 1048576.0);
	}
	{
		ent_t *e = ent_new("mj_book", "F32", 1, (int64_t)(sizeof(book) / 4), 0, 0, sizeof(book));
		e->gen = gen_book;
	}
	// tokenizer (optional) and config last, so that every tensor before them stays aligned
	snprintf(path, sizeof(path), "%s/tokenizer.json", dir);
	size_t tj_size;
	char *tj = cats_read_file(path, &tj_size);
	uint8_t *blob; size_t blob_size;
	if (!tj) fprintf(stderr, "warning: no %s, the model file will accept token ids only\n", path);
	else if (cats_bpe_from_json(tj, tj_size, &blob, &blob_size)) { fprintf(stderr, "cannot convert %s\n", path); return 1; }
	else { ent_t *e = ent_new("tokenizer", "U8", 1, (int64_t)blob_size, 0, 0, blob_size); e->data = blob; }
	free(tj);
	{ ent_t *e = ent_new("config", "U8", 1, (int64_t)cfg_size, 0, 0, cfg_size); e->data = cfg; }
	fprintf(stderr, "writing %s (%.2f GB, %d tensors)\n", out, total_bytes / 1073741824.0, nent);
	write_file(out);
	fprintf(stderr, "wrote %s\n", out);
	return 0;
}
