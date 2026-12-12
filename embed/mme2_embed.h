//---------------------------------------------------------
//	Cat's eye - Mistral-Multimodal-Embed-1B embeddings (text / image)
//
//		Native C port of mistralai/Mistral-Multimodal-Embed-1B ("Clipstral"): a contrastive dual encoder that maps
//		images (and short videos, not ported here) and text into one 1024-d space.
//
//		text   : 14-layer causal Mistral-style decoder (d 1792, 14 heads x 128, SwiGLU 4864, RMSNorm 1e-5,
//		         RoPE theta 1e6), hidden state at </s>, Linear 1792 -> 1024, L2 norm
//		vision : conv 14x14 patches -> RMSNorm -> 24 bidirectional layers (d 1024, 8 heads x 128, SwiGLU 4096,
//		         2-D RoPE theta 1e4) -> RMSNorm -> 2x2 patch merge (4096 -> 1024) -> RMSNorm -> max over tokens
//		         -> Linear 1024 -> 1024, L2 norm
//
//		It reads the original model.safetensors (bf16) or the Q4_0 / Q3_0 file written by `mme2 quantize` directly.
//		A tower missing from the file (quantize -V / -T) is simply unavailable. The generic kernels (GEMM, RoPE,
//		attention, safetensors) live in ../catseye.h. The model has no Python at run time.
//---------------------------------------------------------

#ifndef MME2_EMBED_H
#define MME2_EMBED_H

#define CATS_INFER_ONLY
#define CATS_NO_ALLOC_MACROS
#include "../catseye.h"
#undef CATS_INFER_ONLY
#undef CATS_NO_ALLOC_MACROS
#define MJ_FULL
#include "../inkling/majorana.h"

#define MME2_OUT_DIM		1024
#define MME2_TEXT_DIM		1792
#define MME2_TEXT_LAYERS	14
#define MME2_TEXT_HEADS		14
#define MME2_TEXT_FF		4864
#define MME2_VIS_DIM		1024
#define MME2_VIS_LAYERS		24
#define MME2_VIS_HEADS		8
#define MME2_VIS_FF		4096
#define MME2_HEAD_DIM		128
#define MME2_PATCH		14
#define MME2_MERGE		2
#define MME2_GRID		(MME2_PATCH * MME2_MERGE)	// image sides are multiples of 28
#define MME2_EPS		1e-5f
#define MME2_TEXT_THETA		1000000.0f
#define MME2_VIS_THETA		10000.0f
#define MME2_EOS		2

typedef struct {
	float *in_ln, *post_ln;
	const cats_st_tensor *q, *k, *v, *o, *gate, *up, *down;
} mme2_layer;

typedef struct {
	cats_st st;
	int has_text, has_vision;
	int ntext, nvis;					// layers present (the full model has 14 / 24; a thinned one has fewer)
	mme2_layer text[MME2_TEXT_LAYERS], vis[MME2_VIS_LAYERS];
	const cats_st_tensor *embed_tokens, *text_proj, *merge, *vis_proj;
	float *text_norm, *ln_pre, *pre_mm_norm, *contrastive_norm;
	float *patch_w;						// [1024][3*14*14], channel-major like the conv weight
	mj_book *book;						// lookup tables of the trellis code (tensor mj_book), when the file has trellis-coded tensors
	float logit_scale;					// exp() of it scales cosine similarities in the original model (0 if absent)
} mme2_model;

// ---- weights -------------------------------------------------------------------------------

static const cats_st_tensor *mme2_mat(const mme2_model *m, const char *fmt, int idx, int64_t rows, int64_t cols)
{
	char name[256];
	snprintf(name, sizeof(name), fmt, idx);
	const cats_st_tensor *t = cats_st_find(&m->st, name);
	if (!t || t->ndim != 2 || t->shape[0] != rows || t->shape[1] != cols || t->dtype < 0) {
		fprintf(stderr, "mme2: missing or mis-sized tensor %s\n", name);
		return NULL;
	}
	return t;
}
static float *mme2_vec(const mme2_model *m, const char *fmt, int idx, int64_t n)
{
	char name[256];
	snprintf(name, sizeof(name), fmt, idx);
	float *p = cats_st_get_f32(&m->st, name, n);
	if (!p) fprintf(stderr, "mme2: missing or mis-sized tensor %s\n", name);
	return p;
}
#define MME2_NEED(p) do { if (!(p)) return -1; } while (0)

static int mme2_has_layer(const mme2_model *m, const char *prefix, int i)
{
	char name[256];
	snprintf(name, sizeof(name), "%s.%d.input_layernorm.weight", prefix, i);
	return cats_st_find(&m->st, name) != NULL;
}
static int mme2_load_layer(mme2_model *m, mme2_layer *l, const char *prefix, int i, unsigned d, unsigned ff)
{
	char f[200];
#define V(field, key) snprintf(f, sizeof f, "%s.%%d." key, prefix); l->field = mme2_vec(m, f, i, d); MME2_NEED(l->field)
#define M(field, key, r, c) snprintf(f, sizeof f, "%s.%%d." key, prefix); l->field = mme2_mat(m, f, i, r, c); MME2_NEED(l->field)
	V(in_ln, "input_layernorm.weight");
	V(post_ln, "post_attention_layernorm.weight");
	M(q, "self_attn.q_proj.weight", d, d);
	M(k, "self_attn.k_proj.weight", d, d);
	M(v, "self_attn.v_proj.weight", d, d);
	M(o, "self_attn.o_proj.weight", d, d);
	M(gate, "mlp.gate_proj.weight", ff, d);
	M(up, "mlp.up_proj.weight", ff, d);
	M(down, "mlp.down_proj.weight", d, ff);
#undef V
#undef M
	return 0;
}

static void mme2_free(mme2_model *m)
{
	for (int i = 0; i < MME2_TEXT_LAYERS; i++) { free(m->text[i].in_ln); free(m->text[i].post_ln); }
	for (int i = 0; i < MME2_VIS_LAYERS; i++) { free(m->vis[i].in_ln); free(m->vis[i].post_ln); }
	free(m->book); free(m->text_norm); free(m->ln_pre); free(m->pre_mm_norm); free(m->contrastive_norm); free(m->patch_w);
	cats_st_close(&m->st);
	memset(m, 0, sizeof(*m));
}

// A tower is present when its final norm exists; then every other tensor of it must be there too.
static int mme2_load_tensors(mme2_model *m, const char *what)
{
	int rc = -1;
	if (cats_st_find(&m->st, "text_model.norm.weight")) {
		for (int i = 0; i < MME2_TEXT_LAYERS && mme2_has_layer(m, "text_model.layers", i); i++, m->ntext++)
			if (mme2_load_layer(m, &m->text[i], "text_model.layers", i, MME2_TEXT_DIM, MME2_TEXT_FF)) goto fail;
		if (!(m->text_norm = mme2_vec(m, "text_model.norm.weight", 0, MME2_TEXT_DIM))) goto fail;
		if (!(m->text_proj = mme2_mat(m, "text_model.text_projection.weight", 0, MME2_OUT_DIM, MME2_TEXT_DIM))) goto fail;
		m->embed_tokens = cats_st_find(&m->st, "text_model.embed_tokens.weight");
		if (!m->embed_tokens || m->embed_tokens->ndim != 2 || m->embed_tokens->shape[1] != MME2_TEXT_DIM) goto fail;
		m->has_text = 1;
	}
	if (cats_st_find(&m->st, "vision_model.ln_pre.weight")) {
		for (int i = 0; i < MME2_VIS_LAYERS && mme2_has_layer(m, "vision_model.layers", i); i++, m->nvis++)
			if (mme2_load_layer(m, &m->vis[i], "vision_model.layers", i, MME2_VIS_DIM, MME2_VIS_FF)) goto fail;
		const int pc = 3 * MME2_PATCH * MME2_PATCH;
		if (!(m->patch_w = mme2_vec(m, "vision_model.patch_conv.weight", 0, (int64_t)MME2_VIS_DIM * pc))) goto fail;
		if (!(m->ln_pre = mme2_vec(m, "vision_model.ln_pre.weight", 0, MME2_VIS_DIM))) goto fail;
		if (!(m->pre_mm_norm = mme2_vec(m, "vision_model.pre_mm_projector_norm.weight", 0, MME2_VIS_DIM))) goto fail;
		if (!(m->contrastive_norm = mme2_vec(m, "vision_model.contrastive_pre_norm.weight", 0, MME2_VIS_DIM))) goto fail;
		if (!(m->merge = mme2_mat(m, "vision_model.patch_merger.merging_layer.weight", 0, MME2_VIS_DIM, 4 * MME2_VIS_DIM))) goto fail;
		if (!(m->vis_proj = mme2_mat(m, "vision_model.visual_projection.weight", 0, MME2_OUT_DIM, MME2_VIS_DIM))) goto fail;
		m->has_vision = 1;
	}
	if (!m->has_text && !m->has_vision) { fprintf(stderr, "mme2: no text or vision tower in %s\n", what); goto fail_quiet; }
	for (int i = 0; i < m->st.count; i++) if (m->st.tensor[i].dtype == CATS_ST_MJ) {	// trellis-coded tensors need their tables
		const cats_st_tensor *bt = cats_st_find(&m->st, "mj_book");
		if (!bt || bt->end - bt->begin != sizeof(mj_book)) { fprintf(stderr, "mme2: trellis tensors without mj_book in %s\n", what); goto fail_quiet; }
		m->book = (mj_book*)malloc(sizeof(mj_book));
		memcpy(m->book, cats_st_raw(&m->st, bt), sizeof(mj_book));
		mj_init();
		break;
	}
	float *ls = cats_st_get_f32(&m->st, "logit_scale", 1);
	if (ls) { m->logit_scale = ls[0]; free(ls); }
	return 0;
fail:
	fprintf(stderr, "mme2: incomplete model in %s\n", what);
fail_quiet:
	mme2_free(m);
	return rc;
}
static int mme2_load(mme2_model *m, const char *dir)
{
	memset(m, 0, sizeof(*m));
	char path[1024];
	snprintf(path, sizeof(path), "%s/model.safetensors", dir);
	if (cats_st_open(&m->st, path)) { fprintf(stderr, "mme2: cannot open %s\n", path); return -1; }
	return mme2_load_tensors(m, dir);
}
// The same from a safetensors image already in memory (the caller keeps buf alive until mme2_free).
static int mme2_load_mem(mme2_model *m, const void *buf, size_t size)
{
	memset(m, 0, sizeof(*m));
	if (cats_st_open_mem(&m->st, buf, size)) { fprintf(stderr, "mme2: bad model image\n"); return -1; }
	return mme2_load_tensors(m, "memory");
}

// ---- shared pieces -------------------------------------------------------------------------

// A trellis-coded matrix (CATS_ST_MJ): few tokens go through the tile-by-tile product (nothing is materialized); a long
// sequence (an image) decodes the matrix once into a float buffer and uses the blocked GEMM, which then costs the same as a dense one.
static int mme2_mj_bind(const mme2_model *m, const cats_st_tensor *w, mj_mat *W)
{
	const int rows = (int)w->shape[0], n = (int)w->shape[1], mp = (rows + 15) / 16 * 16;
	const uint8_t *r = cats_st_raw(&m->st, w);
	if (!m->book || r[0] == 0xFF || w->end - w->begin != mj_rec_bytes(r[0], mp, n)) return -1;
	mj_rec_bind(W, r, mp, n, 1 << r[1], 1 << r[2], m->book);
	return 0;
}
// calibration hook (mme2 quantize -H): sees the input rows [n][in] of every matrix product
static void (*mme2_mm_hook)(const cats_st_tensor *w, const float *x, size_t n);
static inline int mme2_mm(float *c, const float *x, const mme2_model *m, const cats_st_tensor *w, size_t n)
{
	if (mme2_mm_hook) mme2_mm_hook(w, x, n);
	if (w->dtype != CATS_ST_MJ) return cats_st_gemm_nt(c, x, &m->st, w, n, NULL);
	mj_mat W;
	if (mme2_mj_bind(m, w, &W)) return -1;
	const size_t rows = (size_t)w->shape[0], in = (size_t)w->shape[1];
	int rc = -1;
	if (n >= 48) {
		float *full = (float*)malloc((size_t)W.m * in * sizeof(float));
		if (full) { mj_decode_full(&W, full, 0); cats_gemm_nt(c, x, full, n, in, rows, NULL); rc = 0; }
		free(full);
	} else {
		float *xr = (float*)malloc(n * in * sizeof(float)), *yr = (float*)malloc(n * (size_t)W.m * sizeof(float)), *y = (float*)malloc(n * (size_t)W.m * sizeof(float));
		if (xr && yr && y) {
			mj_matmul(&W, y, W.m, x, (int)in, (int)n, xr, yr);
			for (size_t t = 0; t < n; t++) memcpy(c + t * rows, y + t * W.m, rows * sizeof(float));
			rc = 0;
		}
		free(xr); free(yr); free(y);
	}
	return rc;
}
// one row of a [rows][cols] tensor of any type (the token embedding table)
static int mme2_row(const mme2_model *m, const cats_st_tensor *w, int64_t row, float *dst)
{
	if (w->dtype != CATS_ST_MJ) return cats_st_read_row_f32(&m->st, w, row, dst);
	mj_mat W;
	if (mme2_mj_bind(m, w, &W) || W.rout != 16) return -1;
	mj_row_f32(&W, (int)row, dst);
	return 0;
}
static void mme2_rms_rows(float *dst, const float *src, const float *w, size_t rows, unsigned d)
{
	#pragma omp parallel for schedule(static)
	for (long r = 0; r < (long)rows; r++) cats_rmsnorm_offset(dst + r * d, src + r * d, w, 0.0f, d, MME2_EPS);
}

// One pre-norm transformer block (shared by both towers): x += attn(norm(x)); x += mlp(norm(x)).
// cs/sn: RoPE tables [t][64] in the adjacent-pair layout. causal: text; otherwise bidirectional.
static int mme2_block(const mme2_model *m, const mme2_layer *l, float *x, size_t t, unsigned d, unsigned heads, unsigned ff,
		      const float *cs, const float *sn, int causal, const size_t *seg, int nseg)
{
	const unsigned hd = MME2_HEAD_DIM;
	float *h = (float*)malloc(t * d * sizeof(float)), *q = (float*)malloc(t * d * sizeof(float));
	float *k = (float*)malloc(t * d * sizeof(float)), *v = (float*)malloc(t * d * sizeof(float));
	float *a = (float*)malloc(t * d * sizeof(float)), *g = (float*)malloc(t * ff * sizeof(float));
	float *u = (float*)malloc(t * ff * sizeof(float));
	int rc = -1;
	if (!h || !q || !k || !v || !a || !g || !u) goto done;
	mme2_rms_rows(h, x, l->in_ln, t, d);
	if (mme2_mm(q, h, m, l->q, t) || mme2_mm(k, h, m, l->k, t) || mme2_mm(v, h, m, l->v, t)) goto done;
	#pragma omp parallel for schedule(static)
	for (long i = 0; i < (long)t; i++) for (unsigned hh = 0; hh < heads; hh++) {
		cats_rope_pairs(q + i * d + hh * hd, cs + i * (hd / 2), sn + i * (hd / 2), hd / 2);
		cats_rope_pairs(k + i * d + hh * hd, cs + i * (hd / 2), sn + i * (hd / 2), hd / 2);
	}
	if (!seg) { if (cats_attention(a, q, k, v, t, heads, heads, hd, 1.0f / sqrtf((float)hd), 0, causal)) goto done; }
	else for (int sg = 0; sg < nseg; sg++) {						// several independent sequences packed in one batch: attention never crosses a boundary
		const size_t b0 = seg[sg], n0 = seg[sg + 1] - seg[sg];
		if (cats_attention(a + b0 * d, q + b0 * d, k + b0 * d, v + b0 * d, n0, heads, heads, hd, 1.0f / sqrtf((float)hd), 0, causal)) goto done;
	}
	if (mme2_mm(h, a, m, l->o, t)) goto done;			// h is free again: attention output projection
	for (size_t i = 0; i < t * d; i++) x[i] += h[i];
	mme2_rms_rows(h, x, l->post_ln, t, d);
	if (mme2_mm(g, h, m, l->gate, t) || mme2_mm(u, h, m, l->up, t)) goto done;
	cats_swiglu(g, u, t * ff);
	if (mme2_mm(h, g, m, l->down, t)) goto done;
	for (size_t i = 0; i < t * d; i++) x[i] += h[i];
	rc = 0;
done:
	free(h); free(q); free(k); free(v); free(a); free(g); free(u);
	return rc;
}

// ---- text ----------------------------------------------------------------------------------

// ids = [<s>, ..., </s>] -> unit vector [1024]. Everything after the first </s> is ignored (causal attention).
static int mme2_embed_text_ids(const mme2_model *m, const int *ids, size_t t, float *out)
{
	if (!m->has_text || !t) return -1;
	size_t n = 0;
	while (n < t && ids[n] != MME2_EOS) n++;
	if (n == t) return -1;						// every row must contain </s>
	t = n + 1;
	const unsigned D = MME2_TEXT_DIM, hd = MME2_HEAD_DIM;
	float *x = (float*)malloc(t * D * sizeof(float)), *pos = (float*)malloc(t * sizeof(float));
	float *cs = (float*)malloc(t * (hd / 2) * sizeof(float)), *sn = (float*)malloc(t * (hd / 2) * sizeof(float));
	float *h = (float*)malloc(D * sizeof(float));
	int rc = -1;
	if (!x || !pos || !cs || !sn || !h) goto done;
	for (size_t i = 0; i < t; i++) {
		if (ids[i] < 0 || ids[i] >= m->embed_tokens->shape[0] || mme2_row(m, m->embed_tokens, ids[i], x + i * D)) goto done;
		pos[i] = (float)i;
	}
	cats_rope_table_pairs(cs, sn, pos, t, hd, MME2_TEXT_THETA);
	for (int li = 0; li < m->ntext; li++)
		if (mme2_block(m, &m->text[li], x, t, D, MME2_TEXT_HEADS, MME2_TEXT_FF, cs, sn, 1, NULL, 0)) goto done;
	cats_rmsnorm_offset(h, x + (t - 1) * D, m->text_norm, 0.0f, D, MME2_EPS);	// only the </s> row is pooled
	if (mme2_mm(out, h, m, m->text_proj, 1)) goto done;
	cats_l2norm(out, MME2_OUT_DIM);
	rc = 0;
done:
	free(x); free(pos); free(cs); free(sn); free(h);
	return rc;
}

// Several texts in one forward pass: every weight matrix is decoded ONCE for the whole batch instead of once per text
// (with trellis-coded weights the decode, not the arithmetic, is what costs).  Attention stays inside each text.
// ids[i] points at lens[i] token ids ([<s>, ..., </s>]); out = n rows of MME2_OUT_DIM (unit vectors).
// Returns 0, or -1 on error (then no row of out is valid).  The result of each text equals mme2_embed_text_ids.
static int mme2_embed_text_batch(const mme2_model *m, const int *const *ids, const size_t *lens, int n, float *out)
{
	if (!m->has_text || n < 1) return -1;
	size_t *seg = (size_t*)malloc((size_t)(n + 1) * sizeof(size_t)), t = 0;
	if (!seg) return -1;
	seg[0] = 0;
	for (int i = 0; i < n; i++) {
		size_t k = 0;
		while (k < lens[i] && ids[i][k] != MME2_EOS) k++;
		if (k == lens[i]) { free(seg); return -1; }					// every text must contain </s>
		t += k + 1; seg[i + 1] = t;
	}
	const unsigned D = MME2_TEXT_DIM, hd = MME2_HEAD_DIM;
	float *x = (float*)malloc(t * D * sizeof(float)), *pos = (float*)malloc(t * sizeof(float));
	float *cs = (float*)malloc(t * (hd / 2) * sizeof(float)), *sn = (float*)malloc(t * (hd / 2) * sizeof(float));
	float *h = (float*)malloc((size_t)n * D * sizeof(float));
	int rc = -1;
	if (!x || !pos || !cs || !sn || !h) goto done;
	for (int i = 0; i < n; i++) for (size_t j = 0; j < seg[i + 1] - seg[i]; j++) {
		int id = ids[i][j];
		if (id < 0 || id >= m->embed_tokens->shape[0] || mme2_row(m, m->embed_tokens, id, x + (seg[i] + j) * D)) goto done;
		pos[seg[i] + j] = (float)j;								// positions restart in every text
	}
	cats_rope_table_pairs(cs, sn, pos, t, hd, MME2_TEXT_THETA);
	for (int li = 0; li < m->ntext; li++)
		if (mme2_block(m, &m->text[li], x, t, D, MME2_TEXT_HEADS, MME2_TEXT_FF, cs, sn, 1, seg, n)) goto done;
	for (int i = 0; i < n; i++) cats_rmsnorm_offset(h + (size_t)i * D, x + (seg[i + 1] - 1) * D, m->text_norm, 0.0f, D, MME2_EPS);
	if (mme2_mm(out, h, m, m->text_proj, (size_t)n)) goto done;
	for (int i = 0; i < n; i++) cats_l2norm(out + (size_t)i * MME2_OUT_DIM, MME2_OUT_DIM);
	rc = 0;
done:
	free(seg); free(x); free(pos); free(cs); free(sn); free(h);
	return rc;
}

// ---- vision --------------------------------------------------------------------------------

// pix[p][588]: patches in raster order (gw x gh grid, both even), each as [channel][row][col], already normalised.
static int mme2_vision(const mme2_model *m, const float *pix, int gw, int gh, float *out)
{
	if (!m->has_vision || gw < MME2_MERGE || gh < MME2_MERGE || gw % MME2_MERGE || gh % MME2_MERGE) return -1;
	const size_t P = (size_t)gw * gh, M = P / (MME2_MERGE * MME2_MERGE);
	const unsigned D = MME2_VIS_DIM, hd = MME2_HEAD_DIM, np = hd / 2, pc = 3 * MME2_PATCH * MME2_PATCH;
	float *x = (float*)malloc(P * D * sizeof(float)), *cs = (float*)malloc(P * np * sizeof(float));
	float *sn = (float*)malloc(P * np * sizeof(float)), *y = (float*)malloc(M * 4 * D * sizeof(float));
	float *z = (float*)malloc(M * D * sizeof(float)), *pooled = (float*)malloc(D * sizeof(float));
	int rc = -1;
	if (!x || !cs || !sn || !y || !z || !pooled) goto done;
	cats_gemm_nt(x, pix, m->patch_w, P, pc, D, NULL);
	mme2_rms_rows(x, x, m->ln_pre, P, D);
	// 2-D RoPE: pairs 0..31 rotate by row * theta^(-4j/128), pairs 32..63 by column * theta^(-(4j+2)/128)
	for (unsigned j = 0; j < np / 2; j++) {
		const double fh = pow((double)MME2_VIS_THETA, -(4.0 * j) / hd), fw = pow((double)MME2_VIS_THETA, -(4.0 * j + 2.0) / hd);
		for (size_t p = 0; p < P; p++) {
			const double ah = (double)(p / gw) * fh, aw = (double)(p % gw) * fw;
			cs[p * np + j] = (float)cos(ah);          sn[p * np + j] = (float)sin(ah);
			cs[p * np + np / 2 + j] = (float)cos(aw); sn[p * np + np / 2 + j] = (float)sin(aw);
		}
	}
	for (int li = 0; li < m->nvis; li++)
		if (mme2_block(m, &m->vis[li], x, P, D, MME2_VIS_HEADS, MME2_VIS_FF, cs, sn, 0, NULL, 0)) goto done;
	mme2_rms_rows(x, x, m->pre_mm_norm, P, D);
	// 2x2 merge: row (i, j) = [channel][dy][dx] of the four patches, i.e. torch's F.unfold order
	const int ow = gw / MME2_MERGE;
	#pragma omp parallel for schedule(static)
	for (long r = 0; r < (long)M; r++) {
		const size_t oy = (size_t)r / ow, ox = (size_t)r % ow;
		float *dst = y + (size_t)r * 4 * D;
		for (unsigned dy = 0; dy < 2; dy++) for (unsigned dx = 0; dx < 2; dx++) {
			const float *src = x + ((oy * 2 + dy) * gw + ox * 2 + dx) * D;
			for (unsigned c = 0; c < D; c++) dst[c * 4 + dy * 2 + dx] = src[c];
		}
	}
	if (mme2_mm(z, y, m, m->merge, M)) goto done;
	mme2_rms_rows(z, z, m->contrastive_norm, M, D);
	cats_amax_rows(pooled, z, M, D);
	if (mme2_mm(out, pooled, m, m->vis_proj, 1)) goto done;
	cats_l2norm(out, MME2_OUT_DIM);
	rc = 0;
done:
	free(x); free(cs); free(sn); free(y); free(z); free(pooled);
	return rc;
}

// ---- image preprocessing (keep_ratio, as in the model's image processor) ------------------------

static const float mme2_mean[3] = { 0.48145466f, 0.4578275f, 0.40821073f };
static const float mme2_std[3] = { 0.26862954f, 0.26130258f, 0.27577711f };

// Longest side -> size (Python round(): ties to even), each side rounded UP to a multiple of 28.
static void mme2_target_size(int h, int w, int size, int *th, int *tw)
{
	const double scale = (double)size / (h > w ? h : w);
	int nh = (int)nearbyint(h * scale), nw = (int)nearbyint(w * scale);
	if (nh < 1) nh = 1;
	if (nw < 1) nw = 1;
	*th = (nh - 1) / MME2_GRID * MME2_GRID + MME2_GRID;
	*tw = (nw - 1) / MME2_GRID * MME2_GRID + MME2_GRID;
}
// Resize like cv2.resize(..., INTER_AREA): when both sides shrink, the exact box average; otherwise OpenCV falls back to a
// two-tap filter whose weights are the overlap of the destination box with the two source pixels it touches (also
// when one axis shrinks). src is interleaved RGB bytes; dst is planar float [3][dh][dw] in 0..1.
typedef struct { int first, n; float w[2]; float *box; } mme2_taps;
static void mme2_make_taps(mme2_taps *t, int sn, int dn, int box)
{
	const double sc = (double)sn / dn, inv = 1.0 / sc;
	for (int i = 0; i < dn; i++) {
		t[i].box = NULL;
		if (box) {
			double lo = i * sc, hi = (i + 1) * sc;
			int a = (int)floor(lo + 1e-9), b = (int)ceil(hi - 1e-9);
			if (a < 0) a = 0;
			if (b > sn) b = sn;
			if (b <= a) b = a + 1;
			t[i].first = a; t[i].n = b - a;
			t[i].box = (float*)malloc((size_t)(b - a) * sizeof(float));
			for (int j = a; j < b; j++) {
				double ov = (j + 1 < hi ? j + 1 : hi) - (j > lo ? j : lo);
				t[i].box[j - a] = (float)(ov / sc);
			}
		} else {
			int sx = (int)floor(i * sc);
			double fx = (i + 1) - (sx + 1) * inv;
			fx = fx <= 0 ? 0.0 : fx - floor(fx);
			if (sx >= sn - 1) { sx = sn - 1; fx = 0; }
			t[i].first = sx;
			if (fx == 0) { t[i].n = 1; t[i].w[0] = 1.0f; }
			else { t[i].n = 2; t[i].w[0] = (float)(1 - fx); t[i].w[1] = (float)fx; }
		}
	}
}
static int mme2_resize(const unsigned char *src, int sw, int sh, float *dst, int dw, int dh)
{
	const int area = dw <= sw && dh <= sh;			// both sides shrink (or stay): box average
	mme2_taps *tx = (mme2_taps*)calloc((size_t)dw, sizeof(*tx)), *ty = (mme2_taps*)calloc((size_t)dh, sizeof(*ty));
	float *tmp = (float*)malloc((size_t)sh * dw * 3 * sizeof(float));
	if (!tx || !ty || !tmp) { free(tx); free(ty); free(tmp); return -1; }
	mme2_make_taps(tx, sw, dw, area);
	mme2_make_taps(ty, sh, dh, area);
	#pragma omp parallel for schedule(static)
	for (long y = 0; y < sh; y++) for (int x = 0; x < dw; x++) for (int c = 0; c < 3; c++) {
		float s = 0;
		for (int j = 0; j < tx[x].n; j++) s += (tx[x].box ? tx[x].box[j] : tx[x].w[j]) * src[((size_t)y * sw + tx[x].first + j) * 3 + c];
		tmp[((size_t)y * dw + x) * 3 + c] = s;
	}
	#pragma omp parallel for schedule(static)
	for (long y = 0; y < dh; y++) for (int x = 0; x < dw; x++) for (int c = 0; c < 3; c++) {
		float s = 0;
		for (int j = 0; j < ty[y].n; j++) s += (ty[y].box ? ty[y].box[j] : ty[y].w[j]) * tmp[((size_t)(ty[y].first + j) * dw + x) * 3 + c];
		dst[((size_t)c * dh + y) * dw + x] = s * (1.0f / 255.0f);
	}
	for (int i = 0; i < dw; i++) free(tx[i].box);
	for (int i = 0; i < dh; i++) free(ty[i].box);
	free(tx); free(ty); free(tmp);
	return 0;
}

// RGB image (8-bit, interleaved) -> unit embedding[1024]. size = length of the longer side after resizing (448 default;
// the model keeps its accuracy from 224 to about 1036). Cost grows with the square of size.
static int mme2_embed_image(const mme2_model *m, const unsigned char *rgb, int w, int h, int size, float *out)
{
	if (!m->has_vision || w < 1 || h < 1 || size < MME2_GRID) return -1;
	int th, tw;
	mme2_target_size(h, w, size, &th, &tw);
	float *img = (float*)malloc((size_t)3 * th * tw * sizeof(float));
	if (!img) return -1;
	int rc = -1;
	if (mme2_resize(rgb, w, h, img, tw, th)) { free(img); return -1; }
	for (int c = 0; c < 3; c++) {
		float *pl = img + (size_t)c * th * tw;
		for (size_t i = 0, n = (size_t)th * tw; i < n; i++) pl[i] = (pl[i] - mme2_mean[c]) / mme2_std[c];
	}
	const int gw = tw / MME2_PATCH, gh = th / MME2_PATCH, pc = 3 * MME2_PATCH * MME2_PATCH;
	float *pix = (float*)malloc((size_t)gw * gh * pc * sizeof(float));
	if (pix) {
		#pragma omp parallel for schedule(static)
		for (long p = 0; p < (long)gw * gh; p++) {
			const int py = (int)(p / gw), px = (int)(p % gw);
			float *dst = pix + (size_t)p * pc;
			for (int c = 0; c < 3; c++) for (int r = 0; r < MME2_PATCH; r++)
				memcpy(dst + (c * MME2_PATCH + r) * MME2_PATCH,
				       img + ((size_t)c * th + py * MME2_PATCH + r) * tw + px * MME2_PATCH, MME2_PATCH * sizeof(float));
		}
		rc = mme2_vision(m, pix, gw, gh, out);
	}
	free(img); free(pix);
	return rc;
}

static float mme2_cosine(const float *a, const float *b)
{
	double s = 0;
	for (int i = 0; i < MME2_OUT_DIM; i++) s += (double)a[i] * b[i];
	return (float)s;
}

#endif /* MME2_EMBED_H */
