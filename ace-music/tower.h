#ifndef ACE_TOWER_H
#define ACE_TOWER_H

enum { ACE_REFINER_ROWS = 16, ACE_LAYERS = 24, ACE_HIDDEN = 2048, ACE_FF = 6144, ACE_QH = 8,
	ACE_KH = 2, ACE_HEAD = 256, ACE_ROTARY = 64, ACE_DH = 16,
	ACE_DELTA = 128, ACE_TAPS = 4, ACE_QKV = 6144 };

typedef struct {
	const cats_st *file;
	const cats_st_tensor *weight;
	const uint8_t *packed, *scales, *biases;
	mj_mat majorana;
	int rows, cols;
} ace_matrix;

typedef struct {
	float *wide;
	size_t capacity;
} ace_mat_work;

static int ace_tensor_shape(const cats_st_tensor *t, int d, int rows, int cols)
{
	return t && t->ndim == d && t->shape[0] == rows && (d == 1 || t->shape[1] == cols);
}

static int ace_vector(const cats_st *file, const char *name, float *out, int n)
{
	const cats_st_tensor *t = cats_st_find(file, name);
	int64_t size = 1;
	if (!t) goto invalid;
	for (int j = 0; j < t->ndim; ++j) {
		if (t->shape[j] <= 0 || t->shape[j] > n / size) goto invalid;
		size *= t->shape[j];
	}
	if (size == n && !cats_st_read_f32(file, t, out)) return 0;
invalid:
	fprintf(stderr, "ace-music: missing or incompatible tensor %s\n", name);
	return -1;
}

static int ace_matrix_open(ace_matrix *m, const cats_st *file, const char *name, int rows, int cols)
{
	char key[192];
	snprintf(key, sizeof(key), "%s.weight", name);
	const cats_st_tensor *t = cats_st_find(file, key);
	if (!t) goto invalid;
	*m = (ace_matrix){.file = file, .weight = t, .rows = rows, .cols = cols};
	if (t->dtype == CATS_ST_MJ) {
		const uint8_t *record = cats_st_raw(file, t);
		if (!ace_tensor_shape(t, 2, rows, cols) || t->end == t->begin) goto invalid;
		int error = record[0] == MJ_FP4 ?
			mj_fp4_bind(&m->majorana, record, t->end-t->begin, rows, cols) :
			mj_dense_v4_bind(&m->majorana, record, t->end-t->begin, rows, cols);
		if (error) goto invalid;
	} else if (t->dtype == CATS_ST_U32) {
		if (cols % 64 || !ace_tensor_shape(t, 2, rows, cols / 8) ||
		    t->end - t->begin != (uint64_t)rows * cols / 2) goto invalid;
		snprintf(key, sizeof(key), "%s.scales", name);
		const cats_st_tensor *s = cats_st_find(file, key);
		snprintf(key, sizeof(key), "%s.biases", name);
		const cats_st_tensor *b = cats_st_find(file, key);
		if (!ace_tensor_shape(s, 2, rows, cols / 64) || !ace_tensor_shape(b, 2, rows, cols / 64) ||
		    s->dtype != CATS_ST_BF16 || b->dtype != CATS_ST_BF16 ||
		    s->end - s->begin != (uint64_t)rows * cols / 32 ||
		    b->end - b->begin != (uint64_t)rows * cols / 32) goto invalid;
		m->packed = cats_st_raw(file, t);
		m->scales = cats_st_raw(file, s);
		m->biases = cats_st_raw(file, b);
	} else {
		if (!ace_tensor_shape(t, 2, rows, cols) &&
		    (!ace_tensor_shape(t, 3, rows, cols) || t->shape[2] != 1)) goto invalid;
		if (t->dtype != CATS_ST_F32 && t->dtype != CATS_ST_BF16 &&
		    t->dtype != CATS_ST_F16 && t->dtype != CATS_ST_Q4_0 && t->dtype != CATS_ST_Q8_0)
			goto invalid;
		if (t->end - t->begin != cats_st_bytes(t->dtype, (int64_t)rows*cols)) goto invalid;
	}
	return 0;
invalid:
	fprintf(stderr, "ace-music: missing or incompatible matrix %s.weight (%d x %d)\n", name, rows, cols);
	return -1;
}

static int ace_matrix_rows(ace_matrix *m, const cats_st *file, const char *name, int cols)
{
	char key[192];
	snprintf(key, sizeof(key), "%s.weight", name);
	const cats_st_tensor *t = cats_st_find(file, key);
	if (!t || t->shape[0] <= 0 || t->shape[0] > 1000000) {
		fprintf(stderr, "ace-music: invalid table %s\n", name);
		return -1;
	}
	return ace_matrix_open(m, file, name, (int)t->shape[0], cols);
}

static void ace_affine_row(const ace_matrix *m, float *out, int index)
{
	size_t start = (size_t)index*m->cols;
	cats_affine_q4_bf16_row(out, m->packed + start/2, m->scales + start/32,
		m->biases + start/32, m->cols);
}

static int ace_embed(const ace_matrix *m, float *out, int index)
{
	if (index < 0 || index >= m->rows) return -1;
	if (m->majorana.tr) {
		if (m->majorana.code == MJ_FP4) mj_fp4_row(&m->majorana, index, out);
		else mj_row_f32(&m->majorana, index, out);
		return 0;
	}
	if (!m->packed) return cats_st_read_row_f32(m->file, m->weight, index, out);
	ace_affine_row(m, out, index);
	return 0;
}


#if CATS_SIMD_X86
// Single-token decode of MLX-style affine Q4 rows (group 64, bf16 scale and bias). The activation is quantized to int8
// in blocks of 32 (x = xs * qx); a row is then sum_g scale_g * sum_s xs_gs * sum(q * qx) + bias_g * sum_s xs_gs * sum(qx)
// with q the unsigned nibble. The nibble products run through maddubs (u8 x s8, pair sums <= 2 * 15 * 127, no
// saturation), which is several times cheaper than converting every weight to float. qx is stored de-interleaved per
// group of 64: block 0 = elements 0..31 (16 even ones, then 16 odd ones) at qx[0..15] / qx[32..47], block 1 = elements
// 32..63 at qx[16..31] / qx[48..63], matching the low / high nibbles of the two 16-byte halves of the packed group.
typedef struct { int8_t *qx; float *xs, *xq; } ace_q8_act;	// xs, xq: [cols / 32]

static void ace_q8_quantize(ace_q8_act *a, const float *x, size_t cols)
{
	for (size_t g = 0; g < cols/64; ++g) {
		for (int s = 0; s < 2; ++s) {
			const float *p = x+64*g+32*s;
			float peak = 0;
			for (int i = 0; i < 32; ++i) peak = fmaxf(peak, fabsf(p[i]));
			float scale = peak > 0 ? peak/127.0f : 1.0f, inverse = 1.0f/scale;
			int total = 0;
			int8_t *lo = a->qx+64*g+16*s, *hi = a->qx+64*g+32+16*s;
			for (int j = 0; j < 16; ++j) {
				int l = (int)lrintf(p[2*j]*inverse), h = (int)lrintf(p[2*j+1]*inverse);
				lo[j] = (int8_t)l;
				hi[j] = (int8_t)h;
				total += l+h;
			}
			a->xs[2*g+s] = scale;
			a->xq[2*g+s] = scale*(float)total;
		}
	}
}

CATS_AVX_FN static float ace_q8_dot_avx(const ace_q8_act *a, const uint8_t *packed,
	const uint8_t *scales, const uint8_t *biases, size_t cols)
{
	const __m128i mask = _mm_set1_epi8(15), ones = _mm_set1_epi16(1);
	__m128 acc = _mm_setzero_ps();
	float bias_sum = 0;
	for (size_t g = 0; g < cols/64; ++g) {
		const int8_t *qx = a->qx+64*g;
		const uint8_t *w = packed+32*g;
		__m128i b0 = _mm_loadu_si128((const __m128i *)w), b1 = _mm_loadu_si128((const __m128i *)(w+16));
		__m128i p0 = _mm_add_epi16(
			_mm_maddubs_epi16(_mm_and_si128(b0, mask), _mm_loadu_si128((const __m128i *)qx)),
			_mm_maddubs_epi16(_mm_and_si128(_mm_srli_epi16(b0, 4), mask), _mm_loadu_si128((const __m128i *)(qx+32))));
		__m128i p1 = _mm_add_epi16(
			_mm_maddubs_epi16(_mm_and_si128(b1, mask), _mm_loadu_si128((const __m128i *)(qx+16))),
			_mm_maddubs_epi16(_mm_and_si128(_mm_srli_epi16(b1, 4), mask), _mm_loadu_si128((const __m128i *)(qx+48))));
		float s = cats_bf16_to_float((uint16_t)(scales[2*g] | scales[2*g+1]<<8));
		float b = cats_bf16_to_float((uint16_t)(biases[2*g] | biases[2*g+1]<<8));
		acc = _mm_add_ps(acc, _mm_mul_ps(_mm_cvtepi32_ps(_mm_madd_epi16(p0, ones)), _mm_set1_ps(s*a->xs[2*g])));
		acc = _mm_add_ps(acc, _mm_mul_ps(_mm_cvtepi32_ps(_mm_madd_epi16(p1, ones)), _mm_set1_ps(s*a->xs[2*g+1])));
		bias_sum += b*(a->xq[2*g]+a->xq[2*g+1]);
	}
	float lanes[4];
	_mm_storeu_ps(lanes, acc);
	return lanes[0]+lanes[1]+lanes[2]+lanes[3]+bias_sum;
}
#endif

static int ace_mat(float *out, const float *in, const ace_matrix *m, int frames,
	const float *bias, ace_mat_work *work)
{
	cats_st_tensor view = *m->weight;
	view.ndim = 2;
	if (!m->packed && !m->majorana.tr) return cats_st_gemm_nt(out, in, m->file, &view, frames, bias);
#if CATS_SIMD_X86
	if (frames == 1 && m->packed && cats_cpu_simd_level() >= 1) {
		int8_t qx[m->cols];
		float xs[m->cols/32], xq[m->cols/32];
		ace_q8_act act = {qx, xs, xq};
		ace_q8_quantize(&act, in, m->cols);
		#pragma omp parallel for schedule(static) if(m->rows >= 128)
		for (int j = 0; j < m->rows; ++j) {
			size_t offset = (size_t)j*m->cols;
			out[j] = ace_q8_dot_avx(&act, m->packed+offset/2,
				m->scales+offset/32, m->biases+offset/32, m->cols)+(bias ? bias[j] : 0);
		}
		return 0;
	}
#endif
	if (frames < 4 && m->packed) {
		#pragma omp parallel
		{
			float w[m->cols];
			#pragma omp for schedule(static)
			for (int j = 0; j < m->rows; ++j) {
				ace_affine_row(m, w, j);
				for (int i = 0; i < frames; ++i)
					out[(size_t)i*m->rows+j] = cats_dot_f32(w, in + (size_t)i*m->cols, m->cols)
						+ (bias ? bias[j] : 0);
			}
		}
		return 0;
	}
	size_t count = (size_t)m->rows*m->cols;
	if (work->capacity < count) {
		float *wide = realloc(work->wide, count * sizeof(float));
		if (!wide) return -1;
		work->wide = wide;
		work->capacity = count;
	}
	if (m->majorana.tr && m->majorana.code == MJ_DENSE_V4_CODE) {
		#pragma omp parallel for schedule(static)
		for (int j = 0; j < m->rows/16; ++j)
			mj_dense_v4_rows16(&m->majorana, j, work->wide+(size_t)j*16*m->cols);
	} else {
		#pragma omp parallel for schedule(static)
		for (int j = 0; j < m->rows; ++j) {
			float *row = work->wide+(size_t)j*m->cols;
			if (m->majorana.tr) mj_fp4_row(&m->majorana, j, row);
			else ace_affine_row(m, row, j);
		}
	}
	cats_gemm_nt(out, in, work->wide, frames, m->cols, m->rows, bias);
	return 0;
}

typedef struct {
	ace_matrix q, k, v, o, qkv, z, a, b, gate, up, down;
	float norm1[ACE_HIDDEN], norm2[ACE_HIDDEN], qnorm[ACE_HEAD], knorm[ACE_HEAD];
	float delta_norm[ACE_DELTA], log_a[ACE_DH], dt[ACE_DH], filter[ACE_QKV*ACE_TAPS];
	// DiT layers 18-23: 16 learned rows the audio queries attend to (see ace_refine)
	float *refiner_key, *refiner_value, refiner_scale;
} ace_layer;

typedef struct {
	ace_layer layer[ACE_LAYERS];
	float norm[ACE_HIDDEN];
	int hidden, ffn;
	float offset;
} ace_tower;

static int ace_tower_open(ace_tower *tower, const cats_st *st, const char *prefix,
	const char *norm, int hidden, int ffn, float offset)
{
	tower->hidden = hidden;
	tower->ffn = ffn;
	tower->offset = offset;
	if (ace_vector(st, norm, tower->norm, hidden)) return -1;

	for (int i = 0; i < ACE_LAYERS; ++i) {
		ace_layer *l = &tower->layer[i];
		char name[160];
#define ACE_OPEN_MATRIX(member, suffix, rows, cols) do { \
		snprintf(name, sizeof(name), "%s.layers.%d.%s", prefix, i, suffix); \
		if (ace_matrix_open(&l->member, st, name, rows, cols)) return -1; \
	} while (0)
#define ACE_OPEN_VECTOR(member, suffix, size) do { \
		snprintf(name, sizeof(name), "%s.layers.%d.%s", prefix, i, suffix); \
		if (ace_vector(st, name, l->member, size)) return -1; \
	} while (0)
		ACE_OPEN_VECTOR(norm1, "input_layernorm.weight", hidden);
		ACE_OPEN_VECTOR(norm2, "post_attention_layernorm.weight", hidden);
		ACE_OPEN_MATRIX(gate, "mlp.gate_proj", ffn, hidden);
		ACE_OPEN_MATRIX(up, "mlp.up_proj", ffn, hidden);
		ACE_OPEN_MATRIX(down, "mlp.down_proj", hidden, ffn);
		if (i % 4 == 3) {
			ACE_OPEN_MATRIX(q, "self_attn.q_proj", 2*ACE_HIDDEN, hidden);
			ACE_OPEN_MATRIX(k, "self_attn.k_proj", ACE_KH*ACE_HEAD, hidden);
			ACE_OPEN_MATRIX(v, "self_attn.v_proj", ACE_KH*ACE_HEAD, hidden);
			ACE_OPEN_MATRIX(o, "self_attn.o_proj", hidden, ACE_HIDDEN);
			ACE_OPEN_VECTOR(qnorm, "self_attn.q_norm.weight", ACE_HEAD);
			ACE_OPEN_VECTOR(knorm, "self_attn.k_norm.weight", ACE_HEAD);
		} else {
			ACE_OPEN_MATRIX(qkv, "linear_attn.in_proj_qkv", ACE_QKV, hidden);
			ACE_OPEN_MATRIX(z, "linear_attn.in_proj_z", ACE_HIDDEN, hidden);
			ACE_OPEN_MATRIX(a, "linear_attn.in_proj_a", ACE_DH, hidden);
			ACE_OPEN_MATRIX(b, "linear_attn.in_proj_b", ACE_DH, hidden);
			ACE_OPEN_MATRIX(o, "linear_attn.out_proj", hidden, ACE_HIDDEN);
			ACE_OPEN_VECTOR(delta_norm, "linear_attn.norm.weight", ACE_DELTA);
			ACE_OPEN_VECTOR(dt, "linear_attn.dt_bias", ACE_DH);
			ACE_OPEN_VECTOR(log_a, "linear_attn.A_log", ACE_DH);
			ACE_OPEN_VECTOR(filter, "linear_attn.conv1d.weight", ACE_QKV*ACE_TAPS);
		}
#undef ACE_OPEN_VECTOR
#undef ACE_OPEN_MATRIX
		snprintf(name, sizeof(name), "%s.layers.%d.refiner_key", prefix, i);
		if (cats_st_find(st, name)) {
			float *rows = cats_malloc((size_t)2*ACE_REFINER_ROWS*ACE_HIDDEN*sizeof(float));
			if (!rows) return -1;
			l->refiner_key = rows;
			l->refiner_value = rows+(size_t)ACE_REFINER_ROWS*ACE_HIDDEN;
			if (ace_vector(st, name, l->refiner_key, ACE_REFINER_ROWS*ACE_HIDDEN)) return -1;
			snprintf(name, sizeof(name), "%s.layers.%d.refiner_value", prefix, i);
			if (ace_vector(st, name, l->refiner_value, ACE_REFINER_ROWS*ACE_HIDDEN)) return -1;
			snprintf(name, sizeof(name), "%s.layers.%d.refiner_scale", prefix, i);
			if (ace_vector(st, name, &l->refiner_scale, 1)) return -1;
		}
	}
	return 0;
}

static void ace_tower_close(ace_tower *tower)
{
	for (int i = 0; i < ACE_LAYERS; ++i) {
		cats_free(tower->layer[i].refiner_key);
		tower->layer[i].refiner_key = NULL;
	}
}

typedef struct {
	float *kv, *state, *filter;
} ace_cache;

typedef struct {
	float *mem, *norm, *update, *a, *b, *c, *d, *e;
	float *positions, *cosine, *sine, *delta_state, *filter_state;
	ace_mat_work mat;
	int frames;
	int audio_start;	// first audio row of a DiT sequence (enables the refiner); 0 = none
} ace_tower_work;

static void ace_work_close(ace_tower_work *w)
{
	free(w->mat.wide);
	cats_free(w->mem);
}

static int ace_work_open(ace_tower_work *w, int frames)
{
	memset(w, 0, sizeof(*w));
	const size_t stride = (size_t)frames;
	size_t count = stride * (5*ACE_HIDDEN+2*ACE_FF+2*ACE_ROTARY+1)
		+ ACE_DH*ACE_DELTA*ACE_DELTA + ACE_QKV*(ACE_TAPS-1);
	w->mem = cats_malloc(count * sizeof(float));
	if (!w->mem) return -1;
	w->frames = frames;
	w->norm = w->mem;
	w->update = w->norm + stride*ACE_HIDDEN;
	w->a = w->update + stride*ACE_HIDDEN;
	w->b = w->a + stride*ACE_FF;
	w->c = w->b + stride*ACE_FF;
	w->d = w->c + stride*ACE_HIDDEN;
	w->e = w->d + stride*ACE_HIDDEN;
	w->positions = w->e + stride*ACE_HIDDEN;
	w->cosine = w->positions + stride;
	w->sine = w->cosine + stride*ACE_ROTARY;
	w->delta_state = w->sine + stride*ACE_ROTARY;
	w->filter_state = w->delta_state + ACE_DH*ACE_DELTA*ACE_DELTA;
	return 0;
}

static void ace_rope(ace_tower_work *w, int start, int frames)
{
	for (int t = 0; t < frames; ++t) w->positions[t] = (float)(start+t);
	cats_rope_table(w->cosine, w->sine, w->positions, frames, ACE_ROTARY, 10000000.0f);
}

// One layer, with a persistent cache for autoregression or a fresh state for a full pass.
static int ace_tower_layer(ace_tower_work *w, const ace_tower *tower, int index,
	float *x, int frames, int start, int capacity, ace_cache *cache, int bidirectional)
{
	const ace_layer *l = &tower->layer[index];
	const int h = tower->hidden;
	const int full = index % 4 == 3;
	const int reverse = bidirectional && !full && (index & 1);
	#pragma omp parallel for schedule(static) if(frames > 1)
	for (int t = 0; t < frames; ++t)
		cats_rmsnorm_offset(w->norm + (size_t)t*h, x + (size_t)(reverse ? frames-1-t : t)*h,
			l->norm1, tower->offset, h, 1e-6f);

	if (full) {
		if (ace_mat(w->a, w->norm, &l->q, frames, NULL, &w->mat) ||
		    ace_mat(w->c, w->norm, &l->k, frames, NULL, &w->mat) ||
		    ace_mat(w->d, w->norm, &l->v, frames, NULL, &w->mat)) return -1;
		const int kv = ACE_KH*ACE_HEAD;
		#pragma omp parallel for schedule(static) if(frames > 1)
		for (int t = 0; t < frames; ++t) {
			const float *cs = w->cosine + t*ACE_ROTARY, *sn = w->sine + t*ACE_ROTARY;
			for (int head = 0; head < ACE_QH; ++head) {
				const float *q = w->a + ((size_t)t*ACE_QH+head)*2*ACE_HEAD;
				float *dst = w->b + ((size_t)t*ACE_QH+head)*ACE_HEAD;
				cats_rmsnorm_offset(dst, q, l->qnorm, tower->offset, ACE_HEAD, 1e-6f);
				cats_rope_block(dst, cs, sn, ACE_ROTARY);
			}
			for (int head = 0; head < ACE_KH; ++head) {
				float *k = w->c + (size_t)t*kv+head*ACE_HEAD;
				cats_rmsnorm_offset(k, k, l->knorm, tower->offset, ACE_HEAD, 1e-6f);
				cats_rope_block(k, cs, sn, ACE_ROTARY);
			}
		}
		if (cache) {
			float *keys = cache->kv, *values = keys + (size_t)capacity*kv;
			memcpy(keys + (size_t)start*kv, w->c, (size_t)frames*kv*sizeof(float));
			memcpy(values + (size_t)start*kv, w->d, (size_t)frames*kv*sizeof(float));
			if (start) {
				float scores[(size_t)ACE_QH*(start+frames)];
				for (int t = 0; t < frames; ++t)
					cats_attention_cached(w->e+(size_t)t*ACE_HIDDEN, w->b+(size_t)t*ACE_HIDDEN,
						keys, values, start+t, ACE_QH, ACE_KH, ACE_HEAD, 1.0f/16.0f, 0, scores);
			} else if (cats_attention(w->e, w->b, w->c, w->d, frames, ACE_QH, ACE_KH,
				ACE_HEAD, 1.0f/16.0f, 0, 1)) return -1;
		} else if (cats_attention(w->e, w->b, w->c, w->d, frames, ACE_QH, ACE_KH, ACE_HEAD,
			1.0f/16.0f, 0, !bidirectional)) return -1;
		#pragma omp parallel for schedule(static) if(frames > 1)
		for (int j = 0; j < frames*ACE_QH; ++j)
			for (int d = 0; d < ACE_HEAD; ++d)
				w->e[(size_t)j*ACE_HEAD+d] /= 1.0f + expf(-w->a[((size_t)2*j+1)*ACE_HEAD+d]);
	} else {
		float *history = cache ? cache->filter : w->filter_state;
		float *state = cache ? cache->state : w->delta_state;
		if (!cache) {
			memset(history, 0, ACE_QKV*(ACE_TAPS-1)*sizeof(float));
			memset(state, 0, ACE_DH*ACE_DELTA*ACE_DELTA*sizeof(float));
		}
		if (ace_mat(w->a, w->norm, &l->qkv, frames, NULL, &w->mat) ||
		    ace_mat(w->b, w->norm, &l->z, frames, NULL, &w->mat) ||
		    ace_mat(w->c, w->norm, &l->a, frames, NULL, &w->mat) ||
		    ace_mat(w->d, w->norm, &l->b, frames, NULL, &w->mat)) return -1;
		cats_depthwise_causal_silu(w->a, history, l->filter, frames, ACE_QKV, ACE_TAPS);
		cats_gated_delta_scan(w->e, state, w->a, w->c, w->d, w->b, l->log_a, l->dt,
			l->delta_norm, frames, ACE_DH, ACE_DELTA);
	}
	if (ace_mat(w->update, w->e, &l->o, frames, NULL, &w->mat)) return -1;
	if (l->refiner_key && w->audio_start > 0 && w->audio_start < frames) {
		// Refiner: every audio row reads 16 learned key/value rows with its own post-mixer query (the rotated,
		// normalized query of an attention layer; the raw convolved query of a GDN layer), and the result,
		// scaled, is added to the mixer output before the residual.
		const int heads = full ? ACE_QH : ACE_DH, width = full ? ACE_HEAD : ACE_DELTA;
		const float scale = 1.0f/sqrtf((float)width);
		#pragma omp parallel for schedule(static)
		for (int r = w->audio_start; r < frames; ++r) {
			const int s = reverse ? frames-1-r : r;
			float *out = w->update + (size_t)s*h;
			for (int head = 0; head < heads; ++head) {
				const float *q = full ? w->b + ((size_t)s*ACE_QH+head)*ACE_HEAD
					: w->a + (size_t)s*ACE_QKV + (size_t)head*ACE_DELTA;
				float p[ACE_REFINER_ROWS], peak = -INFINITY, total = 0;
				for (int j = 0; j < ACE_REFINER_ROWS; ++j) {
					p[j] = cats_dot_f32(q, l->refiner_key + (size_t)j*ACE_HIDDEN + (size_t)head*width, width)*scale;
					if (p[j] > peak) peak = p[j];
				}
				for (int j = 0; j < ACE_REFINER_ROWS; ++j) { p[j] = expf(p[j]-peak); total += p[j]; }
				for (int d = 0; d < width; ++d) {
					float sum = 0;
					for (int j = 0; j < ACE_REFINER_ROWS; ++j)
						sum += p[j]*l->refiner_value[(size_t)j*ACE_HIDDEN + (size_t)head*width + d];
					out[(size_t)head*width+d] += l->refiner_scale*sum/total;
				}
			}
		}
	}
	#pragma omp parallel for schedule(static) if(frames > 1)
	for (int t = 0; t < frames; ++t) {
		float *row = x + (size_t)t*h;
		const float *change = w->update + (size_t)(reverse ? frames-1-t : t)*h;
		for (int j = 0; j < h; ++j) row[j] += change[j];
		cats_rmsnorm_offset(w->norm + (size_t)t*h, row, l->norm2, tower->offset, h, 1e-6f);
	}
	if (ace_mat(w->a, w->norm, &l->gate, frames, NULL, &w->mat) ||
	    ace_mat(w->b, w->norm, &l->up, frames, NULL, &w->mat)) return -1;
	cats_swiglu(w->a, w->b, (size_t)frames*tower->ffn);
	if (ace_mat(w->update, w->a, &l->down, frames, NULL, &w->mat)) return -1;
	for (size_t j = 0; j < (size_t)frames*h; ++j) x[j] += w->update[j];
	return 0;
}

static int ace_tower_run(ace_tower_work *w, const ace_tower *tower, float *x, int frames, int bidir)
{
	ace_rope(w, 0, frames);
	for (int i = 0; i < ACE_LAYERS; ++i)
		if (ace_tower_layer(w, tower, i, x, frames, 0, 0, NULL, bidir)) return -1;
	for (int i = 0; i < frames; ++i) {
		float *row = x + (size_t)i*tower->hidden;
		cats_rmsnorm_offset(row, row, tower->norm, tower->offset, tower->hidden, 1e-6f);
	}
	return 0;
}

#endif
