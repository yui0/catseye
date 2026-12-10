//---------------------------------------------------------
//	Cat's eye - mme2: Mistral-Multimodal-Embed-1B vectors and similarity search (images and text)
//
//		mme2 -m MODEL_DIR vec  FILE_OR_"text"            print the 1024-d unit vector
//		mme2 -m MODEL_DIR sim  QUERY CANDIDATE...        rank candidates by cosine similarity
//		mme2 -m MODEL_DIR -C CACHE index FILE...         embed images once and keep them in the cache
//		mme2 -m MODEL_DIR [-3|-2] [-V|-T] quantize OUT.safetensors
//
//	QUERY / CANDIDATE: an image file (jpg/png/...), or text when it is not an existing file or -t is used
//	(text needs -k TOKENIZER.mm2t; make one with tools/mme2_tokenizer.py or tools/mme2_prune.py).
//	The model takes no prompts: text is embedded as it is. Image embeddings are cached in -C FILE
//	(path + size + mtime + resize length).
//---------------------------------------------------------

// https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_HDR
#include "../stb_image.h"
#include <sys/stat.h>
#include <unistd.h>
#include "mme2_embed.h"
#include "mj_encode.h"
#include "mj_book_data.h"
#include "mme2_tokenizer.h"

typedef struct {
	char *path;
	int is_text;
	float vec[MME2_OUT_DIM];
	int ok;
} item;

static struct {
	mme2_model model;
	mme2_tok tok;
	int have_tok, size;
	const char *model_dir, *cache_path;
} g = { .size = 448 };

// ---- cache: [magic][count] then { path_len, path, size, mtime, resize, vec[1024] } -------------------

typedef struct { char *path; long long size, mtime; int resize; float vec[MME2_OUT_DIM]; } centry;
static centry *cache; static int ncache;

static void cache_load(void)
{
	FILE *f = g.cache_path ? fopen(g.cache_path, "rb") : NULL;
	if (!f) return;
	char magic[4]; int n;
	if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "MM2C", 4) || fread(&n, 4, 1, f) != 1) { fclose(f); return; }
	cache = (centry*)calloc((size_t)n + 1, sizeof(centry));
	for (int i = 0; i < n; i++) {
		int len;
		centry *e = &cache[ncache];
		if (fread(&len, 4, 1, f) != 1 || len <= 0 || len > 4096) break;
		e->path = (char*)malloc((size_t)len + 1);
		if (fread(e->path, 1, (size_t)len, f) != (size_t)len) break;
		e->path[len] = 0;
		if (fread(&e->size, 8, 1, f) != 1 || fread(&e->mtime, 8, 1, f) != 1 || fread(&e->resize, 4, 1, f) != 1 ||
		    fread(e->vec, 4, MME2_OUT_DIM, f) != MME2_OUT_DIM) break;
		ncache++;
	}
	fclose(f);
}
static void cache_save(void)
{
	if (!g.cache_path) return;
	FILE *f = fopen(g.cache_path, "wb");
	if (!f) return;
	fwrite("MM2C", 1, 4, f);
	fwrite(&ncache, 4, 1, f);
	for (int i = 0; i < ncache; i++) {
		int len = (int)strlen(cache[i].path);
		fwrite(&len, 4, 1, f); fwrite(cache[i].path, 1, (size_t)len, f);
		fwrite(&cache[i].size, 8, 1, f); fwrite(&cache[i].mtime, 8, 1, f); fwrite(&cache[i].resize, 4, 1, f);
		fwrite(cache[i].vec, 4, MME2_OUT_DIM, f);
	}
	fclose(f);
}
static centry *cache_find(const char *path, long long size, long long mtime)
{
	for (int i = 0; i < ncache; i++)
		if (!strcmp(cache[i].path, path) && cache[i].size == size && cache[i].mtime == mtime && cache[i].resize == g.size)
			return &cache[i];
	return NULL;
}
static void cache_add(const char *path, long long size, long long mtime, const float *vec)
{
	cache = (centry*)realloc(cache, ((size_t)ncache + 1) * sizeof(centry));
	centry *e = &cache[ncache++];
	e->path = strdup(path); e->size = size; e->mtime = mtime; e->resize = g.size;
	memcpy(e->vec, vec, sizeof(e->vec));
}

// ---- embedding ----------------------------------------------------------------------------------

static double now(void)
{
	struct timespec t;
	clock_gettime(CLOCK_MONOTONIC, &t);
	return t.tv_sec + 1e-9 * t.tv_nsec;
}
static int verbose;
static int ensure_model(void)
{
	if (g.model.st.map) return 0;
	double t0 = now();
	int rc = mme2_load(&g.model, g.model_dir);
	if (verbose) fprintf(stderr, "mme2: model loaded in %.1f s\n", now() - t0);
	return rc;
}
static int embed_text(const char *text, float *out)
{
	if (!g.have_tok) { fprintf(stderr, "mme2: text needs -k TOKENIZER.mm2t\n"); return -1; }
	if (ensure_model()) return -1;
	if (!g.model.has_text) { fprintf(stderr, "mme2: this model file has no text tower\n"); return -1; }
	int *ids = (int*)malloc(8192 * sizeof(int));
	int cnt = ids ? mm2t_encode(&g.tok, text, ids, 8192) : -1;
	int rc = cnt < 0 ? -1 : mme2_embed_text_ids(&g.model, ids, (size_t)cnt, out);
	free(ids);
	return rc;
}
static int embed_image(const char *path, float *out)
{
	struct stat st;
	long long size = 0, mtime = 0;
	if (!stat(path, &st)) { size = st.st_size; mtime = st.st_mtime; }
	centry *c = cache_find(path, size, mtime);
	if (c) { memcpy(out, c->vec, sizeof(c->vec)); return 0; }
	int w, h, ch;
	unsigned char *rgb = stbi_load(path, &w, &h, &ch, 3);
	if (!rgb) { fprintf(stderr, "mme2: cannot read image %s\n", path); return -1; }
	if (ensure_model()) { stbi_image_free(rgb); return -1; }
	if (!g.model.has_vision) { fprintf(stderr, "mme2: this model file has no vision tower\n"); stbi_image_free(rgb); return -1; }
	double t0 = now();
	int rc = mme2_embed_image(&g.model, rgb, w, h, g.size, out);
	if (verbose) fprintf(stderr, "mme2: %s (%dx%d) embedded in %.2f s\n", path, w, h, now() - t0);
	stbi_image_free(rgb);
	if (!rc) cache_add(path, size, mtime, out);
	return rc;
}
static int embed_item(item *it)
{
	it->ok = !(it->is_text ? embed_text(it->path, it->vec) : embed_image(it->path, it->vec));
	return it->ok ? 0 : -1;
}
static int looks_like_file(const char *s) { return access(s, R_OK) == 0; }

static int by_score(const void *a, const void *b)
{
	float x = ((const float*)a)[0], y = ((const float*)b)[0];
	return x < y ? 1 : x > y ? -1 : 0;
}

// ---- calibration (-H FILE): input second moments H = E[x x^T] of every text-tower matrix, for error feedback in -X ----------

typedef struct { const char *name; int n; double cnt; float *H; } hslot;
static hslot *hs; static int nhs;
static void hess_hook(const cats_st_tensor *w, const float *x, size_t t)
{
	if (w->ndim != 2 || strncmp(w->name, "text_model.", 11) || (!strstr(w->name, "layers.") && !strstr(w->name, "text_projection"))) return;
	const int n = (int)w->shape[1];
	hslot *s = NULL;
	for (int i = 0; i < nhs; i++) if (!strcmp(hs[i].name, w->name)) s = &hs[i];
	if (!s) {
		hs = (hslot*)realloc(hs, (size_t)(nhs + 1) * sizeof(hslot));
		s = &hs[nhs++];
		s->name = w->name; s->n = n; s->cnt = 0; s->H = (float*)calloc((size_t)n * n, sizeof(float));
	}
	if (!s->H) return;
	float *xt = (float*)malloc((size_t)n * t * sizeof(float));
	if (!xt) return;
	for (size_t i = 0; i < t; i++) for (int j = 0; j < n; j++) xt[(size_t)j * t + i] = x[i * n + j];
	#pragma omp parallel for schedule(dynamic, 8)
	for (int i = 0; i < n; i++) {
		const float *a = xt + (size_t)i * t;
		for (int j = i; j < n; j++) {
			const float *b = xt + (size_t)j * t;
			float acc = 0;
			for (size_t k = 0; k < t; k++) acc += a[k] * b[k];
			s->H[(size_t)i * n + j] += acc;
		}
	}
	s->cnt += (double)t;
	free(xt);
}
static float *hess_find(const char *name, int n)
{
	for (int i = 0; i < nhs; i++) if (!strcmp(hs[i].name, name) && hs[i].n == n && hs[i].cnt > 0) return hs[i].H;
	return NULL;
}
// reads FILE (one sentence per line), runs the text tower of the source model over it and fills hs[]
static int calibrate(const char *path)
{
	FILE *f = fopen(path, "r");
	if (!f) { fprintf(stderr, "mme2: cannot read %s\n", path); return -1; }
	if (!g.have_tok || ensure_model() || !g.model.has_text) { fprintf(stderr, "mme2: -H needs -k TOKENIZER and a model with a text tower\n"); fclose(f); return -1; }
	mme2_mm_hook = hess_hook;
	char *line = NULL; size_t cap = 0; int lines = 0; long toks = 0;
	int *ids = (int*)malloc(8192 * sizeof(int));
	float v[MME2_OUT_DIM];
	ssize_t len;
	while ((len = getline(&line, &cap, f)) > 0) {
		while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = 0;
		if (len < 4) continue;
		const int cnt = mm2t_encode(&g.tok, line, ids, 8192);
		if (cnt < 2 || mme2_embed_text_ids(&g.model, ids, (size_t)cnt, v)) continue;
		toks += cnt; lines++;
	}
	mme2_mm_hook = NULL;
	free(ids); free(line); fclose(f);
	for (int i = 0; i < nhs; i++) if (hs[i].cnt > 0) {	// mean
		const float inv = (float)(1.0 / hs[i].cnt);
		for (int a = 0; a < hs[i].n; a++) for (int b = a; b < hs[i].n; b++) {
			hs[i].H[(size_t)a * hs[i].n + b] *= inv;
			hs[i].H[(size_t)b * hs[i].n + a] = hs[i].H[(size_t)a * hs[i].n + b];
		}
	}
	fprintf(stderr, "mme2: calibration: %d lines, %ld tokens, %d matrices\n", lines, toks, nhs);
	return lines > 0 ? 0 : -1;
}

// ---- quantize: model.safetensors (bf16) -> Q4_0 / Q3_0 safetensors ------------------------------------

static const char *dtype_name(int d) { return d == CATS_ST_F32 ? "F32" : d == CATS_ST_F16 ? "F16" : d == CATS_ST_Q4_0 ? "Q4_0" : d == CATS_ST_Q3_0 ? "Q3_0" : d == CATS_ST_Q2_0 ? "Q2_0" : "BF16"; }

// 2-D matrices whose input dim is a multiple of 32 become Q4_0 (or Q3_0, 3.5 bit); norms, scalars and the 4-D patch
// convolution keep their dtype. The video encoder is dropped (not ported); drop_text / drop_vision remove a tower.
// refine > 0 searches a better scale per block (slower, lower error).
static int quantize_model(const char *dir, const char *out_path, int refine, const char *keep, int q3_all, const char *q3_words, int drop_text, int drop_vision, int q2_all, const char *q2_words, double xrate, int x_one, const char *q4_words, const char *calib, double damp)
{
	if (calib && xrate > 0 && calibrate(calib)) return -1;
	char in_path[1024];
	snprintf(in_path, sizeof in_path, "%s/model.safetensors", dir);
	cats_st st;
	if (cats_st_open(&st, in_path)) { fprintf(stderr, "mme2: cannot open %s\n", in_path); return -1; }
	cats_st_entry *e = (cats_st_entry*)calloc((size_t)st.count + 1, sizeof(*e));
	void **owned = (void**)calloc((size_t)st.count + 1, sizeof(void*));
	int n = 0, nq = 0;
	uint64_t before = 0, after = 0;
	mj_book *book = NULL;
	if (xrate > 0) {	// trellis coding (-X): the code tables travel with the file
		book = (mj_book*)malloc(sizeof(mj_book));
		mj_init();
		mj_book_build(book, mj_t256_f16, mj_tlo);
	}
	for (int i = 0; i < st.count; i++) {
		const cats_st_tensor *t = &st.tensor[i];
		if (!strncmp(t->name, "temporal_encoder.", 17)) continue;
		if (drop_text && !strncmp(t->name, "text_model.", 11)) continue;
		if (drop_vision && !strncmp(t->name, "vision_model.", 13)) continue;
		if (t->dtype < 0 || ((t->dtype == CATS_ST_Q4_0 || t->dtype == CATS_ST_Q3_0 || t->dtype == CATS_ST_Q2_0 || t->dtype == CATS_ST_MJ) && xrate <= 0)) { fprintf(stderr, "mme2: %s: unsupported dtype\n", t->name); return -1; }
		cats_st_entry *x = &e[n];
		x->name = t->name; x->ndim = t->ndim; memcpy(x->shape, t->shape, sizeof x->shape);
		before += t->end - t->begin;
		int matrix = t->ndim == 2 && t->shape[1] % CATS_Q4_0_BLOCK == 0 && t->dtype != CATS_ST_MJ;
		if (matrix && xrate > 0) {		// -X: trellis-code every matrix, except the names of -Q (Q4_0) and -K (kept)
			int trl = 1;
			const char *lists[2] = { q4_words, keep };
			for (int li = 0; li < 2; li++) if (lists[li]) {
				char list[512];
				snprintf(list, sizeof list, "%s", lists[li]);
				for (char *w = strtok(list, ","); w; w = strtok(NULL, ",")) if (strstr(t->name, w)) trl = 0;
			}
			if (trl && t->shape[1] % 256 == 0) {
				const int rows = (int)t->shape[0], cols = (int)t->shape[1], mp = (rows + 15) / 16 * 16;
				const int embed = strstr(t->name, "embed_tokens") != NULL;	// looked up row by row: rotate only within 16 rows
				const int code = mj_code_from_rate(xrate, x_one);
				float *f = (float*)malloc((size_t)rows * cols * sizeof(float));
				if (code < 0 || !f || cats_st_read_f32(&st, t, f)) { fprintf(stderr, "mme2: bad -X rate or tensor %s\n", t->name); return -1; }
				uint8_t *rec; size_t rb;
				const double t0 = now();
				const float *hh = embed ? NULL : hess_find(t->name, cols);
					const double err = mj_encode_h(f, rows, cols, code, mj_block_for(cols, 1024), embed ? 16 : mj_block_for(mp, 1024), book, &rec, &rb, 1 + (uint32_t)n, hh, damp);
				free(f);
				if (err < 0) { fprintf(stderr, "mme2: cannot trellis-code %s\n", t->name); return -1; }
				fprintf(stderr, "mme2: %-56s %5d x %-5d %6.1f MB  SQNR %5.2f dB  %.0f s%s\n", t->name, rows, cols, rb / 1e6, -10 * log10(err > 0 ? err : 1e-12), now() - t0, hh ? "  [feedback]" : "");
				x->dtype = "MJ"; x->data = rec; x->bytes = rb; owned[n] = rec;
				nq++; after += rb; n++;
				continue;
			}
			if (t->dtype == CATS_ST_Q4_0) { x->dtype = "Q4_0"; x->data = cats_st_raw(&st, t); x->bytes = t->end - t->begin; after += x->bytes; n++; continue; }
		}
		if (matrix && keep) {	// -K a,b : leave tensors whose name contains any of these words in their original dtype
			char list[512];
			snprintf(list, sizeof list, "%s", keep);
			for (char *w = strtok(list, ","); w; w = strtok(NULL, ",")) if (strstr(t->name, w)) matrix = 0;
		}
		int q3 = q3_all;
		if (matrix && q3_words && !q3) {	// -W a,b : Q3_0 for the tensors whose name contains a or b, Q4_0 for the rest
			char list[512];
			snprintf(list, sizeof list, "%s", q3_words);
			for (char *w = strtok(list, ","); w; w = strtok(NULL, ",")) if (strstr(t->name, w)) q3 = 1;
		}
		int q2 = q2_all;
		if (matrix && q2_words && !q2) {	// -Z a,b : Q2_0 (2.5 bit) for the tensors whose name contains a or b
			char list[512];
			snprintf(list, sizeof list, "%s", q2_words);
			for (char *w = strtok(list, ","); w; w = strtok(NULL, ",")) if (strstr(t->name, w)) q2 = 1;
		}
		if (q2) q3 = 0;
		if (matrix) {
			size_t rows = (size_t)t->shape[0], cols = (size_t)t->shape[1];
			size_t rb = q2 ? cats_q2_0_row_bytes(cols) : q3 ? cats_q3_0_row_bytes(cols) : cats_q4_0_row_bytes(cols);
			float *f = (float*)malloc(rows * cols * sizeof(float));
			uint8_t *q = (uint8_t*)malloc(rows * rb);
			if (!f || !q || cats_st_read_f32(&st, t, f)) { fprintf(stderr, "mme2: out of memory / bad tensor %s\n", t->name); return -1; }
			#pragma omp parallel for schedule(static)
			for (long r = 0; r < (long)rows; r++) {
				if (q2) cats_q2_0_quantize_row(f + (size_t)r * cols, cols, q + (size_t)r * rb, refine);
				else if (q3) cats_q3_0_quantize_row(f + (size_t)r * cols, cols, q + (size_t)r * rb, refine);
				else cats_q4_0_quantize_row(f + (size_t)r * cols, cols, q + (size_t)r * rb, refine);
			}
			free(f);
			x->dtype = q2 ? "Q2_0" : q3 ? "Q3_0" : "Q4_0"; x->data = q; x->bytes = rows * rb; owned[n] = q;
			nq++;
		} else {
			x->dtype = dtype_name(t->dtype); x->data = cats_st_raw(&st, t); x->bytes = t->end - t->begin;
		}
		after += x->bytes;
		n++;
	}
	if (book) { e[n].name = "mj_book"; e[n].dtype = "F32"; e[n].ndim = 1; e[n].shape[0] = sizeof(mj_book) / 4; e[n].data = book; e[n].bytes = sizeof(mj_book); n++; }
	int rc = cats_st_write(out_path, e, n, "cats-q4_0");
	fprintf(stderr, "mme2: %d tensors (%d quantized), %.0f MB -> %.0f MB\n", n, nq, before / 1e6, after / 1e6);
	for (int i = 0; i < n; i++) free(owned[i]);
	free(owned); free(e);
	cats_st_close(&st);
	return rc;
}

static void usage(const char *p)
{
	fprintf(stderr,
		"usage: %s -m MODEL_DIR [options] vec  FILE|TEXT\n"
		"       %s -m MODEL_DIR [options] sim  QUERY CANDIDATE...\n"
		"       %s -m MODEL_DIR -C CACHE index FILE...\n"
		"       %s -m MODEL_DIR [-3|-2] [-F] [-V|-T] [-K words] quantize OUT.safetensors   (load it with -m OUT_DIR)\n"
		"  -m DIR   directory with model.safetensors (mistralai/Mistral-Multimodal-Embed-1B, or a quantized one)\n"
		"  -k FILE  tokenizer (.mm2t) for text queries\n"
		"  -s N     image: length of the longer side after resizing (default 448, multiple of 28 is exact)\n"
		"  -n N     print only the first N vector values (vec)\n"
		"  -N N     show the best N matches (sim, default 10)\n"
		"  -C FILE  cache image embeddings\n"
		"  -t       treat the argument as text even if a file of that name exists\n"
		"  -3       quantize: Q3_0 (3.5 bit) instead of Q4_0 (4.5 bit)\n"
		"  -W a,b   quantize: Q3_0 only for tensors whose name contains a or b (the rest stay Q4_0)\n"
		"  -2       quantize: Q2_0 (2.5 bit)\n"
		"  -Z a,b   quantize: Q2_0 only for tensors whose name contains a or b (the rest follow -3 / Q4_0)\n"
		"  -F       quantize: plain GGML scales (faster, larger error)\n"
		"  -X RATE  quantize: trellis coding (see mj_encode.h), RATE bits per weight 0.5 .. 2.5 in steps of 0.25; with -1, RATE 1..4 and one weight per state\n"
		"  -H FILE  quantize with -X: calibration text (one sentence per line, needs -k); the text matrices are coded with error feedback\n"
		"  -D X     damping of the calibration Hessian (default 0.1)\n"
		"  -Q a,b   quantize with -X: tensors whose name contains a or b stay Q4_0 (an input that is already Q4_0 is copied)\n"
		"  -V / -T  quantize: drop the vision tower / the text tower\n"
		"  -K a,b   quantize: keep tensors whose name contains a or b unquantized (e.g. embed_tokens)\n"
		"  -j N     threads (default: physical cores, or OMP_NUM_THREADS)\n"
		"  -v       print timings\n", p, p, p, p);
	exit(2);
}

int main(int argc, char **argv)
{
	int show = MME2_OUT_DIM, top = 10, force_text = 0, threads = 0, fast_q = 0, q3 = 0, q2 = 0, drop_text = 0, drop_vision = 0, c;
	const char *keep_list = NULL, *tokpath = NULL, *q3_list = NULL, *q2_list = NULL, *q4_list = NULL;
	double xrate = 0, damp = 0.1; int x_one = 0; const char *calib = NULL;
	opterr = 1;
	while ((c = getopt(argc, argv, "m:k:s:n:N:C:j:K:W:Z:X:Q:H:D:1tvF32VT")) != -1) {
		switch (c) {
		case 'm': g.model_dir = optarg; break;
		case 'k': tokpath = optarg; break;
		case 's': g.size = atoi(optarg); break;
		case 'n': show = atoi(optarg); break;
		case 'N': top = atoi(optarg); break;
		case 'C': g.cache_path = optarg; break;
		case 't': force_text = 1; break;
		case 'v': verbose = 1; break;
		case 'F': fast_q = 1; break;
		case '3': q3 = 1; break;
		case '2': q2 = 1; break;
		case 'Z': q2_list = optarg; break;
		case 'X': xrate = atof(optarg); break;
		case 'Q': q4_list = optarg; break;
		case '1': x_one = 1; break;
		case 'H': calib = optarg; break;
		case 'D': damp = atof(optarg); break;
		case 'V': drop_vision = 1; break;
		case 'T': drop_text = 1; break;
		case 'K': keep_list = optarg; break;
		case 'W': q3_list = optarg; break;
		case 'j': threads = atoi(optarg); break;
		default: usage(argv[0]);
		}
	}
	if (!g.model_dir || optind >= argc) usage(argv[0]);
	if (g.size < MME2_GRID || g.size > 2048) usage(argv[0]);
	if (tokpath) {
		if (mm2t_load(&g.tok, tokpath)) { fprintf(stderr, "mme2: cannot read tokenizer %s\n", tokpath); return 1; }
		g.have_tok = 1;
	}
	cats_set_threads(threads);
	const char *cmd = argv[optind++];
	if (!strcmp(cmd, "quantize") && optind < argc)
		return quantize_model(g.model_dir, argv[optind], !fast_q, keep_list, q3, q3_list, drop_text, drop_vision, q2, q2_list, xrate, x_one, q4_list, calib, damp) ? 1 : 0;
	cache_load();
	int rc = 0;
	if (!strcmp(cmd, "vec") && optind < argc) {
		item it = { .path = argv[optind] };
		it.is_text = force_text || !looks_like_file(it.path);
		if (embed_item(&it)) return 1;
		if (show > MME2_OUT_DIM) show = MME2_OUT_DIM;
		for (int i = 0; i < show; i++) printf("%.7g%c", it.vec[i], i + 1 < show ? ' ' : '\n');
	} else if (!strcmp(cmd, "index") && optind < argc) {
		// embed every file once and keep the vectors in the -C cache (saved every 25 images)
		int total = argc - optind, done = 0, failed = 0;
		double t0 = now();
		for (int i = optind; i < argc; i++) {
			float v[MME2_OUT_DIM];
			if (embed_image(argv[i], v)) failed++;
			if (++done % 25 == 0 || done == total) {
				cache_save();
				fprintf(stderr, "mme2: %d/%d indexed (%d failed), %.0f s elapsed\n", done, total, failed, now() - t0);
			}
		}
	} else if (!strcmp(cmd, "sim") && optind + 1 < argc) {
		item q = { .path = argv[optind++] };
		q.is_text = force_text || !looks_like_file(q.path);
		if (embed_item(&q)) return 1;
		int n = argc - optind;
		float (*rank)[2] = (float(*)[2])malloc((size_t)n * sizeof(*rank));
		item *cand = (item*)calloc((size_t)n, sizeof(item));
		int m = 0;
		for (int i = 0; i < n; i++) {
			cand[i].path = argv[optind + i];
			cand[i].is_text = looks_like_file(cand[i].path) ? 0 : 1;
			if (embed_item(&cand[i])) { fprintf(stderr, "skipped %s\n", cand[i].path); continue; }
			rank[m][0] = mme2_cosine(q.vec, cand[i].vec);
			rank[m][1] = (float)i;
			m++;
		}
		qsort(rank, (size_t)m, sizeof(*rank), by_score);
		if (top > m) top = m;
		for (int i = 0; i < top; i++) printf("%.4f  %s\n", rank[i][0], cand[(int)rank[i][1]].path);
		free(rank); free(cand);
	} else {
		usage(argv[0]);
	}
	cache_save();
	if (g.model.st.map) mme2_free(&g.model);
	return rc;
}
