//---------------------------------------------------------
//	Cat's eye - mme2_web: Mistral-Multimodal-Embed-1B text / image vectors in the browser (Emscripten)
//
//	Independent towers: a model file may hold only one tower (mme2 quantize -V / -T), so a page can load the image
//	tower (about 180-230 MB) first and the text tower (about 270-350 MB) only when text search is used.
//	JS passes the files through malloc'd buffers (a model buffer's ownership moves to C; the tokenizer is copied).
//	Build: make -C embed web   (see web/mme2.html)
//---------------------------------------------------------

#include <emscripten.h>
#include "mme2_embed.h"
#include "mme2_tokenizer.h"

// Two slots so the page can load the image tower first and the (large) text tower only when text search is used.
// A file holding both towers goes to the image slot and also serves text unless a text-only file is loaded.
typedef struct { mme2_model m; uint8_t *buf; int used; } slot_t;
static slot_t slot[2];			// 0 = text-only file, 1 = image-only or both
static mme2_tok tok;
static int have_tok;

static const mme2_model *text_model(void)
{
	if (slot[0].used && slot[0].m.has_text) return &slot[0].m;
	if (slot[1].used && slot[1].m.has_text) return &slot[1].m;
	return NULL;
}
static const mme2_model *vision_model(void) { return slot[1].used && slot[1].m.has_vision ? &slot[1].m : NULL; }
static void slot_free(slot_t *s)
{
	if (s->used) mme2_free(&s->m);
	free(s->buf);
	memset(s, 0, sizeof(*s));
}
static int towers(void) { return (text_model() ? 1 : 0) | (vision_model() ? 2 : 0); }

EMSCRIPTEN_KEEPALIVE int mme2w_dim(void) { return MME2_OUT_DIM; }
// Threads to use (pthread build only; the single-thread build ignores it). Returns the number actually available.
EMSCRIPTEN_KEEPALIVE int mme2w_set_threads(int n)
{
#ifdef __EMSCRIPTEN_PTHREADS__
	cats_set_threads(n);
	return cats_pool.started + 1;
#else
	(void)n;
	return 1;
#endif
}

// Takes ownership of buf (from Module._malloc). A text-only file replaces the text slot, any other file the image slot
// (a file with both towers also clears the text slot). Returns -1 on error, else the towers available now: 1 = text, 2 = vision.
EMSCRIPTEN_KEEPALIVE int mme2w_load(uint8_t *buf, size_t size)
{
	slot_t next = { .buf = buf };
	if (mme2_load_mem(&next.m, buf, size)) { free(buf); return -1; }
	next.used = 1;
	const int idx = next.m.has_vision ? 1 : 0;
	slot_free(&slot[idx]);
	if (next.m.has_text && next.m.has_vision) slot_free(&slot[0]);
	slot[idx] = next;
	return towers();
}
// Frees one slot's model (tower: 1 = the text-only model, 2 = the image / combined model). Returns the towers left.
EMSCRIPTEN_KEEPALIVE int mme2w_unload(int tower)
{
	slot_free(&slot[tower == 1 ? 0 : 1]);
	return towers();
}

// The .mm2t bytes (copied; the caller may free buf afterwards).
EMSCRIPTEN_KEEPALIVE int mme2w_load_tokenizer(const uint8_t *buf, size_t size)
{
	if (have_tok) { mm2t_free(&tok); have_tok = 0; }
	if (mm2t_load_mem(&tok, buf, size)) return -1;
	have_tok = 1;
	return 0;
}

EMSCRIPTEN_KEEPALIVE int mme2w_embed_text(const char *text, float *out)
{
	const mme2_model *m = text_model();
	if (!m || !have_tok) return -1;
	int *ids = (int*)malloc(4096 * sizeof(int));
	int cnt = ids ? mm2t_encode(&tok, text, ids, 4096) : -1;
	int rc = cnt < 0 ? -1 : mme2_embed_text_ids(m, ids, (size_t)cnt, out);
	free(ids);
	return rc;
}

// n texts separated by '\n' (a text must not contain a newline) in one pass: the weights are decoded once for all of them. out = n * 1024 floats.
EMSCRIPTEN_KEEPALIVE int mme2w_embed_texts(const char *texts, int n, float *out)
{
	const mme2_model *m = text_model();
	if (!m || !have_tok || n < 1) return -1;
	int **ids = (int**)calloc((size_t)n, sizeof(int*)); size_t *lens = (size_t*)calloc((size_t)n, sizeof(size_t)); int rc = 0;
	const char *p = texts;
	for (int i = 0; i < n && !rc; i++) {
		const char *nl = strchr(p, '\n'); size_t l = nl ? (size_t)(nl - p) : strlen(p);
		char *one = (char*)malloc(l + 1); memcpy(one, p, l); one[l] = 0; p = nl ? nl + 1 : p + l;
		ids[i] = (int*)malloc(4096 * sizeof(int)); int c = ids[i] ? mm2t_encode(&tok, one, ids[i], 4096) : -1; free(one);
		if (c < 0) rc = -1; else lens[i] = (size_t)c;
	}
	if (!rc) rc = mme2_embed_text_batch(m, (const int *const*)ids, lens, n, out);
	for (int i = 0; i < n; i++) free(ids[i]);
	free(ids); free(lens);
	return rc;
}

// rgba: w*h*4 bytes straight from canvas.getImageData(). size = longer side after resizing (224 is quick, 448 the default of the model).
EMSCRIPTEN_KEEPALIVE int mme2w_embed_rgba(const uint8_t *rgba, int w, int h, int size, float *out)
{
	const mme2_model *m = vision_model();
	if (!m || w < 1 || h < 1) return -1;
	uint8_t *rgb = (uint8_t*)malloc((size_t)w * h * 3);
	if (!rgb) return -1;
	for (size_t i = 0, n = (size_t)w * h; i < n; i++) { rgb[3*i] = rgba[4*i]; rgb[3*i+1] = rgba[4*i+1]; rgb[3*i+2] = rgba[4*i+2]; }
	int rc = mme2_embed_image(m, rgb, w, h, size, out);
	free(rgb);
	return rc;
}

EMSCRIPTEN_KEEPALIVE float mme2w_cosine(const float *a, const float *b) { return mme2_cosine(a, b); }
