//---------------------------------------------------------
//	Cat's eye - Mistral-Multimodal-Embed tokenizer (byte-level BPE, Tekken style)
//
//		Reads the .mm2t file written by tools/mme2_tokenizer.py (or mme2_prune.py). Follows the Hugging Face
//		tokenizer.json: the text is split by the Tekken regex (hand-coded below, Unicode classes come from the
//		file), every piece is looked up whole first (ignore_merges) and otherwise BPE-merged over its UTF-8 bytes,
//		and the result is wrapped as [<s>, ..., </s>]. Literal special-token strings in the text (e.g. "</s>")
//		are not recognised; they are tokenized as ordinary text.
//---------------------------------------------------------

#ifndef MME2_TOKENIZER_H
#define MME2_TOKENIZER_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#define MM2T_BOS 1
#define MM2T_EOS 2

typedef struct {
	uint32_t n_vocab, n_merges, n_ranges;
	uint8_t *pool;			// all token bytes back to back
	uint32_t *off;			// n_vocab + 1 offsets into pool
	uint32_t *shash;		// open-addressing table: token id + 1 (0 = empty)
	uint32_t smask;
	uint64_t *pkey;			// (left << 32 | right) + 1, 0 = empty
	uint32_t *prank, *pres;
	uint32_t pmask;
	int byte_id[256];		// id of the one-byte token, -1 if absent
	uint32_t *rfirst, *rlast;	// Unicode class ranges (sorted)
	uint8_t *rflags;
	uint8_t ascii[128];
} mme2_tok;

enum { MM2_U = 1, MM2_L = 2, MM2_LETTER = 4, MM2_NUM = 8, MM2_SPACE = 16 };

static uint32_t mm2t_hash(const uint8_t *s, size_t n)
{
	uint32_t h = 2166136261u;
	for (size_t i = 0; i < n; i++) { h ^= s[i]; h *= 16777619u; }
	return h;
}
static uint32_t mm2t_pair_hash(uint32_t a, uint32_t b)
{
	uint64_t x = ((uint64_t)a << 32 | b) * 0x9E3779B97F4A7C15ull;
	return (uint32_t)(x >> 32);
}
static int mm2t_find(const mme2_tok *t, const uint8_t *s, size_t n)
{
	for (uint32_t i = mm2t_hash(s, n) & t->smask;; i = (i + 1) & t->smask) {
		uint32_t e = t->shash[i];
		if (!e) return -1;
		uint32_t id = e - 1, len = t->off[id + 1] - t->off[id];
		if (len == n && !memcmp(t->pool + t->off[id], s, n)) return (int)id;
	}
}
static void mm2t_free(mme2_tok *t)
{
	free(t->pool); free(t->off); free(t->shash); free(t->pkey); free(t->prank); free(t->pres);
	free(t->rfirst); free(t->rlast); free(t->rflags);
	memset(t, 0, sizeof(*t));
}
static int mm2t_flags_search(const mme2_tok *t, uint32_t c)
{
	uint32_t lo = 0, hi = t->n_ranges;
	while (lo < hi) {
		uint32_t m = (lo + hi) / 2;
		if (c < t->rfirst[m]) hi = m;
		else if (c > t->rlast[m]) lo = m + 1;
		else return t->rflags[m];
	}
	return 0;
}
static inline int mm2t_flags(const mme2_tok *t, uint32_t c) { return c < 128 ? t->ascii[c] : mm2t_flags_search(t, c); }
// Loads from a memory image (the caller keeps `buf` alive only during the call; everything is copied).
static int mm2t_load_mem(mme2_tok *t, const uint8_t *buf, size_t size)
{
	memset(t, 0, sizeof(*t));
	if (size < 16 || memcmp(buf, "MM2T", 4)) return -1;
	memcpy(&t->n_vocab, buf + 4, 4);
	memcpy(&t->n_merges, buf + 8, 4);
	memcpy(&t->n_ranges, buf + 12, 4);
	const uint8_t *p = buf + 16, *end = buf + size;
	t->off = (uint32_t*)malloc(((size_t)t->n_vocab + 1) * 4);
	t->pool = (uint8_t*)malloc(size);
	if (!t->off || !t->pool) goto bad;
	size_t used = 0;
	for (uint32_t i = 0; i < t->n_vocab; i++) {
		uint16_t len;
		if (p + 2 > end) goto bad;
		memcpy(&len, p, 2); p += 2;
		if (p + len > end) goto bad;
		memcpy(t->pool + used, p, len); p += len;
		t->off[i] = (uint32_t)used;
		used += len;
	}
	t->off[t->n_vocab] = (uint32_t)used;
	for (t->smask = 1; t->smask < t->n_vocab * 2; t->smask <<= 1) ;
	t->smask--;
	t->shash = (uint32_t*)calloc((size_t)t->smask + 1, 4);
	for (t->pmask = 1; t->pmask < t->n_merges * 2; t->pmask <<= 1) ;
	t->pmask--;
	t->pkey = (uint64_t*)calloc((size_t)t->pmask + 1, 8);
	t->prank = (uint32_t*)malloc(((size_t)t->pmask + 1) * 4);
	t->pres = (uint32_t*)malloc(((size_t)t->pmask + 1) * 4);
	if (!t->shash || !t->pkey || !t->prank || !t->pres) goto bad;
	for (uint32_t id = 0; id < t->n_vocab; id++) {
		uint32_t len = t->off[id + 1] - t->off[id];
		if (!len) continue;				// special token
		uint32_t i = mm2t_hash(t->pool + t->off[id], len) & t->smask;
		while (t->shash[i]) i = (i + 1) & t->smask;
		t->shash[i] = id + 1;
	}
	if (p + (size_t)t->n_merges * 12 > end) goto bad;
	for (uint32_t r = 0; r < t->n_merges; r++, p += 12) {
		uint32_t m[3];
		memcpy(m, p, 12);
		uint32_t i = mm2t_pair_hash(m[0], m[1]) & t->pmask;
		while (t->pkey[i]) i = (i + 1) & t->pmask;
		t->pkey[i] = ((uint64_t)m[0] << 32 | m[1]) + 1;
		t->prank[i] = r;
		t->pres[i] = m[2];
	}
	t->rfirst = (uint32_t*)malloc(((size_t)t->n_ranges + 1) * 4);
	t->rlast = (uint32_t*)malloc(((size_t)t->n_ranges + 1) * 4);
	t->rflags = (uint8_t*)malloc((size_t)t->n_ranges + 1);
	if (!t->rfirst || !t->rlast || !t->rflags || p + (size_t)t->n_ranges * 9 > end) goto bad;
	for (uint32_t r = 0; r < t->n_ranges; r++, p += 9) {
		memcpy(&t->rfirst[r], p, 4); memcpy(&t->rlast[r], p + 4, 4); t->rflags[r] = p[8];
	}
	for (uint32_t c = 0; c < 128; c++) {
		t->ascii[c] = (uint8_t)mm2t_flags_search(t, c);
	}
	for (int b = 0; b < 256; b++) { uint8_t ch = (uint8_t)b; t->byte_id[b] = mm2t_find(t, &ch, 1); }
	return 0;
bad:
	mm2t_free(t);
	return -1;
}
static int mm2t_load(mme2_tok *t, const char *path)
{
	FILE *f = fopen(path, "rb");
	if (!f) return -1;
	fseek(f, 0, SEEK_END);
	long n = ftell(f);
	fseek(f, 0, SEEK_SET);
	uint8_t *buf = (uint8_t*)malloc((size_t)n + 1);
	int rc = -1;
	if (buf && fread(buf, 1, (size_t)n, f) == (size_t)n) rc = mm2t_load_mem(t, buf, (size_t)n);
	free(buf);
	fclose(f);
	return rc;
}
static int mm2t_merge_lookup(const mme2_tok *t, uint32_t a, uint32_t b, uint32_t *rank, uint32_t *res)
{
	uint64_t key = ((uint64_t)a << 32 | b) + 1;
	for (uint32_t i = mm2t_pair_hash(a, b) & t->pmask; t->pkey[i]; i = (i + 1) & t->pmask)
		if (t->pkey[i] == key) { *rank = t->prank[i]; *res = t->pres[i]; return 1; }
	return 0;
}

// ---- the Tekken pre-tokenizer regex ------------------------------------------------------------
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
// | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
// | \p{N} | ?[^\s\p{L}\p{N}]+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+
// Each alternative below follows the backtracking order of the regex engine.

typedef struct { const mme2_tok *t; const uint32_t *cp; size_t n; } mme2_text;
#define MM2_F(x, i) mm2t_flags((x)->t, (x)->cp[i])
static int mm2_nl(uint32_t c) { return c == '\r' || c == '\n'; }

// [U]*[L]+ starting at s; returns the end or 0
static size_t mm2_alt1(const mme2_text *x, size_t s)
{
	size_t e = s;
	while (e < x->n && (MM2_F(x, e) & MM2_U)) e++;
	for (size_t k = e;; k--) {
		if (k < x->n && (MM2_F(x, k) & MM2_L)) {
			size_t m = k;
			while (m < x->n && (MM2_F(x, m) & MM2_L)) m++;
			return m;
		}
		if (k == s) return 0;
	}
}
// [U]+[L]* starting at s; returns the end or 0
static size_t mm2_alt2(const mme2_text *x, size_t s)
{
	size_t e = s;
	while (e < x->n && (MM2_F(x, e) & MM2_U)) e++;
	if (e == s) return 0;
	while (e < x->n && (MM2_F(x, e) & MM2_L)) e++;
	return e;
}
static size_t mm2_match(const mme2_text *x, size_t i)
{
	const uint32_t c0 = x->cp[i];
	const int f0 = MM2_F(x, i);
	const int prefix = !mm2_nl(c0) && !(f0 & (MM2_LETTER | MM2_NUM));
	size_t r;
	if (prefix && i + 1 < x->n && (r = mm2_alt1(x, i + 1))) return r;
	if ((r = mm2_alt1(x, i))) return r;
	if (prefix && i + 1 < x->n && (r = mm2_alt2(x, i + 1))) return r;
	if ((r = mm2_alt2(x, i))) return r;
	if (f0 & MM2_NUM) return i + 1;
	{	// ' '?[^\s\p{L}\p{N}]+[\r\n/]*
		size_t j = i + (c0 == ' ');
		size_t s = j;
		while (j < x->n && !(MM2_F(x, j) & (MM2_SPACE | MM2_LETTER | MM2_NUM))) j++;
		if (j > s) {
			while (j < x->n && (mm2_nl(x->cp[j]) || x->cp[j] == '/')) j++;
			return j;
		}
	}
	if (f0 & MM2_SPACE) {
		size_t e = i;
		while (e < x->n && (MM2_F(x, e) & MM2_SPACE)) e++;
		for (size_t k = e; k > i; k--) if (mm2_nl(x->cp[k - 1])) return k;	// \s*[\r\n]+
		if (e == x->n) return e;						// \s+(?!\S)
		if (e - 1 > i) return e - 1;
		return e;								// \s+
	}
	return i + 1;
}

// BPE over the bytes of one piece; appends ids. Returns the new count, or -1 when out of room.
static int mm2t_piece(const mme2_tok *t, const uint8_t *s, size_t n, int *ids, int cnt, int cap, int *sym)
{
	int whole = mm2t_find(t, s, n);
	if (whole >= 0) { if (cnt >= cap) return -1; ids[cnt] = whole; return cnt + 1; }
	size_t ns = 0;
	for (size_t i = 0; i < n; i++) sym[ns++] = t->byte_id[s[i]] >= 0 ? t->byte_id[s[i]] : 0;
	while (ns > 1) {
		uint32_t best = 0xffffffffu, res = 0;
		size_t at = 0;
		for (size_t i = 0; i + 1 < ns; i++) {
			uint32_t r, rr;
			if (mm2t_merge_lookup(t, (uint32_t)sym[i], (uint32_t)sym[i + 1], &r, &rr) && r < best) { best = r; res = rr; at = i; }
		}
		if (best == 0xffffffffu) break;
		sym[at] = (int)res;
		memmove(sym + at + 1, sym + at + 2, (ns - at - 2) * sizeof(int));
		ns--;
	}
	if (cnt + (int)ns > cap) return -1;
	for (size_t i = 0; i < ns; i++) ids[cnt++] = sym[i];
	return cnt;
}

// UTF-8 text -> [<s>, ids..., </s>]. Returns the id count, or -1 on error / when `cap` is too small.
static int mm2t_encode(const mme2_tok *t, const char *text, int *ids, int cap)
{
	const uint8_t *u = (const uint8_t*)text;
	size_t n = strlen(text), nc = 0;
	uint32_t *cp = (uint32_t*)malloc((n + 1) * sizeof(uint32_t));
	size_t *bo = (size_t*)malloc((n + 2) * sizeof(size_t));
	int *sym = (int*)malloc((n + 1) * sizeof(int));
	int cnt = 0;
	if (!cp || !bo || !sym) goto fail;
	for (size_t i = 0; i < n; nc++) {
		uint32_t c = u[i];
		size_t len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
		if (len > 1 && i + len <= n) {
			c &= (0xffu >> (len + 1));
			for (size_t k = 1; k < len; k++) c = c << 6 | (u[i + k] & 0x3f);
		} else len = 1;
		cp[nc] = c; bo[nc] = i;
		i += len;
	}
	bo[nc] = n;
	if (cap < 2) goto fail;
	ids[cnt++] = MM2T_BOS;
	mme2_text x = { t, cp, nc };
	for (size_t i = 0; i < nc;) {
		size_t e = mm2_match(&x, i);
		if (e <= i) e = i + 1;
		int r = mm2t_piece(t, u + bo[i], bo[e] - bo[i], ids, cnt, cap - 1, sym);
		if (r < 0) goto fail;
		cnt = r;
		i = e;
	}
	ids[cnt++] = MM2T_EOS;
	free(cp); free(bo); free(sym);
	return cnt;
fail:
	free(cp); free(bo); free(sym);
	return -1;
}

#endif /* MME2_TOKENIZER_H */
