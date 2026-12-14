#ifndef ACE_LANGUAGE_H
#define ACE_LANGUAGE_H

enum { ACE_MUSIC_VOCAB = 32768, ACE_MUSIC_RATE = 25, ACE_MAX_MUSIC_SECONDS = 600, ACE_LM_VISITS = 32, ACE_LM_PREFIX = 1536 };

typedef struct {
	cats_bpe bpe;
	uint8_t *blob;
} ace_tokenizer;

static int ace_path(char *path, size_t size, const char *dir, const char *file)
{
	int length = snprintf(path, size, "%s/%s", dir, file);
	if (length < 0 || (size_t)length >= size) {
		fprintf(stderr, "ace-music: path too long: %s\n", dir);
		return -1;
	}
	return 0;
}

static void ace_tokenizer_close(ace_tokenizer *t)
{
	cats_bpe_free(&t->bpe);
	free(t->blob);
	t->blob = NULL;
}

static int ace_tokenizer_open(ace_tokenizer *t, const char *path)
{
	memset(t, 0, sizeof(*t));
	FILE *f = fopen(path, "rb");
	if (!f) { perror(path); return -1; }
	struct stat st;
	if (fstat(fileno(f), &st) || st.st_size < 1 || st.st_size > 64*1024*1024) {
		fclose(f);
		fprintf(stderr, "ace-music: invalid tokenizer size: %s\n", path);
		return -1;
	}
	size_t size = (size_t)st.st_size, length = 0;
	char *json = malloc(size + 1);
	int rc = -1;
	if (json && fread(json, 1, size, f) == size) {
		json[size] = 0;
		if (!cats_bpe_from_json(json, size, &t->blob, &length) &&
		    !cats_bpe_load(&t->bpe, t->blob, length)) {
			t->bpe.split_qwen = 1;
			rc = 0;
		}
	}
	free(json);
	fclose(f);
	if (rc) {
		fprintf(stderr, "ace-music: invalid BPE tokenizer: %s\n", path);
		ace_tokenizer_close(t);
	}
	return rc;
}

static float ace_normal(uint64_t *seed)
{
	float u = 1.0f - cats_rand01(seed);
	float v = cats_rand01(seed);
	return sqrtf(-2.0f*logf(u))*cosf(2.0f*(float)M_PI*v);
}

typedef struct {
	cats_st weights, loop;
	ace_tower tower;
	ace_matrix embed, projection;
	ace_cache cache[ACE_LM_VISITS];
	float scale[ACE_HIDDEN], decay[ACE_HIDDEN];
	int capacity;
} ace_lm;

static void ace_lm_close(ace_lm *lm)
{
	for (int i = 0; i < ACE_LM_VISITS; ++i) {
		cats_free(lm->cache[i].kv);
		cats_free(lm->cache[i].state);
		cats_free(lm->cache[i].filter);
	}
	cats_st_close(&lm->weights);
	cats_st_close(&lm->loop);
}

static int ace_lm_open(ace_lm *lm, const char *dir, int capacity)
{
	char path[4096];
	lm->capacity = capacity;
	if (ace_path(path, sizeof(path), dir, "model.safetensors") || cats_st_open(&lm->weights, path)) {
		fprintf(stderr, "ace-music: cannot read language model in %s\n", dir);
		return -1;
	}
	if (ace_path(path, sizeof(path), dir, "loop/weights.safetensors") || cats_st_open(&lm->loop, path)) {
		fprintf(stderr, "ace-music: cannot read language-model loop in %s\n", dir);
		return -1;
	}
	if (ace_tower_open(&lm->tower, &lm->weights, "language_model.model",
	    "language_model.model.norm.weight", ACE_HIDDEN, ACE_FF, 0) ||
	    ace_matrix_rows(&lm->embed, &lm->weights, "language_model.model.embed_tokens", ACE_HIDDEN) ||
	    ace_matrix_open(&lm->projection, &lm->loop, "projection", ACE_HIDDEN, ACE_HIDDEN) ||
	    ace_vector(&lm->loop, "dt_bias", lm->scale, ACE_HIDDEN) ||
	    ace_vector(&lm->loop, "log_a", lm->decay, ACE_HIDDEN)) return -1;
	for (int i = 0; i < ACE_HIDDEN; ++i) {
		lm->scale[i] = cats_softplus(lm->scale[i]);
		lm->decay[i] = expf(-lm->scale[i]*expf(lm->decay[i]));
	}
	for (int i = 0; i < ACE_LM_VISITS; ++i) {
		ace_cache *c = &lm->cache[i];
		if (i % 4 == 3) {
			c->kv = cats_malloc((size_t)capacity*2*ACE_KH*ACE_HEAD*sizeof(float));
			if (!c->kv) return -1;
		} else {
			c->state = cats_calloc(ACE_DH*ACE_DELTA*ACE_DELTA, sizeof(float));
			c->filter = cats_calloc(ACE_QKV*(ACE_TAPS-1), sizeof(float));
			if (!c->state || !c->filter) return -1;
		}
	}
	return 0;
}

static int ace_lm_forward(ace_lm *lm, ace_tower_work *w, float *x, float *anchor,
	const int *tokens, int frames, int start)
{
	for (int t = 0; t < frames; ++t)
		if (ace_embed(&lm->embed, x + (size_t)t*ACE_HIDDEN, tokens[t])) return -1;
	ace_rope(w, start, frames);
	for (int i = 0; i < ACE_LM_VISITS; ++i) {
		if (i == 8 && ace_mat(anchor, x, &lm->projection, frames, NULL, &w->mat)) return -1;
		if (i == 8 || i == 16) {
			#pragma omp parallel for schedule(static) if(frames > 1)
			for (int t = 0; t < frames; ++t) {
				float *row = x+(size_t)t*ACE_HIDDEN;
				float *write = anchor+(size_t)t*ACE_HIDDEN;
				uint64_t seed = 0x9e3779b97f4a7c15ULL * (uint64_t)(start+t+1) ^ 42;
				for (int d = 0; d < ACE_HIDDEN; ++d) {
					if (i == 8) {
						write[d] *= lm->scale[d];
						row[d] = ace_normal(&seed)*0.0220970869f;
					}
					row[d] *= lm->decay[d];
				}
				float coef = cats_dot_f32(row, write, ACE_HIDDEN) /
					(cats_dot_f32(write, write, ACE_HIDDEN)+1e-6f);
				for (int d = 0; d < ACE_HIDDEN; ++d) row[d] += (1.0f-coef)*write[d];
			}
		}
		int layer = i < 16 ? i : i-8;
		if (ace_tower_layer(w, &lm->tower, layer, x, frames, start, lm->capacity,
		    &lm->cache[i], 0)) return -1;
	}
	float *last = x+(size_t)(frames-1)*ACE_HIDDEN;
	cats_rmsnorm_offset(last, last, lm->tower.norm, 0, ACE_HIDDEN, 1e-6f);
	return 0;
}

static int ace_special(const cats_bpe *bpe, const char *text)
{
	for (int i = 0; i < bpe->nsp; ++i) {
		int id = bpe->sp[i];
		if (strlen(text) == bpe->tlen[id] && !memcmp(text, bpe->tok[id], bpe->tlen[id]))
			return id;
	}
	return -1;
}

typedef struct { char bpm[16], meter[16], key[40], caption[512]; } ace_plan;

static void ace_plan_field(char *out, size_t capacity, const char *plan, const char *key, int fold)
{
	size_t key_length = strlen(key);
	for (const char *line = plan; *line;) {
		const char *end = strchr(line, '\n');
		if (!end) end = line+strlen(line);
		if ((size_t)(end-line) > key_length && !strncmp(line, key, key_length) && line[key_length] == ':') {
			const char *value = line+key_length+1;
			while (value < end && (*value == ' ' || *value == '\t')) ++value;
			while (end > value && (end[-1] == ' ' || end[-1] == '\r')) --end;
			if (end-value >= 2 && (*value == '\'' || *value == '"') && end[-1] == *value) { ++value; --end; }
			size_t count = (size_t)(end-value);
			size_t used = 0;
			if (count && count < capacity && *value != '>' && *value != '|') {
				memcpy(out, value, count);
				used = count;
			}
			if (fold) {
				const char *next = strchr(line, '\n');
				while (next && (next[1] == ' ' || next[1] == '\t')) {
					const char *part = next+1;
					while (*part == ' ' || *part == '\t') ++part;
					next = strchr(part, '\n');
					const char *stop = next ? next : part+strlen(part);
					while (stop > part && (stop[-1] == ' ' || stop[-1] == '\r')) --stop;
					size_t bytes = (size_t)(stop-part);
					if (!bytes || used+bytes+1 >= capacity) break;
					if (used) out[used++] = ' ';
					memcpy(out+used, part, bytes);
					used += bytes;
				}
			}
			if (used) out[used] = 0;
			return;
		}
		line = *end ? end+1 : end;
	}
}

static void ace_lm_reset(ace_lm *lm)
{
	for (int i = 0; i < ACE_LM_VISITS; ++i) {
		ace_cache *c = &lm->cache[i];
		if (c->state) memset(c->state, 0, ACE_DH*ACE_DELTA*ACE_DELTA*sizeof(float));
		if (c->filter) memset(c->filter, 0, ACE_QKV*(ACE_TAPS-1)*sizeof(float));
	}
}

static int ace_make_plan(ace_lm *lm, ace_tower_work *work, const cats_bpe *tok,
	float *x, float *anchor, const int *ids, int n, int music_first, uint64_t seed, ace_plan *plan)
{
	enum { MAX_PLAN_TOKENS = 640 };
	int close = ace_special(tok, "</think>");
	if (close < 0 || close >= music_first || n+MAX_PLAN_TOKENS > lm->capacity) return 0;
	ace_matrix head = lm->embed;
	cats_st_tensor view = *head.weight;
	head.rows = music_first;
	view.shape[0] = music_first;
	if (!head.packed) view.end = view.begin+cats_st_bytes(view.dtype, (int64_t)music_first*ACE_HIDDEN);
	head.weight = &view;
	float *logits = cats_malloc((size_t)music_first*sizeof(float));
	if (!logits) return -1;
	char text[2048] = {0};
	size_t used = 0;
	int rc = -1;
	if (ace_lm_forward(lm, work, x, anchor, ids, n, 0)) goto done;
	const float *hidden = x+(size_t)(n-1)*ACE_HIDDEN;
	for (int i = 0; i < MAX_PLAN_TOKENS; ++i) {
		if (ace_mat(logits, hidden, &head, 1, NULL, &work->mat)) goto done;
		for (int j = 0; j < music_first; ++j)
			if (j >= tok->n || (j != close && tok->special[j])) logits[j] = -INFINITY;
		int id = cats_sample_logits(logits, music_first, 1.0f, 30, 0.9f, 0, &seed);
		if (id == close) break;
		size_t count = cats_bpe_piece(tok, id, 0, text+used, sizeof(text)-used);
		if (!count || used+count+1 >= sizeof(text)) break;
		used += count;
		if (i+1 < MAX_PLAN_TOKENS && ace_lm_forward(lm, work, x, anchor, &id, 1, n+i)) goto done;
		hidden = x;
	}
	if (getenv("ACE_DEBUG")) fprintf(stderr, "---plan---\n%s\n---(%d tokens)---\n", text, MAX_PLAN_TOKENS);
	ace_plan_field(plan->bpm, sizeof(plan->bpm), text, "bpm", 0);
	ace_plan_field(plan->meter, sizeof(plan->meter), text, "timesignature", 0);
	ace_plan_field(plan->key, sizeof(plan->key), text, "keyscale", 0);
	ace_plan_field(plan->caption, sizeof(plan->caption), text, "caption", 1);
	rc = 0;
done:
	cats_free(logits);
	ace_lm_reset(lm);
	return rc;
}

static int ace_music_tokens(const char *dir, const char *description, const char *lyrics,
	const char *language, double seconds, uint64_t seed, int *out, int limit, int exact, ace_plan *plan)
{
	const char *chat =
		"<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:"
		"<|im_end|>\n<|im_start|>user\n# Caption\n%s\n\n# Lyric\n%s\n\n\n"
		"# Reference\nnone\nuse_abc: false<|im_end|>\n<|im_start|>assistant\n<think>\n";
	char path[4096], prompt[12288];
	int ids[ACE_LM_PREFIX];
	ace_tokenizer tok = {0};
	ace_lm *lm = cats_calloc(1, sizeof(*lm));
	ace_tower_work work = {0};
	float *x = NULL, *anchor = NULL, *scores = NULL;
	int result = -1;
	int length = snprintf(prompt, sizeof(prompt), chat, description, *lyrics ? lyrics : "[Instrumental]");
	if (length < 0 || length >= (int)sizeof(prompt)) {
		fprintf(stderr, "ace-music: input is too long\n");
		goto done;
	}
	if (!lm || ace_path(path, sizeof(path), dir, "tokenizer.json") || ace_tokenizer_open(&tok, path))
		goto done;
	int first = ace_special(&tok.bpe, "<|00000|>");
	int last = ace_special(&tok.bpe, "<|32767|>");
	int end = ace_special(&tok.bpe, "<|im_end|>");
	int eos = ace_special(&tok.bpe, "<|endoftext|>");
	int n = cats_bpe_encode(&tok.bpe, prompt, 1, ids, ACE_LM_PREFIX);
	if (first < 0 || last-first != ACE_MUSIC_VOCAB-1 || end < 0 || eos < 0 || n < 1 || n > ACE_LM_PREFIX) {
		fprintf(stderr, "ace-music: unsupported tokenizer or prompt exceeds %d tokens\n", ACE_LM_PREFIX);
		goto done;
	}
	int prefill = ACE_LM_PREFIX;
	if (ace_lm_open(lm, dir, prefill + limit) || last >= lm->embed.rows ||
	    end >= lm->embed.rows || eos >= lm->embed.rows || ace_work_open(&work, prefill)) goto done;
	x = cats_malloc((size_t)prefill*ACE_HIDDEN*sizeof(float));
	anchor = cats_malloc((size_t)prefill*ACE_HIDDEN*sizeof(float));
	scores = cats_malloc((ACE_MUSIC_VOCAB+2)*sizeof(float));
	if (!x || !anchor || !scores) goto done;

	fprintf(stderr, "Language model: planning the song%s\n", *lyrics ? "" : " (instrumental)");
	if (ace_make_plan(lm, &work, &tok.bpe, x, anchor, ids, n, first, seed, plan)) goto done;
	size_t room = sizeof(prompt)-(size_t)length;
	int added = snprintf(prompt+length, room,
		"bpm: %s\ncaption: %s\nduration: %.15g\nkeyscale: %s\nlanguage: %s\ntimesignature: %s\n</think>\n\n",
		plan->bpm, plan->caption[0] ? plan->caption : description, seconds, plan->key, *lyrics ? language : "zxx", plan->meter);
	if (added < 0 || (size_t)added >= room) goto done;
	n = cats_bpe_encode(&tok.bpe, prompt, 1, ids, ACE_LM_PREFIX);
	if (n < 1 || n > prefill) {
		fprintf(stderr, "ace-music: planned prompt exceeds %d tokens\n", prefill);
		goto done;
	}
	fprintf(stderr, "Plan: BPM %s, meter %s, key %s\n", plan->bpm, plan->meter, plan->key);
	fprintf(stderr, "Language model: %d prompt tokens, up to %d music tokens\n", n, limit);
	if (ace_lm_forward(lm, &work, x, anchor, ids, n, 0)) goto done;
	const float *hidden = x + (size_t)(n-1)*ACE_HIDDEN;
	ace_matrix music = lm->embed;
	cats_st_tensor rows = *music.weight;
	if (music.packed) {
		size_t off = (size_t)first*ACE_HIDDEN;
		music.packed += off/2;
		music.scales += off/32;
		music.biases += off/32;
	} else {
		rows.begin += cats_st_bytes(rows.dtype, (int64_t)first*ACE_HIDDEN);
		rows.shape[0] = ACE_MUSIC_VOCAB;
		rows.end = rows.begin + cats_st_bytes(rows.dtype, (int64_t)ACE_MUSIC_VOCAB*ACE_HIDDEN);
		music.weight = &rows;
	}
	music.rows = ACE_MUSIC_VOCAB;
	float stop[2][ACE_HIDDEN];
	if (ace_embed(&lm->embed, stop[0], end) || ace_embed(&lm->embed, stop[1], eos)) goto done;
	int count = 0;
	for (; count < limit; ++count) {
		if (ace_mat(scores, hidden, &music, 1, NULL, &work.mat)) goto done;
		for (int j = 0; j < 2; ++j)
			scores[ACE_MUSIC_VOCAB+j] = !exact && count >= 2 ? cats_dot_f32(hidden, stop[j], ACE_HIDDEN) : -INFINITY;
		for (int j = count > 50 ? count-50 : 0; j < count; ++j) {
			float *score = scores+out[j];
			*score = *score < 0 ? *score*1.2f : *score/1.2f;
		}
		int token = cats_sample_logits(scores, ACE_MUSIC_VOCAB+2, 1.0f, 100, 0.95f, 0, &seed);
		if (token >= ACE_MUSIC_VOCAB) break;
		out[count] = token;
		if ((count+1) % 25 == 0) fprintf(stderr, "  Music tokens: %d/%d\n", count+1, limit);
		if (count+1 < limit) {
			int id = token+first;
			if (ace_lm_forward(lm, &work, x, anchor, &id, 1, n+count)) goto done;
			hidden = x;
		}
	}
	if (count >= 2) result = count;

done:
	free(x);
	free(anchor);
	free(scores);
	ace_work_close(&work);
	if (lm) ace_lm_close(lm);
	cats_free(lm);
	ace_tokenizer_close(&tok);
	return result;
}

#endif
