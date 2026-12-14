#ifndef ACE_DIT_H
#define ACE_DIT_H

enum { ACE_TEXT_WIDTH = 1024, ACE_TEXT_FF = 3584, ACE_TIME_INPUT = 256,
	ACE_CODE_WIDTH = 512, ACE_DIT_FRAMES = 768, ACE_DIT_CONTEXT = 256,
	ACE_DIT_REDO = 16 };

typedef struct {
	ace_tower tower;
	ace_matrix embed, project;
	float bias[ACE_HIDDEN];
} ace_dit_encoder;

typedef struct {
	cats_st weights;
	ace_dit_encoder prompt, lyrics;
	ace_tower tower;
	ace_matrix target, source, music, codes, time_mark, mask, in, time0, time2, out, flow;
	float target_bias[ACE_HIDDEN], source_bias[ACE_HIDDEN], in_bias[ACE_HIDDEN];
	float time0_bias[ACE_HIDDEN], time2_bias[ACE_HIDDEN], out_bias[ACE_HIDDEN];
	float flow_bias[ACE_LATENT_CHANNELS], vocal[ACE_HIDDEN];
	float *out_transposed;
	const cats_st_tensor *silence;
} ace_dit;

static int ace_dit_encoder_open(ace_dit_encoder *e, const cats_st *weights,
	const char *prefix, const char *project)
{
	char base[96], norm[96], name[96], bias[96];
	snprintf(base, sizeof(base), "%s.transformer", prefix);
	snprintf(norm, sizeof(norm), "%s.norm.weight", prefix);
	snprintf(name, sizeof(name), "%s.embed_tokens", prefix);
	snprintf(bias, sizeof(bias), "%s.bias", project);
	return ace_tower_open(&e->tower, weights, base, norm, ACE_TEXT_WIDTH, ACE_TEXT_FF, 1) ||
		ace_matrix_rows(&e->embed, weights, name, ACE_TEXT_WIDTH) ||
		ace_matrix_open(&e->project, weights, project, ACE_HIDDEN, ACE_TEXT_WIDTH) ||
		ace_vector(weights, bias, e->bias, ACE_HIDDEN) ? -1 : 0;
}

static void ace_dit_close(ace_dit *m)
{
	ace_tower_close(&m->tower);
	cats_st_close(&m->weights);
	cats_free(m->out_transposed);
}

static int ace_dit_open(ace_dit *m, const char *dir)
{
	char path[4096];
	if (ace_path(path, sizeof(path), dir, "weights.safetensors") || cats_st_open(&m->weights, path)) {
		fprintf(stderr, "ace-music: cannot read DiT weights in %s\n", dir);
		return -1;
	}
	const cats_st *w = &m->weights;
	if (ace_dit_encoder_open(&m->prompt, w, "prompt_encoder", "model.prompt_proj") ||
	    ace_dit_encoder_open(&m->lyrics, w, "lyrics_encoder", "model.lyric_proj") ||
	    ace_tower_open(&m->tower, w, "model.transformer", "model.final_norm.weight", ACE_HIDDEN, ACE_FF, 1))
		return -1;
#define ACE_DIT_PROJ(field, stem, rows, cols) do { \
	if (ace_matrix_open(&m->field, w, stem, rows, cols) || \
	    ace_vector(w, stem ".bias", m->field##_bias, rows)) return -1; \
	} while (0)
	ACE_DIT_PROJ(target, "model.target_proj", ACE_HIDDEN, ACE_LATENT_CHANNELS);
	ACE_DIT_PROJ(source, "model.src_proj", ACE_HIDDEN, ACE_LATENT_CHANNELS);
	ACE_DIT_PROJ(in, "model.proj_in", ACE_HIDDEN, 4*ACE_HIDDEN);
	ACE_DIT_PROJ(time0, "model.t_embed.mlp.0", ACE_HIDDEN, ACE_TIME_INPUT);
	ACE_DIT_PROJ(time2, "model.t_embed.mlp.2", ACE_HIDDEN, ACE_HIDDEN);
	ACE_DIT_PROJ(out, "model.proj_out", ACE_HIDDEN, ACE_HIDDEN);
	ACE_DIT_PROJ(flow, "model.flow_head", ACE_LATENT_CHANNELS, ACE_HIDDEN);
#undef ACE_DIT_PROJ
	if (ace_matrix_open(&m->music, w, "model.embeddings.ace_music_token_proj", ACE_HIDDEN, ACE_CODE_WIDTH) ||
	    ace_matrix_open(&m->codes, w, "model.embeddings.ace_music_token_embed", ACE_MUSIC_VOCAB, ACE_CODE_WIDTH) ||
	    ace_matrix_open(&m->mask, w, "model.embeddings.mask_embed", 2, ACE_HIDDEN) ||
	    ace_matrix_rows(&m->time_mark, w, "model.embeddings.time_embed", ACE_HIDDEN) ||
	    ace_vector(w, "model.vocal_ref_encoder.null_token", m->vocal, ACE_HIDDEN)) return -1;

	m->silence = cats_st_find(w, "silence_latents");
	if (!m->silence || m->silence->ndim != 3 || m->silence->shape[0] != 1 ||
	    m->silence->shape[1] < ACE_DIT_FRAMES || m->silence->shape[2] != ACE_LATENT_CHANNELS ||
	    m->silence->dtype != CATS_ST_F32 ||
	    m->silence->end - m->silence->begin != cats_st_bytes(CATS_ST_F32,
		m->silence->shape[1]*ACE_LATENT_CHANNELS)) {
		fprintf(stderr, "ace-music: incompatible silence latents\n");
		return -1;
	}

	// The output is a transposed 1x1 convolution in the released checkpoint.
	float *original = cats_malloc((size_t)ACE_HIDDEN*ACE_HIDDEN*sizeof(float));
	m->out_transposed = cats_malloc((size_t)ACE_HIDDEN*ACE_HIDDEN*sizeof(float));
	if (!original || !m->out_transposed || cats_st_read_f32(w, m->out.weight, original)) {
		cats_free(original);
		return -1;
	}
	for (int i = 0; i < ACE_HIDDEN; ++i)
		for (int j = 0; j < ACE_HIDDEN; ++j)
			m->out_transposed[(size_t)i*ACE_HIDDEN+j] = original[(size_t)j*ACE_HIDDEN+i];
	cats_free(original);
	return 0;
}

static float *ace_encode_condition(const ace_tokenizer *tok, const ace_dit_encoder *e,
	const char *text, int limit, int *frames)
{
	int ids[2048];
	int n = cats_bpe_encode(&tok->bpe, text, 1, ids, limit);
	if (n <= 0 || n > limit) {
		fprintf(stderr, "ace-music: DiT condition exceeds %d text tokens\n", limit);
		return NULL;
	}
	float *embedding = cats_malloc((size_t)n*ACE_TEXT_WIDTH*sizeof(float));
	float *result = cats_malloc((size_t)n*ACE_HIDDEN*sizeof(float));
	ace_tower_work w = {0};
	if (!embedding || !result || ace_work_open(&w, n)) goto fail;
	for (int i = 0; i < n; ++i)
		if (ace_embed(&e->embed, embedding + (size_t)i*ACE_TEXT_WIDTH, ids[i])) goto fail;
	if (ace_tower_run(&w, &e->tower, embedding, n, 0) ||
	    ace_mat(result, embedding, &e->project, n, e->bias, &w.mat)) goto fail;
	*frames = n;
	cats_free(embedding);
	ace_work_close(&w);
	return result;
fail:
	cats_free(result);
	cats_free(embedding);
	ace_work_close(&w);
	return NULL;
}

typedef struct {
	ace_tower_work tower;
	float *seq, *patch, *music, *target;
	int prefix, frames;
} ace_dit_work;

static int ace_velocity(ace_dit_work *w, const ace_dit *m, const float *value, float time, float *velocity)
{
	int n = w->frames, h = ACE_HIDDEN;
	float wave[ACE_TIME_INPUT], time_hidden[ACE_HIDDEN];
	for (int i = 0; i < ACE_TIME_INPUT/2; ++i) {
		float angle = time*powf(10000.0f, -2.0f*i/ACE_TIME_INPUT);
		wave[i] = cosf(angle);
		wave[i+ACE_TIME_INPUT/2] = sinf(angle);
	}
	ace_mat_work *mat = &w->tower.mat;
	if (ace_mat(time_hidden, wave, &m->time0, 1, m->time0_bias, mat)) return -1;
	for (int i = 0; i < h; ++i) time_hidden[i] = cats_silu(time_hidden[i]);
	if (ace_mat(w->seq + (size_t)(w->prefix-1)*h, time_hidden, &m->time2, 1, m->time2_bias, mat) ||
	    ace_mat(w->target, value, &m->target, n, m->target_bias, mat)) return -1;
	for (int i = 0; i < n; ++i)
		memcpy(w->patch + (size_t)i*4*h, w->target + (size_t)i*h, (size_t)h*sizeof(float));
	float *audio = w->seq + (size_t)w->prefix*h;
	if (ace_mat(audio, w->patch, &m->in, n, m->in_bias, mat)) return -1;
	for (size_t i = 0; i < (size_t)n*h; ++i) audio[i] += w->music[i];
	w->tower.audio_start = w->prefix;
	if (ace_tower_run(&w->tower, &m->tower, w->seq, w->prefix+n, 1)) return -1;
	cats_gemm_nt(w->target, audio, m->out_transposed, n, h, h, m->out_bias);
	return ace_mat(velocity, w->target, &m->flow, n, m->flow_bias, mat);
}

// Denoise one window. The output buffer already contains the previous latents
// for the overlap. Keep its leading context fixed and blend its editable tail.
static int ace_diffuse_window(const ace_dit *m, const float *static_prefix, int prefix,
	const int *codes, const float *noise, int frames, int overlap, int steps, float *output)
{
	int n = frames + frames%2, h = ACE_HIDDEN;
	int redo = overlap < ACE_DIT_REDO ? overlap : ACE_DIT_REDO;
	size_t fixed = (size_t)(overlap-redo)*ACE_LATENT_CHANNELS;
	size_t active = (size_t)frames*ACE_LATENT_CHANNELS;
	size_t scalars = (size_t)n*ACE_LATENT_CHANNELS;
	size_t prefix_size = (size_t)(prefix-1)*h*sizeof(float);
	ace_dit_work w = {.prefix = prefix, .frames = n};
	float *code_rows = NULL, *source_rows = NULL;
	float *value = NULL, *velocity = NULL, *history1 = NULL, *history2 = NULL, *initial = NULL;
	int rc = -1;
	if (ace_work_open(&w.tower, prefix+n)) goto done;
	w.seq = cats_malloc((size_t)(prefix+n)*h*sizeof(float));
	w.patch = cats_malloc((size_t)n*4*h*sizeof(float));
	w.music = cats_malloc((size_t)n*h*sizeof(float));
	w.target = cats_malloc((size_t)n*h*sizeof(float));
	code_rows = cats_malloc((size_t)n*ACE_CODE_WIDTH*sizeof(float));
	source_rows = cats_malloc(scalars*sizeof(float));
	value = cats_malloc(scalars*sizeof(float));
	velocity = cats_malloc(scalars*sizeof(float));
	history1 = cats_malloc(scalars*sizeof(float));
	history2 = cats_malloc(scalars*sizeof(float));
	initial = cats_malloc(scalars*sizeof(float));
	if (!w.seq || !w.patch || !w.music || !w.target || !code_rows || !source_rows ||
	    !value || !velocity || !history1 || !history2 || !initial) goto done;
	memcpy(source_rows, cats_st_raw(&m->weights, m->silence), scalars*sizeof(float));
	for (int i = 0; i < n; ++i) {
		int mark = i%5 ? 0 : i/5+1;
		if (mark >= m->time_mark.rows) mark = m->time_mark.rows-1;
		float *row = w.patch + (size_t)i*4*h;
		if (ace_embed(&m->codes, code_rows+(size_t)i*ACE_CODE_WIDTH, codes[i < frames ? i : frames-1]) ||
		    ace_embed(&m->mask, row+2*h, i < frames) || ace_embed(&m->time_mark, row+3*h, mark))
			goto done;
	}
	if (ace_mat(w.music, code_rows, &m->music, n, NULL, &w.tower.mat) ||
	    ace_mat(w.target, source_rows, &m->source, n, m->source_bias, &w.tower.mat)) goto done;
	for (int i = 0; i < n; ++i)
		memcpy(w.patch + ((size_t)i*4+1)*h, w.target+(size_t)i*h, (size_t)h*sizeof(float));
	memcpy(value, noise, active*sizeof(float));
	if (n != frames)
		memcpy(value+active, source_rows+active, ACE_LATENT_CHANNELS*sizeof(float));

	// Adams-Bashforth with a midpoint start. Locked rows follow their
	// reference-to-noise trajectory and the padded row remains silence.
	float dt = 1.0f/steps;
	for (int i = 0; i < steps; ++i) {
		float time = 1.0f - (float)i/steps;
		for (size_t j = 0; j < fixed; ++j) value[j] = (1-time)*output[j] + time*noise[j];
		fprintf(stderr, "  DiT step %d/%d\n", i+1, steps);
		memcpy(w.seq, static_prefix, prefix_size);
		if (ace_velocity(&w, m, value, time, velocity)) goto done;
		if (i == 0 && steps > 1) {
			memcpy(initial, value, scalars*sizeof(float));
			for (size_t j = fixed; j < active; ++j) value[j] -= 0.5f*dt*velocity[j];
			float mid = time-0.5f*dt;
			for (size_t j = 0; j < fixed; ++j) value[j] = (1-mid)*output[j] + mid*noise[j];
			memcpy(w.seq, static_prefix, prefix_size);
			if (ace_velocity(&w, m, value, mid, history1)) goto done;
			for (size_t j = fixed; j < active; ++j) value[j] = initial[j]-dt*history1[j];
		} else {
			for (size_t j = fixed; j < active; ++j) {
				float f = velocity[j];
				if (i == 1) f = 1.5f*f-0.5f*history1[j];
				if (i >= 2) f = (23*f-16*history1[j]+5*history2[j])/12;
				value[j] -= dt*f;
			}
		}
		float *oldest = history2;
		history2 = history1;
		history1 = velocity;
		velocity = oldest;
	}
	for (size_t j = fixed; j < active; ++j) if (!isfinite(value[j])) {
		fprintf(stderr, "ace-music: non-finite DiT output\n");
		goto done;
	}
	for (int i = 0; i < redo; ++i) {
		float blend = redo > 1 ? (float)i/(redo-1) : 0;
		size_t base = fixed+(size_t)i*ACE_LATENT_CHANNELS;
		for (int j = 0; j < ACE_LATENT_CHANNELS; ++j)
			output[base+j] = (1-blend)*output[base+j] + blend*value[base+j];
	}
	size_t overlap_values = (size_t)overlap*ACE_LATENT_CHANNELS;
	memcpy(output+overlap_values, value+overlap_values, (active-overlap_values)*sizeof(float));
	rc = 0;

done:
	cats_free(w.seq);
	cats_free(w.patch);
	cats_free(w.music);
	cats_free(w.target);
	ace_work_close(&w.tower);
	cats_free(code_rows);
	cats_free(source_rows);
	cats_free(value);
	cats_free(velocity);
	cats_free(history1);
	cats_free(history2);
	cats_free(initial);
	return rc;
}


// The DiT sees one window (at most ACE_DIT_FRAMES frames) at a time. Giving every window the whole lyric makes each of
// them sing the entire text in 30 seconds, so a window gets only the lines that fall into its share of the song
// (lines are spread evenly over the duration), preceded by the section tag in force at that point.
static void ace_window_lyrics(char *out, size_t cap, const char *lyrics, int start, int count, int frames)
{
	const char *line[512];
	size_t length[512];
	int n = 0;
	for (const char *p = lyrics; *p && n < 512;) {
		const char *end = strchr(p, '\n');
		if (!end) end = p+strlen(p);
		const char *a = p, *b = end;
		while (a < b && (*a == ' ' || *a == '\t' || *a == '\r')) ++a;
		while (b > a && (b[-1] == ' ' || b[-1] == '\t' || b[-1] == '\r')) --b;
		if (b > a) { line[n] = a; length[n] = (size_t)(b-a); ++n; }
		p = *end ? end+1 : end;
	}
	int body = 0;
	for (int i = 0; i < n; ++i) if (*line[i] != '[') ++body;
	out[0] = 0;
	if (!body) { snprintf(out, cap, "%s", lyrics); return; }
	// lines carrying words, in order; a window takes those whose midpoint lies inside it (with a small margin)
	double lo = (double)start/frames-0.02, hi = (double)(start+count)/frames+0.02;
	int seen = 0, tag = -1;
	size_t used = 0;
	for (int i = 0; i < n; ++i) {
		if (*line[i] == '[') { tag = i; continue; }
		double middle = (seen+0.5)/body;
		++seen;
		if (middle < lo || middle > hi) continue;
		if (tag >= 0 && (!used || tag > 0) && tag != -2) {
			if (used+length[tag]+2 < cap) { memcpy(out+used, line[tag], length[tag]); used += length[tag]; out[used++] = '\n'; }
			tag = -2;
		}
		if (used+length[i]+2 >= cap) break;
		memcpy(out+used, line[i], length[i]);
		used += length[i];
		out[used++] = '\n';
	}
	out[used] = 0;
}

static float *ace_diffuse(const char *dir, const char *description, const char *lyrics,
	const char *language, double seconds, uint64_t seed, const int *codes, int frames, int steps,
	const ace_plan *plan)
{
	if (frames < 2 || frames > ACE_MAX_MUSIC_SECONDS*ACE_MUSIC_RATE) return NULL;
	char path[4096], prompt_text[8192], lyric_text[8192];
	int pn = 0, ln = 0;
	int length = snprintf(prompt_text, sizeof(prompt_text),
		"# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n"
		"# Caption\n%s\n\n# Metas\n- bpm: %s\n- timesignature: %s\n"
		"- keyscale: %s\n- duration: %.0f seconds\n<|endoftext|>\n",
		description, plan->bpm, plan->meter, plan->key, ceil(seconds));
	int lyric_length = snprintf(lyric_text, sizeof(lyric_text),
		"# Languages\n%s\n\n# Lyric\n%s<|endoftext|>\n", *lyrics ? language : "zxx", *lyrics ? lyrics : "[Instrumental]");
	if (length < 0 || length >= (int)sizeof(prompt_text) ||
	    lyric_length < 0 || lyric_length >= (int)sizeof(lyric_text)) return NULL;
	ace_dit *m = cats_calloc(1, sizeof(*m));
	ace_tokenizer tok = {0};
	float *prompt = NULL, *lyric = NULL, *static_prefix = NULL;
	float *noise = NULL, *latents = NULL, *result = NULL;
	if (!m || ace_dit_open(m, dir) || ace_path(path, sizeof(path), dir, "tokenizer/tokenizer.json") ||
	    ace_tokenizer_open(&tok, path)) goto done;
	fprintf(stderr, "DiT: encoding caption and lyrics\n");
	prompt = ace_encode_condition(&tok, &m->prompt, prompt_text, 512, &pn);
	lyric = ace_encode_condition(&tok, &m->lyrics, lyric_text, 2048, &ln);
	if (!prompt || !lyric) goto done;
	int prefix = pn+ln+2;
	size_t scalars = (size_t)frames*ACE_LATENT_CHANNELS;
	static_prefix = cats_malloc((size_t)(prefix-1)*ACE_HIDDEN*sizeof(float));
	noise = cats_malloc(scalars*sizeof(float));
	latents = cats_malloc(scalars*sizeof(float));
	if (!static_prefix || !noise || !latents) goto done;
	memcpy(static_prefix, prompt, (size_t)pn*ACE_HIDDEN*sizeof(float));
	memcpy(static_prefix + (size_t)pn*ACE_HIDDEN, lyric, (size_t)ln*ACE_HIDDEN*sizeof(float));
	memcpy(static_prefix + (size_t)(pn+ln)*ACE_HIDDEN, m->vocal, sizeof(m->vocal));
	for (size_t i = 0; i < scalars; ++i) noise[i] = ace_normal(&seed);

	int window = ACE_DIT_FRAMES, context = ACE_DIT_CONTEXT;
	if (getenv("ACE_DIT_WINDOW")) window = atoi(getenv("ACE_DIT_WINDOW"));
	if (getenv("ACE_DIT_OVERLAP")) context = atoi(getenv("ACE_DIT_OVERLAP"));
	if (window < 8 || window > ACE_DIT_FRAMES || context < 0 || context >= window) goto done;
	for (int end = 0; end < frames;) {
		int overlap = end ? context : 0;
		int start = end-overlap;
		int n = frames-start;
		if (n > window) n = window;
		fprintf(stderr, "DiT window: latent frames %d–%d / %d\n", start+1, start+n, frames);
		size_t offset = (size_t)start*ACE_LATENT_CHANNELS;
		int window_prefix = prefix;
		if (*lyrics && frames > window) {
			char part[4096], text[8192];
			ace_window_lyrics(part, sizeof(part), lyrics, start, n, frames);
			if (snprintf(text, sizeof(text), "# Languages\n%s\n\n# Lyric\n%s<|endoftext|>\n", language,
			    part[0] ? part : "[Instrumental]") >= (int)sizeof(text)) goto done;
			int wn = 0;
			float *wl = ace_encode_condition(&tok, &m->lyrics, text, 2048, &wn);
			if (!wl) goto done;
			cats_free(static_prefix);
			static_prefix = cats_malloc((size_t)(pn+wn+1)*ACE_HIDDEN*sizeof(float));
			if (!static_prefix) { cats_free(wl); goto done; }
			memcpy(static_prefix, prompt, (size_t)pn*ACE_HIDDEN*sizeof(float));
			memcpy(static_prefix+(size_t)pn*ACE_HIDDEN, wl, (size_t)wn*ACE_HIDDEN*sizeof(float));
			memcpy(static_prefix+(size_t)(pn+wn)*ACE_HIDDEN, m->vocal, sizeof(m->vocal));
			cats_free(wl);
			window_prefix = pn+wn+2;
			fprintf(stderr, "  lyrics for this window:\n%s", part);
		}
		if (ace_diffuse_window(m, static_prefix, window_prefix, codes+start, noise+offset,
		    n, overlap, steps, latents+offset)) goto done;
		end = start+n;
	}
	result = latents;
	latents = NULL;

done:
	cats_free(prompt);
	cats_free(lyric);
	cats_free(static_prefix);
	cats_free(noise);
	cats_free(latents);
	ace_tokenizer_close(&tok);
	if (m) ace_dit_close(m);
	cats_free(m);
	return result;
}

#endif
