#ifndef ACE_COMPACT_H
#define ACE_COMPACT_H

static int compact_decoder(const char *input, const char *output, int bits)
{
	cats_st model;
	if (cats_st_open(&model, input) != 0) {
		fprintf(stderr, "ace-music: cannot read decoder weights %s\n", input);
		return 1;
	}
	int rc = 1;
	cats_st_entry *entries = cats_calloc(model.count, sizeof(*entries));
	uint16_t **owned = cats_calloc(model.count, sizeof(*owned));
	uint8_t **free_later = cats_calloc(model.count, sizeof(*free_later));
	if (!entries || !owned || !free_later) goto done;

	const cats_st_tensor *head = cats_st_find(&model, "output_conv.weight");
	const cats_st_tensor *body = cats_st_find(&model, "bottleneck_block.conv2.weight");
	if (!head || !body) {
		fprintf(stderr, "ace-music: expected ACE Music V1 Flash audio decoder weights\n");
		goto done;
	}
	uint64_t bytes = 0;
	for (int i = 0; i < model.count; ++i) {
		const cats_st_tensor *t = &model.tensor[i];
		uint64_t n = 1;
		for (int d = 0; d < t->ndim; ++d) {
			if (t->shape[d] <= 0 || n > (UINT64_MAX / 4) / (uint64_t)t->shape[d]) {
				fprintf(stderr, "ace-music: invalid shape for %s\n", t->name);
				goto done;
			}
			n *= (uint64_t)t->shape[d];
		}
		cats_st_entry *e = &entries[i];
		const uint8_t *raw = cats_st_raw(&model, t);
		int f32 = t->dtype == CATS_ST_F32;
		if ((!f32 && t->dtype != CATS_ST_F16) || t->end - t->begin != n * (f32 ? 4 : 2)) {
			fprintf(stderr, "ace-music: unexpected size or format for %s\n", t->name);
			goto done;
		}
		e->name = t->name;
		e->ndim = t->ndim;
		memcpy(e->shape, t->shape, sizeof(e->shape));
		e->dtype = f32 ? "F32" : "F16";
		e->data = raw;
		e->bytes = t->end - t->begin;
		size_t name_len = strlen(t->name);
		if (f32 && name_len >= 7 && !strcmp(t->name + name_len - 7, ".weight")) {
			uint16_t *half = cats_malloc((size_t)n * sizeof(*half));
			if (!half) goto done;
			owned[i] = half;
			int invalid = 0;
			#pragma omp parallel for schedule(static) reduction(|:invalid) if(n > 65536)
			for (uint64_t j = 0; j < n; ++j) {
				float value;
				memcpy(&value, raw + 4 * j, sizeof(value));
				if (!isfinite(value) || fabsf(value) > 65504.0f) invalid = 1;
				half[j] = cats_float_to_half(value);
			}
			if (invalid) {
				fprintf(stderr, "ace-music: %s contains values outside the F16 range\n", t->name);
				goto done;
			}
			e->dtype = "F16";
			e->data = half;
			e->bytes = n * 2;
		}
		// bits 8 / 4: store the big kernels as Q8_0 / Q4_0 rows of [out, kh * kw * in].
		if (bits < 16 && n >= (1u << 20) && t->ndim >= 2 && name_len >= 7 &&
		    !strcmp(t->name + name_len - 7, ".weight") && (n / (uint64_t)t->shape[0]) % CATS_Q4_0_BLOCK == 0) {
			int rows = (int)t->shape[0], cols = (int)(n / (uint64_t)rows);
			int type = bits == 8 ? CATS_ST_Q8_0 : CATS_ST_Q4_0;
			size_t row_size = cats_st_bytes(type, cols);
			uint8_t *data = cats_malloc((size_t)rows * row_size);
			if (!data) goto done;
			free_later[i] = data;
			int failed = 0;
			#pragma omp parallel reduction(|:failed)
			{
				float *row = cats_malloc((size_t)cols * sizeof(float));
				if (!row) failed = 1;
				#pragma omp for schedule(static)
				for (int r = 0; r < rows; ++r) {
					if (!row) continue;
					for (int j = 0; j < cols; ++j) {
						size_t at = (size_t)r*cols+j;
						if (f32) memcpy(&row[j], raw + 4*at, 4);
						else row[j] = cats_half_to_float(mj_ld16(raw + 2*at));
					}
					if (type == CATS_ST_Q8_0) cats_q8_0w_quantize_row(row, cols, data + (size_t)r*row_size);
					else cats_q4_0_quantize_row(row, cols, data + (size_t)r*row_size, 0);
				}
				cats_free(row);
			}
			if (failed) goto done;
			e->ndim = 2;
			e->shape[0] = rows;
			e->shape[1] = cols;
			e->dtype = bits == 8 ? "Q8_0" : "Q4_0";
			e->data = data;
			e->bytes = (uint64_t)rows * row_size;
		}
		bytes += e->bytes;
	}
	char *temp;
	int fd = temporary_output(output, &temp);
	if (fd < 0) { perror(output); goto done; }
	int error = close(fd) == 0 ? 0 : errno;
	if (!error && cats_st_write(temp, entries, model.count, bits < 16 ? "catseye" : "pt") != 0) error = errno ? errno : EIO;
	if (publish_output(temp, output, error) != 0) { perror(output); goto done; }
	printf("%s (%.1f MB of weights)\n", output, bytes / 1000000.0);
	rc = 0;

done:
	if (owned) for (int i = 0; i < model.count; ++i) cats_free(owned[i]);
	if (free_later) for (int i = 0; i < model.count; ++i) cats_free(free_later[i]);
	cats_free(free_later);
	cats_free(owned);
	cats_free(entries);
	cats_st_close(&model);
	return rc;
}

static const char *ace_weight_dtype(int dtype)
{
	switch (dtype) {
	case CATS_ST_F32: return "F32";
	case CATS_ST_F16: return "F16";
	case CATS_ST_BF16: return "BF16";
	case CATS_ST_Q4_0: return "Q4_0";
	case CATS_ST_Q8_0: return "Q8_0";
	case CATS_ST_MJ: return "MJ";
	default: return NULL;
	}
}

// Keep the patch projections and small control tensors at their released precision.
static int ace_dit_compact_dtype(const cats_st_tensor *t)
{
	if (t->dtype != CATS_ST_BF16 || t->ndim != 2 || t->shape[0] < 128 ||
	    t->shape[1] < 128 || t->shape[1] % CATS_Q4_0_BLOCK ||
	    !strstr(t->name, ".weight")) return t->dtype;
	if (strstr(t->name, "embed_tokens.weight")) return t->dtype;
	if (strstr(t->name, "encoder.") && strstr(t->name, "mlp.down_proj.weight")) return CATS_ST_Q8_0;
	return CATS_ST_Q4_0;
}

static int compact_dit(const char *input, const char *output)
{
	cats_st model;
	if (cats_st_open(&model, input)) {
		fprintf(stderr, "ace-music: cannot read DiT weights %s\n", input);
		return 1;
	}
	int rc = 1;
	cats_st_entry *entries = cats_calloc(model.count, sizeof(*entries));
	uint8_t **owned = cats_calloc(model.count, sizeof(*owned));
	if (!entries || !owned || !cats_st_find(&model, "model.flow_head.weight") ||
	    !cats_st_find(&model, "prompt_encoder.embed_tokens.weight")) goto done;
	uint64_t bytes = 0;
	for (int i = 0; i < model.count; ++i) {
		const cats_st_tensor *t = &model.tensor[i];
		uint64_t count = 1;
		for (int d = 0; d < t->ndim; ++d) {
			if (t->shape[d] <= 0 || t->shape[d] > 1000000 ||
			    count > (uint64_t)INT64_MAX / 4 / (uint64_t)t->shape[d]) goto done;
			count *= (uint64_t)t->shape[d];
		}
		int type = ace_dit_compact_dtype(t);
		if (type == CATS_ST_MJ) {
			fprintf(stderr, "ace-music: use compact-majorana for Majorana weights\n");
			goto done;
		}
		uint64_t size = cats_st_bytes(type, (int64_t)count);
		uint64_t expected = cats_st_bytes(t->dtype, (int64_t)count);
		if (t->dtype < 0 || expected != t->end-t->begin ||
		    size > SIZE_MAX) goto done;
		const char *dtype = ace_weight_dtype(type);
		if (!dtype) goto done;
		cats_st_entry *entry = &entries[i];
		entry->name = t->name;
		entry->ndim = t->ndim;
		memcpy(entry->shape, t->shape, sizeof(entry->shape));
		entry->dtype = dtype;
		entry->data = cats_st_raw(&model, t);
		entry->bytes = size;
		if (type != t->dtype) {
			uint8_t *data = owned[i] = cats_malloc((size_t)size);
			if (!data) goto done;
			int cols = (int)t->shape[1], error = 0;
			size_t row_size = cats_st_bytes(type, cols);
			#pragma omp parallel reduction(|:error)
			{
				float *row = cats_malloc((size_t)cols*sizeof(float));
				if (!row) error = 1;
				#pragma omp for schedule(static)
				for (int64_t r = 0; r < t->shape[0]; ++r) {
					if (!row || cats_st_read_row_f32(&model, t, r, row)) {
						error = 1;
						continue;
					}
					if (type == CATS_ST_Q8_0) cats_q8_0w_quantize_row(row, cols, data+(size_t)r*row_size);
					else cats_q4_0_quantize_row(row, cols, data+(size_t)r*row_size, 0);
				}
				cats_free(row);
			}
			if (error) goto done;
			entry->data = data;
		}
		bytes += size;
	}
	char *temp;
	int fd = temporary_output(output, &temp);
	if (fd < 0) { perror(output); goto done; }
	int error = close(fd) == 0 ? 0 : errno;
	if (!error && cats_st_write(temp, entries, model.count, "catseye") != 0) error = errno ? errno : EIO;
	if (publish_output(temp, output, error) != 0) { perror(output); goto done; }
	printf("%s (%.1f MB of weights)\n", output, bytes / 1000000.0);
	rc = 0;
done:
	if (rc) fprintf(stderr, "ace-music: DiT compaction failed\n");
	if (owned) for (int i = 0; i < model.count; ++i) cats_free(owned[i]);
	cats_free(owned);
	cats_free(entries);
	cats_st_close(&model);
	return rc;
}
// A selector is one or more substrings joined by '&'; a tensor matches when its name contains all of them.
static int ace_name_matches(const char *name, const char *selector)
{
	char part[128];
	for (const char *p = selector; *p;) {
		const char *end = strchr(p, '&');
		size_t n = end ? (size_t)(end-p) : strlen(p);
		if (n >= sizeof(part)) return 0;
		memcpy(part, p, n);
		part[n] = 0;
		if (n && !strstr(name, part)) return 0;
		p += n + (end ? 1 : 0);
	}
	return 1;
}

static int compact_majorana(const char *input, const char *output, int nselect, char **select)
{
	cats_st model;
	if (cats_st_open(&model, input)) {
		fprintf(stderr, "ace-music: cannot read %s\n", input);
		return 1;
	}
	cats_st_entry *entries = cats_calloc(model.count, sizeof(*entries));
	uint8_t **owned = cats_calloc(model.count, sizeof(*owned));
	ace_trellis encoder = {0};
	int rc = 1;
	int dit = cats_st_find(&model, "prompt_encoder.embed_tokens.weight") && cats_st_find(&model, "model.flow_head.weight");
	if (!entries || !owned || !dit || ace_trellis_open(&encoder)) goto done;
	for (int i = 0; i < model.count; ++i) {
		const cats_st_tensor *t = &model.tensor[i];
		cats_st_entry *e = &entries[i];
		int64_t count = 1;
		for (int j = 0; j < t->ndim; ++j) {
			if (t->shape[j] < 1 || t->shape[j] > 1000000 || count > INT32_MAX/t->shape[j]) goto done;
			count *= t->shape[j];
		}
		e->name = t->name;
		e->ndim = t->ndim;
		memcpy(e->shape, t->shape, sizeof(e->shape));
		e->data = cats_st_raw(&model, t);
		e->bytes = t->end - t->begin;
		e->dtype = ace_weight_dtype(t->dtype);
		if (!e->dtype) goto done;
		int selected = t->ndim == 2 && (strstr(t->name, "embed_tokens.weight") ||
				(strstr(t->name, "encoder.") && strstr(t->name, "mlp.down_proj.weight")));
		for (int j = 0; j < nselect && t->ndim == 2 && !selected; ++j)
			selected = strstr(t->name, ".weight") && ace_name_matches(t->name, select[j]);
		if (!selected) {
			if (t->dtype == CATS_ST_MJ) goto done;
			continue;
		}
		int rows = (int)t->shape[0], cols = (int)t->shape[1];
		if (rows % 16 || cols % 16 || cols < 16 || rows < 16 ||
		    mj_rec_bytes(MJ_DENSE_V4_CODE, rows, cols) > (uint64_t)count * 5 / 16) goto done;
		ace_matrix source = {.file = &model, .weight = t, .rows = rows, .cols = cols};
		if (t->dtype == CATS_ST_MJ) {
			const uint8_t *record = e->data;
			if (!e->bytes) goto done;
			if (record[0] == MJ_DENSE_V4_CODE) {
				if (mj_dense_v4_bind(&source.majorana, record, e->bytes, rows, cols)) goto done;
				continue;
			}
			if (mj_fp4_bind(&source.majorana, record, e->bytes, rows, cols)) goto done;
		} else if (e->bytes != cats_st_bytes(t->dtype, count)) goto done;
		fprintf(stderr, "Majorana v4_200: %s (%d x %d)\n", t->name, rows, cols);
		uint8_t *packed = owned[i] = ace_trellis_pack(&encoder, &source);
		if (!packed) goto done;
		e->data = packed;
		e->bytes = mj_rec_bytes(MJ_DENSE_V4_CODE, rows, cols);
		e->dtype = "MJ";
	}
	char *temporary;
	int fd = temporary_output(output, &temporary);
	if (fd < 0) { perror(output); goto done; }
	int error = close(fd) ? errno : 0;
	if (!error && cats_st_write(temporary, entries, model.count, "catseye")) error = errno ? errno : EIO;
	if (publish_output(temporary, output, error)) { perror(output); goto done; }
	printf("%s\n", output);
	rc = 0;
done:
	if (rc) fprintf(stderr, "ace-music: Majorana conversion failed\n");
	if (owned) for (int i = 0; i < model.count; ++i) cats_free(owned[i]);
	cats_free(owned);
	cats_free(entries);
	ace_trellis_close(&encoder);
	cats_st_close(&model);
	return rc;
}
#endif
