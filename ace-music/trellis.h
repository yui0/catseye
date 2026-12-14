#ifndef ACE_TRELLIS_H
#define ACE_TRELLIS_H

enum { ACE_TRELLIS_LEVELS = 9, ACE_TRELLIS_GRID = 9*9*9*9,
	ACE_TRELLIS_BITS = 8, ACE_TRELLIS_STATES = 1 << ACE_TRELLIS_BITS };

typedef struct {
	float (*vectors)[4];
	uint8_t *suffix;
} ace_trellis;

static void ace_trellis_close(ace_trellis *encoder)
{
	cats_free(encoder->vectors);
	cats_free(encoder->suffix);
}

static float ace_trellis_error(const float *a, const float *b)
{
	float error = 0;
	for (int j=0; j<4; ++j) { float diff = a[j]-b[j]; error += diff*diff; }
	return error;
}

// Precompute the nearest transition for each incoming state and rounded vector.
static int ace_trellis_open(ace_trellis *encoder)
{
	encoder->vectors = cats_malloc(65536*sizeof(*encoder->vectors));
	encoder->suffix = cats_malloc(ACE_TRELLIS_STATES*ACE_TRELLIS_GRID);
	if (!encoder->vectors || !encoder->suffix) return -1;
	for (uint32_t s = 0; s < 65536; ++s) {
		uint32_t a = s*0x9E3779B1u, b = s*0x85EBCA6Bu;
		float *v = encoder->vectors[s];
		v[0] = mj_dense_v4_table[(a>>16)&255];
		v[1] = mj_dense_v4_table[a>>24];
		v[2] = mj_dense_v4_table[(b>>16)&255];
		v[3] = mj_dense_v4_table[b>>24];
	}
	#pragma omp parallel for schedule(static)
	for (int prior = 0; prior < ACE_TRELLIS_STATES; ++prior) {
		for (int grid = 0; grid < ACE_TRELLIS_GRID; ++grid) {
			float rounded[4], best = INFINITY;
			int key = grid, choice = 0;
			for (int j=0; j<4; ++j) {
				rounded[j] = (key % ACE_TRELLIS_LEVELS - 4)*0.75f;
				key /= ACE_TRELLIS_LEVELS;
			}
			for (int symbol = 0; symbol < ACE_TRELLIS_STATES; ++symbol) {
				float error = ace_trellis_error(rounded, encoder->vectors[prior*ACE_TRELLIS_STATES+symbol]);
				if (error < best) { best = error; choice = symbol; }
			}
			encoder->suffix[prior*ACE_TRELLIS_GRID+grid] = (uint8_t)choice;
		}
	}
	return 0;
}

static void ace_trellis_tile(uint8_t *stream, const ace_trellis *encoder, float tile[256], float scale)
{
	// The previous suffix is the high eight bits of the next circular state.
	// A final suffix of zero closes the path at the first state's prefix.
	unsigned prior = 0;
	for (unsigned i = 0; i < 64; ++i) {
		int grid = 0;
		for (int j = 3; j >= 0; --j) {
			float value = tile[4*i+j]/scale;
			float rounded = fminf(8, fmaxf(0, value/0.75f+4.5f));
			grid = grid*ACE_TRELLIS_LEVELS+(int)rounded;
		}
		unsigned selected = i == 63 ? 0 : encoder->suffix[prior*ACE_TRELLIS_GRID+grid];
		// Even steps read the whole word, odd steps straddle two words.
		unsigned index = i ^ 1;
		stream[index] = (uint8_t)prior;
		prior = selected;
	}
}

static uint8_t *ace_trellis_pack(const ace_trellis *encoder, const ace_matrix *matrix)
{
	int rows = matrix->rows, cols = matrix->cols, rb = rows/16, cb = cols/16;
	size_t size = mj_rec_bytes(MJ_DENSE_V4_CODE, rows, cols);
	uint8_t *record = cats_calloc(size, 1);
	double *energy = cats_calloc((size_t)rb+cb, sizeof(double));
	size_t *counts = cats_calloc((size_t)rb+cb, sizeof(size_t));
	if (!record || !energy || !counts) goto fail;
	record[0] = MJ_DENSE_V4_CODE;
	float gain = 1;
	memcpy(record+4, &gain, sizeof(gain));
	uint8_t *gamma = record+8, *su = gamma+MJ_PAD(2*(size_t)(rb+cb),8);
	uint8_t *sv = su+MJ_PAD((size_t)(cols+7)/8,8);
	uint8_t *tiles = sv+MJ_PAD((size_t)(rows+7)/8,8);
	uint64_t seed = UINT64_C(0x3141592653589793);
	for (int i = 0; i < cols/8; ++i) su[i] = (uint8_t)(256*cats_rand01(&seed));
	for (int i = 0; i < rows/8; ++i) sv[i] = (uint8_t)(256*cats_rand01(&seed));
	int failed = 0;
	#pragma omp parallel reduction(|:failed)
	{
		float *row = cats_malloc((size_t)cols*sizeof(float));
		if (!row) failed = 1;
		#pragma omp for schedule(static)
		for (int r = 0; r < rows; ++r) {
			if (!row || ace_embed(matrix, row, r)) { failed = 1; continue; }
			for (int c = 0; c < cb; ++c) {
				double sum = 0;
				for (int j = 0; j < 16; ++j) sum += (double)row[c*16+j]*row[c*16+j];
				int wave = mj_wave(r/16,c,rb,cb);
				#pragma omp atomic update
				energy[wave] += sum;
				#pragma omp atomic update
				counts[wave] += 16;
			}
		}
		cats_free(row);
	}
	if (failed) goto fail;
	for (int i = 0; i < rb+cb; ++i) {
		float rms = counts[i] ? (float)sqrt(energy[i]/counts[i]) : 0;
		if (!isfinite(rms)) goto fail;
		uint16_t value = cats_float_to_half(fmaxf(rms,0x1p-24f));
		memcpy(gamma+2*i,&value,2);
	}
	#pragma omp parallel reduction(|:failed)
	{
		float *group = cats_malloc((size_t)16*cols*sizeof(float));
		if (!group) failed = 1;
		#pragma omp for schedule(static)
		for (int r = 0; r < rb; ++r) {
			if (!group) continue;
			int error = 0;
			for (int i = 0; i < 16; ++i)
				error |= ace_embed(matrix, group+(size_t)i*cols, r*16+i);
			if (error) { failed = 1; continue; }
			for (int c = 0; c < cb; ++c) {
				float tile[256];
				for (int i = 0; i < 16; ++i) {
					for (int j = 0; j < 16; ++j)
						tile[i*16+j] = group[(size_t)i*cols+c*16+j]*mj_sign(su,c*16+j)*mj_sign(sv,r*16+i);
					mj_fwht(tile+i*16,16);
				}
				for (int j = 0; j < 16; ++j) {
					float column[16];
					for (int i = 0; i < 16; ++i) column[i] = tile[i*16+j];
					mj_fwht(column,16);
					for (int i = 0; i < 16; ++i) tile[i*16+j] = column[i]/16;
				}
				float scale = cats_half_to_float(mj_ld16(gamma+2*mj_wave(r,c,rb,cb)));
				uint8_t words[64];
				ace_trellis_tile(words,encoder,tile,scale);
				memcpy(tiles+((size_t)r*cb+c)*sizeof(words),words,sizeof(words));
			}
		}
		cats_free(group);
	}
	if (failed) goto fail;
	cats_free(energy);
	cats_free(counts);
	return record;
fail:
	cats_free(record);
	cats_free(energy);
	cats_free(counts);
	return NULL;
}
#endif
