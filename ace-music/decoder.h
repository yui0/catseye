#ifndef ACE_DECODER_H
#define ACE_DECODER_H

// Graph and folded tensor names follow the published ACE Music decoder.
#define ACE_LATENT_CHANNELS 128
#define ACE_SAMPLES_PER_LATENT 1920
#define ACE_RATE 48000
#define ACE_FFT 4096
#define ACE_HOP 480
#define ACE_WIDTH 128
#define ACE_CHUNK 128
#define ACE_OVERLAP 32

typedef struct {
	const float *data;
	float *owned;
} ace_weight;

static int ace_load_weight(const cats_st *model, const char *prefix, const char *suffix,
	int ndim, const int *shape, ace_weight *weight)
{
	char name[224];
	int length = snprintf(name, sizeof(name), "%s.%s", prefix, suffix);
	if (length < 0 || (size_t)length >= sizeof(name)) return -1;
	const cats_st_tensor *t = cats_st_find(model, name);
	if (!t) goto invalid;
	size_t n = 1;
	for (int i = 0; i < ndim; ++i) n *= (size_t)shape[i];
	// Large kernels may be stored quantized as a [out, rest] matrix (see compact-decoder).
	int quantized = (t->dtype == CATS_ST_Q8_0 || t->dtype == CATS_ST_Q4_0) && t->ndim == 2 && ndim >= 2 &&
		t->shape[0] == shape[0] && (size_t)t->shape[0]*(size_t)t->shape[1] == n;
	if (!quantized) {
		if (t->ndim != ndim) goto invalid;
		for (int i = 0; i < ndim; ++i) if (t->shape[i] != shape[i]) goto invalid;
	}
	const uint8_t *raw = cats_st_raw(model, t);
	if (t->dtype == CATS_ST_F32 && cats_st_bytes(t->dtype, n) == t->end - t->begin &&
	    (uintptr_t)raw % _Alignof(float) == 0) {
		weight->data = (const float *)raw;
		return 0;
	}
	if (t->dtype != CATS_ST_F16 && t->dtype != CATS_ST_F32 && !quantized) goto invalid;
	weight->owned = cats_malloc(n * sizeof(float));
	if (!weight->owned) return -1;
	if (cats_st_read_f32(model, t, weight->owned) != 0) {
		cats_free(weight->owned);
		weight->owned = NULL;
		goto invalid;
	}
	weight->data = weight->owned;
	return 0;

invalid:
	fprintf(stderr, "ace-music: incompatible or missing decoder tensor %s\n", name);
	return -1;
}

static int ace_snake(const cats_st *model, const char *prefix, float *x,
	size_t n, int channels, int bins)
{
	int width = bins ? bins : channels;
	ace_weight alpha = {0}, inverse_beta = {0};
	int rc = -1;
	if (ace_load_weight(model, prefix, "alpha", 1, &width, &alpha) ||
	    ace_load_weight(model, prefix, "inverse_beta", 1, &width, &inverse_beta))
		goto done;

	#pragma omp parallel for schedule(static) if(n > 16384)
	for (size_t i = 0; i < n; ++i) {
		size_t feature = bins ? (i / (size_t)channels) % (size_t)bins : i % (size_t)channels;
		float wave = sinf(x[i] * alpha.data[feature]);
		x[i] += inverse_beta.data[feature] * wave * wave;
	}
	rc = 0;

done:
	cats_free(alpha.owned);
	cats_free(inverse_beta.owned);
	return rc;
}

static int ace_dense(const cats_st *model, const char *prefix, const float *x,
	float *y, size_t count, int in, int out)
{
	const int shape[] = {out, in};
	ace_weight weight = {0}, bias = {0};
	int rc = -1;
	if (!ace_load_weight(model, prefix, "weight", 2, shape, &weight) &&
	    !ace_load_weight(model, prefix, "bias", 1, &out, &bias)) {
		cats_gemm_nt(y, x, weight.data, count, in, out, bias.data);
		rc = 0;
	}
	cats_free(weight.owned);
	cats_free(bias.owned);
	return rc;
}


// The gather and scatter around each GEMM used to run on one thread and cost as much as the GEMM itself: split them over
// the team (rows are independent, so every thread fills its own slice of the row buffer).
static void ace_im2row_hwc(float *rows, const float *image, size_t height, size_t width, size_t channels,
	size_t output_width, size_t first, size_t count, int kh, int kw, int ph, int pw, int sh, int sw, int transposed)
{
	const size_t stride = (size_t)kh*kw*channels, step = 8;
	#pragma omp parallel for schedule(static) if(count*stride > 65536)
	for (long c = 0; c < (long)count; c += (long)step) {
		size_t n = count-(size_t)c < step ? count-(size_t)c : step;
		cats_im2row_hwc(rows+(size_t)c*stride, image, height, width, channels, output_width,
			first+(size_t)c, n, kh, kw, ph, pw, sh, sw, transposed);
	}
}

static void ace_im2row_phase(float *rows, const float *image, int height, int width, int channels,
	size_t first, size_t count, int taps_h, int taps_w, int offset_y, int offset_x)
{
	const size_t stride = (size_t)taps_h*taps_w*channels, step = 8;
	#pragma omp parallel for schedule(static) if(count*stride > 65536)
	for (long c = 0; c < (long)count; c += (long)step) {
		size_t n = count-(size_t)c < step ? count-(size_t)c : step;
		cats_im2row_transposed_phase(rows+(size_t)c*stride, image, height, width, channels,
			first+(size_t)c, n, taps_h, taps_w, offset_y, offset_x);
	}
}

// Split strided transposed convolutions into phases. Each phase has only the
// taps reaching its output positions, so GEMM never evaluates inserted zeros.
static int ace_conv_phases(const float *weights, const float *bias, const float *x, float *y,
	int height, int width, int in, int out, int kh, int kw, int sh, int sw)
{
	enum { TILE = 512 };
	const int ph = (kh-sh)/2, pw = (kw-sw)/2;
	size_t pixels = (size_t)height*width;
	int max_cols = ((kh+sh-1)/sh)*((kw+sw-1)/sw)*in;
	float *phase_weights = cats_malloc((size_t)out*max_cols*sizeof(float));
	float *rows = cats_malloc((size_t)TILE*max_cols*sizeof(float));
	float *result = cats_malloc((size_t)TILE*out*sizeof(float));
	int rc = -1;
	if (!phase_weights || !rows || !result) goto done;
	for (int py = 0; py < sh; ++py) {
		int first_y = (py+ph)%sh, taps_h = 1+(kh-1-first_y)/sh;
		for (int px = 0; px < sw; ++px) {
			int first_x = (px+pw)%sw, taps_w = 1+(kw-1-first_x)/sw;
			int cols = taps_h*taps_w*in;
			#pragma omp parallel for schedule(static)
			for (int c = 0; c < out; ++c) {
				float *dst = phase_weights+(size_t)c*cols;
				for (int ky = first_y; ky < kh; ky += sh)
					for (int kx = first_x; kx < kw; kx += sw) {
						const float *src = weights+(((size_t)c*kh+ky)*kw+kx)*in;
						memcpy(dst, src, (size_t)in*sizeof(float));
						dst += in;
					}
			}
			for (size_t first = 0; first < pixels; first += TILE) {
				size_t count = pixels-first;
				if (count > TILE) count = TILE;
				ace_im2row_phase(rows, x, height, width, in, first, count,
					taps_h, taps_w, (py+ph-first_y)/sh, (px+pw-first_x)/sw);
				cats_gemm_nt(result, rows, phase_weights, count, cols, out, bias);
				#pragma omp parallel for schedule(static) if(count*out > 65536)
				for (long t = 0; t < (long)count; ++t) {
					size_t p = first+(size_t)t;
					size_t index = ((p/width*sh+py)*width+(p%width))*sw+px;
					memcpy(y+index*out, result+(size_t)t*out, (size_t)out*sizeof(float));
				}
			}
		}
	}
	rc = 0;
done:
	cats_free(phase_weights);
	cats_free(rows);
	cats_free(result);
	return rc;
}

// The release stores both conv kernels as [out, ky, kx, in].
static int ace_conv(const cats_st *model, const char *prefix, const float *x, float *y,
	int height, int width, int in, int out, int kh, int kw, int sh, int sw, int transposed)
{
	const int shape[] = {out, kh, kw, in};
	ace_weight weight = {0}, bias = {0};
	const int tile = 512;
	const int columns = kh * kw * in;
	const int ow = width * sw;
	const size_t pixels = (size_t)height * sh * ow;
	const int ph = (kh - sh) / 2, pw = (kw - sw) / 2;
	float *rows = NULL;
	int rc = -1;

	if (ace_load_weight(model, prefix, "weight", 4, shape, &weight) ||
	    ace_load_weight(model, prefix, "bias", 1, &out, &bias))
		goto done;
	if (transposed && (sh > 1 || sw > 1)) {
		rc = ace_conv_phases(weight.data, bias.data, x, y, height, width, in, out, kh, kw, sh, sw);
		goto done;
	}
	rows = cats_malloc((size_t)tile * columns * sizeof(float));
	if (!rows) goto done;
	for (size_t first = 0; first < pixels; first += tile) {
		size_t count = pixels - first;
		if (count > (size_t)tile) count = tile;
		ace_im2row_hwc(rows, x, height, width, in, ow, first, count,
			kh, kw, ph, pw, sh, sw, transposed);
		cats_gemm_nt(y + first * out, rows, weight.data, count, columns, out, bias.data);
	}
	rc = 0;

done:
	cats_free(rows);
	cats_free(weight.owned);
	cats_free(bias.owned);
	return rc;
}

static float *ace_bottleneck(const cats_st *model, const float *latent, int frames)
{
	const int in = ACE_LATENT_CHANNELS, out = 64 * ACE_WIDTH;
	const size_t n = (size_t)frames * out;
	float *x = cats_malloc((size_t)frames * in * sizeof(float));
	float *hidden = cats_malloc(n * sizeof(float));
	float *projected = cats_malloc(n * sizeof(float));
	float *result = NULL;
	if (!x || !hidden || !projected) goto done;
	memcpy(x, latent, (size_t)frames * in * sizeof(float));

	if (ace_snake(model, "bottleneck_block.act", x, (size_t)frames * in, in, 0) ||
	    ace_dense(model, "bottleneck_block.conv1", x, hidden, frames, in, out) ||
	    ace_snake(model, "bottleneck_block.act2", hidden, n, out, 0) ||
	    ace_dense(model, "bottleneck_block.conv2", hidden, projected, frames, out, out) ||
	    ace_dense(model, "bottleneck_block.shortcut", latent, hidden, frames, in, out))
		goto done;

	// The output channels are ordered [channel][frequency], then used as HWC.
	const int channels = out / 8;
	for (size_t i = 0; i < n; ++i) projected[i] += hidden[i];
	for (int t = 0; t < frames; ++t)
		for (int f = 0; f < 8; ++f)
			for (int c = 0; c < channels; ++c)
				hidden[((size_t)t * 8 + f) * channels + c] =
					projected[(size_t)t * out + c * 8 + f];
	result = hidden;
	hidden = NULL;

done:
	cats_free(x);
	cats_free(hidden);
	cats_free(projected);
	return result;
}

// This block consumes x, whether or not it succeeds.
static float *ace_block(const cats_st *model, const char *prefix, float *x,
	int h, int w, int in, int out, int sh, int sw)
{
	const int kh = sh > 1 ? 2 * sh : 3;
	const int kw = sw > 1 ? 2 * sw : 3;
	size_t pixels = (size_t)h * w;
	float *skip = cats_malloc(pixels * out * sizeof(float));
	float *hidden = cats_malloc(pixels * out * sizeof(float));
	float *y = NULL, *result = NULL;
	char name[192];

	if (!skip || !hidden) goto done;
	snprintf(name, sizeof(name), "%s.projection", prefix);
	if (ace_dense(model, name, x, skip, pixels, in, out)) goto done;
	snprintf(name, sizeof(name), "%s.act", prefix);
	if (ace_snake(model, name, x, pixels * in, in, w)) goto done;
	snprintf(name, sizeof(name), "%s.conv1", prefix);
	if (ace_conv(model, name, x, hidden, h, w, in, out, 3, 3, 1, 1, 0)) goto done;
	cats_free(x);
	x = NULL;
	snprintf(name, sizeof(name), "%s.act", prefix);
	if (ace_snake(model, name, hidden, pixels * out, out, w)) goto done;
	y = cats_malloc(pixels * sh * sw * out * sizeof(float));
	if (!y) goto done;
	snprintf(name, sizeof(name), "%s.transposed_conv", prefix);
	if (ace_conv(model, name, hidden, y, h, w, out, out, kh, kw, sh, sw, 1)) goto done;

	for (int t = 0; t < h * sh; ++t)
		for (int f = 0; f < w * sw; ++f) {
			float *row = y + ((size_t)t * w * sw + f) * out;
			const float *residual = skip + ((size_t)(t / sh) * w + f / sw) * out;
			for (int c = 0; c < out; ++c) row[c] += residual[c];
		}
	result = y;
	y = NULL;

done:
	cats_free(x);
	cats_free(skip);
	cats_free(hidden);
	cats_free(y);
	return result;
}

static int ace_decode_chunk(const cats_st *model, const float *latent, int frames, float *pcm)
{
	static const int channels[] = {8, 4, 4, 4, 2, 2, 1};
	static const int stride_h[] = {2, 2, 1, 1, 1, 1, 1};
	static const int stride_w[] = {2, 2, 2, 2, 4, 2, 2};
	const int split_ch = 8 * ACE_WIDTH;
	float *split = ace_bottleneck(model, latent, frames);
	if (!split) return -1;
	split = ace_block(model, "pre_split_block", split, frames, 8, split_ch, 2 * split_ch, 1, 1);
	if (!split) return -1;
	int rc = -1;

	for (int side = 0; side < 2; ++side) {
		int h = frames, w = 8, in = split_ch;
		size_t pixels = (size_t)h * w;
		float *x = cats_malloc(pixels * in * sizeof(float));
		if (!x) goto done;
		for (size_t p = 0; p < pixels; ++p)
			memcpy(x + p * in, split + (2 * p + side) * in, (size_t)in * sizeof(float));

		for (int i = 0; i < 7; ++i) {
			char name[32];
			snprintf(name, sizeof(name), "decoder_stream.%d", i);
			int out = channels[i] * ACE_WIDTH;
			x = ace_block(model, name, x, h, w, in, out, stride_h[i], stride_w[i]);
			if (!x) goto done;
			h *= stride_h[i];
			w *= stride_w[i];
			in = out;
		}
		float *spectrum = cats_malloc((size_t)h * w * 2 * sizeof(float));
		if (!spectrum) { cats_free(x); goto done; }
		int error = ace_conv(model, "output_conv", x, spectrum, h, w, in, 2, 7, 7, 1, 1, 0) ||
			cats_istft_hann(pcm + side, (size_t)frames * ACE_SAMPLES_PER_LATENT, 2,
				spectrum, h, w, ACE_FFT, ACE_HOP);
		cats_free(spectrum);
		cats_free(x);
		if (error) goto done;
	}
	rc = 0;

done:
	cats_free(split);
	return rc;
}

#endif
