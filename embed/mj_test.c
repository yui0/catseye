// mj_test BOOK.safetensors MODEL.safetensors TENSOR RATE [one_weight_per_state] : encodes one matrix and reports the error
#define CATS_INFER_ONLY
#include "../catseye.h"
#include "mj_encode.h"
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
int main(int argc, char **argv)
{
	if (argc < 5) return 1;
	mj_init();
	cats_st B, M;
	if (cats_st_open(&B, argv[1]) || cats_st_open(&M, argv[2])) return 1;
	mj_book *bk = (mj_book*)malloc(sizeof(mj_book));
	memcpy(bk, cats_st_raw(&B, cats_st_find(&B, "mj_book")), sizeof(mj_book));
	const cats_st_tensor *t = cats_st_find(&M, argv[3]);
	const int rows = (int)t->shape[0], n = (int)t->shape[1];
	float *W = (float*)malloc((size_t)rows * n * 4);
	cats_st_read_f32(&M, t, W);
	const int code = mj_code_from_rate(atof(argv[4]), argc > 5);
	uint8_t *rec; size_t bytes;
	double t0 = now();
	const int rin = mj_block_for(n, 1024), rout = mj_block_for((rows + 15) / 16 * 16, 1024);
	const double err = mj_encode(W, rows, n, code, rin, rout, bk, &rec, &bytes, 1);
	const double t1 = now();
	printf("%s [%d x %d] code %d rin %d rout %d: %.1f s, %zu bytes (%.3f bits/weight), encoder rel err %.4f (SQNR %.2f dB)\n", argv[3], rows, n, code, rin, rout, t1 - t0, bytes, bytes * 8.0 / ((double)rows * n), err, -10 * log10(err));
	// decode with the runtime decoder and compare with W
	const int m = (rows + 15) / 16 * 16;
	mj_mat D;
	mj_rec_bind(&D, rec, m, n, 1 << rec[1], 1 << rec[2], bk);
	float *R = (float*)malloc((size_t)m * n * 4);
	mj_decode_full(&D, R, 0);
	double e = 0, s = 0, dot = 0, rr = 0;
	for (long i = 0; i < (long)rows * n; i++) { const double d = R[i] - W[i]; e += d * d; s += (double)W[i] * W[i]; dot += (double)R[i] * W[i]; rr += (double)R[i] * R[i]; }
	printf("decoded vs original: rel err %.4f (SQNR %.2f dB), cosine %.5f\n", e / s, -10 * log10(e / s), dot / sqrt(s * rr));
	return 0;
}
