#define _POSIX_C_SOURCE 200809L
#define CATS_INFER_ONLY
#define CATS_NO_ALLOC_MACROS
#include "../catseye.h"
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "../inkling/majorana.h"
#pragma GCC diagnostic pop
#include "decoder.h"

#include <errno.h>
#include <strings.h>
#include <getopt.h>
#include <inttypes.h>
#include <sys/stat.h>
#include <unistd.h>

#define WAV_RATE ACE_RATE
#define WAV_CHANNELS 2

static void put_u16(unsigned char *bytes, uint16_t value)
{
	bytes[0] = value & 0xff;
	bytes[1] = value >> 8;
}

static void put_u32(unsigned char *bytes, uint32_t value)
{
	put_u16(bytes, value & 0xffff);
	put_u16(bytes + 2, value >> 16);
}

static int temporary_output(const char *path, char **name)
{
	size_t length = strlen(path);
	*name = malloc(length + sizeof(".XXXXXX"));
	if (!*name) return -1;
	memcpy(*name, path, length);
	memcpy(*name + length, ".XXXXXX", sizeof(".XXXXXX"));
	int fd = mkstemp(*name);
	if (fd < 0) {
		free(*name);
		*name = NULL;
	}
	return fd;
}

static int publish_output(char *temporary, const char *path, int error)
{
	if (!error && link(temporary, path) != 0) error = errno;
	unlink(temporary);
	free(temporary);
	if (!error) return 0;
	errno = error;
	return -1;
}

static int write_wav_header(FILE *file, size_t frames)
{
	const unsigned int frame_bytes = WAV_CHANNELS * 2;
	if (!frames || frames > (UINT32_MAX - 36) / frame_bytes) {
		errno = EINVAL;
		return -1;
	}

	unsigned char header[44] = {0};
	uint32_t size = (uint32_t)(frames * frame_bytes);
	memcpy(header, "RIFF", 4);
	put_u32(header + 4, 36 + size);
	memcpy(header + 8, "WAVEfmt ", 8);
	put_u32(header + 16, 16);
	put_u16(header + 20, 1);
	put_u16(header + 22, WAV_CHANNELS);
	put_u32(header + 24, WAV_RATE);
	put_u32(header + 28, WAV_RATE * frame_bytes);
	put_u16(header + 32, frame_bytes);
	put_u16(header + 34, 16);
	memcpy(header + 36, "data", 4);
	put_u32(header + 40, size);

	if (fwrite(header, 1, sizeof(header), file) == sizeof(header)) return 0;
	return -1;
}

static int write_wav_pcm(FILE *file, const float *samples, size_t frames)
{
	unsigned char pcm[8192];
	size_t count = frames * WAV_CHANNELS;
	for (size_t offset = 0; offset < count;) {
		size_t chunk = count - offset;
		if (chunk > sizeof(pcm) / 2) chunk = sizeof(pcm) / 2;
		for (size_t i = 0; i < chunk; ++i) {
			float sample = samples[offset + i];
			if (!isfinite(sample)) { errno = EDOM; return -1; }
			float clipped = fminf(1.0f, fmaxf(-1.0f, sample));
			put_u16(pcm + 2 * i, (uint16_t)lroundf(clipped * 32767.0f));
		}
		if (fwrite(pcm, 2, chunk, file) != chunk) return -1;
		offset += chunk;
	}
	return 0;
}

#include "tower.h"
#include "language.h"
#include "dit.h"
#include "trellis.h"
#include "compact.h"

static int render(const char *weights_path, const float *latents, size_t frames, const char *output)
{
	cats_st model;
	if (cats_st_open(&model, weights_path) != 0) {
		fprintf(stderr, "ace-music: cannot read decoder weights %s\n", weights_path);
		return 1;
	}
	int rc = 1;
	size_t samples = frames * ACE_SAMPLES_PER_LATENT;
	// Decoding is linear in frames, and each chunk repeats ACE_OVERLAP frames of its neighbour: a longer chunk wastes less.
	size_t chunk_frames = ACE_CHUNK;
	if (getenv("ACE_DECODE_CHUNK")) chunk_frames = (size_t)atoi(getenv("ACE_DECODE_CHUNK"));
	if (chunk_frames < 2*ACE_OVERLAP) chunk_frames = 2*ACE_OVERLAP;
	float *chunk = cats_malloc(chunk_frames * ACE_SAMPLES_PER_LATENT * 2 * sizeof(float));
	char *temp = NULL;
	FILE *file = NULL;
	int error = 0;
	if (!chunk) { fprintf(stderr, "ace-music: out of memory\n"); goto done; }
	int fd = temporary_output(output, &temp);
	if (fd < 0) { perror(output); goto done; }
	file = fdopen(fd, "wb");
	if (!file) { error = errno; close(fd); goto done; }
	if (write_wav_header(file, samples)) { error = errno ? errno : EIO; goto done; }

	// Keep the center of overlapping windows, as in the official streaming decoder.
	size_t last = frames > chunk_frames ? frames - chunk_frames : 0;
	size_t written = 0;
	for (size_t start = 0;;) {
		int count = (int)(frames - start);
		if (count > (int)chunk_frames) count = (int)chunk_frames;
		size_t end = start + count;
		if (start != last) end -= ACE_OVERLAP / 2;
		if (end > written) {
			fprintf(stderr, "Decoding latent frames %zu–%zu / %zu\n", start + 1, start + count, frames);
			if (ace_decode_chunk(&model, latents + start * ACE_LATENT_CHANNELS, count, chunk) != 0) {
				error = EIO;
				goto done;
			}
			size_t from = (written - start) * ACE_SAMPLES_PER_LATENT * WAV_CHANNELS;
			size_t available = (end - written) * ACE_SAMPLES_PER_LATENT;
			if (write_wav_pcm(file, chunk + from, available)) { error = errno ? errno : EIO; goto done; }
			written = end;
		}
		if (start == last) break;
		start += chunk_frames - ACE_OVERLAP;
		if (start > last) start = last;
	}
done:
	if (file && fclose(file) != 0 && !error) error = errno;
	if (temp) {
		if (publish_output(temp, output, error) != 0) perror(output);
		else {
			printf("%s (%.3f s, %d Hz stereo)\n", output, (double)samples / ACE_RATE, ACE_RATE);
			rc = 0;
		}
	}
	cats_free(chunk);
	cats_st_close(&model);
	return rc;
}

static int decode(const char *weights_path, const char *latents_path, const char *output)
{
	int rc = 1;
	float *latents = NULL;
	FILE *input = fopen(latents_path, "rb");
	if (!input) { perror(latents_path); goto done; }
	struct stat stat;
	const size_t frame_bytes = ACE_LATENT_CHANNELS * sizeof(float);
	const size_t max_frames = (UINT32_MAX - 36) / (ACE_SAMPLES_PER_LATENT * 4);
	size_t frames = 0, channels = 0;
	size_t path_len = strlen(latents_path);
	int npy = path_len >= 4 && !strcmp(latents_path + path_len - 4, ".npy");
	if (npy && (cats_npy_f32_matrix_header(input, &frames, &channels) || channels != ACE_LATENT_CHANNELS)) {
		fprintf(stderr, "ace-music: expected a C-order float32 NumPy matrix with 128 columns\n");
		goto done;
	}
	off_t data_start = ftello(input);
	if (data_start < 0 || fstat(fileno(input), &stat) || stat.st_size <= data_start ||
	    (uint64_t)(stat.st_size - data_start) > SIZE_MAX) {
		fprintf(stderr, "ace-music: cannot determine latent data size\n");
		goto done;
	}
	size_t bytes = (size_t)(stat.st_size - data_start);
	if (!npy) frames = bytes / frame_bytes;
	if (!frames || frames > max_frames || frames * frame_bytes != bytes) {
		fprintf(stderr, "ace-music: invalid latent size (expected rows of 128 float32 values)\n");
		goto done;
	}
	latents = cats_malloc(frames * frame_bytes);
	if (!latents) { fprintf(stderr, "ace-music: out of memory\n"); goto done; }
	if (fread(latents, frame_bytes, frames, input) != frames) {
		fprintf(stderr, "ace-music: cannot read all latent frames\n");
		goto done;
	}
	for (size_t i = 0; i < frames * ACE_LATENT_CHANNELS; ++i)
		if (!isfinite(latents[i])) { fprintf(stderr, "ace-music: non-finite input latent\n"); goto done; }
	rc = render(weights_path, latents, frames, output);
done:
	if (input) fclose(input);
	cats_free(latents);
	return rc;
}

static void usage(FILE *out)
{
	fputs("ACE Music V1 Flash (https://acemusic.ai)\n"
	      "Usage: ace-music generate [options] -- 'DESCRIPTION' OUTPUT.wav\n"
	      "       ace-music decode WEIGHTS LATENTS.npy|LATENTS.f32 OUTPUT.wav\n"
	      "       ace-music compact-decoder WEIGHTS OUTPUT.safetensors [16|8|4]\n"
	      "       ace-music compact-majorana WEIGHTS OUTPUT.safetensors [SELECTOR...]\n"
	      "       ace-music compact-dit WEIGHTS OUTPUT.safetensors\n"
	      "Generation options:\n"
	      "  -m, --models DIR       Model directory (default: models)\n"
	      "  -d, --duration SEC     Target seconds, 0.08–600 (default: 8)\n"
	      "      --exact-duration   Generate the requested number of 40 ms frames\n"
	      "  -s, --seed N           Random seed (default: 42)\n"
	      "  -l, --lyrics FILE      UTF-8 song lyrics (default: instrumental)\n"
	      "  -L, --language CODE    Lyric language, e.g. ja (default: en)\n"
	      "  -S, --steps N          DiT steps, 1–50 (default: 15)\n"
	      "      --instrumental     No vocals (default when no lyrics are given and the description does not ask for an instrumental: placeholder lyrics)\n"
	      "  -j, --threads N        CPU threads (default: half of the logical CPUs; more is faster\n"
	      "                         when the CPU has hyper-threading)\n", out);
}

static int new_output(const char *path)
{
	struct stat info;
	if (lstat(path, &info) == 0) {
		fprintf(stderr, "ace-music: output already exists: %s\n", path);
		return 0;
	}
	if (errno == ENOENT) return 1;
	perror(path);
	return 0;
}

static int read_lyrics(const char *path, char *lyrics, size_t cap)
{
	FILE *f = fopen(path, "rb");
	if (!f) { perror(path); return -1; }
	size_t count = fread(lyrics, 1, cap, f);
	int rc = count == cap || ferror(f) || memchr(lyrics, 0, count);
	fclose(f);
	if (rc) {
		fprintf(stderr, "ace-music: lyrics must be text shorter than %zu bytes: %s\n", cap, path);
		return -1;
	}
	lyrics[count] = 0;
	return 0;
}


// No lyrics given: unless the description asks for an instrumental, sing a generic song. The text is a placeholder in
// the lyric language (sections scale with the duration); pass --lyrics for real words.
static int ace_has(const char *text, const char *needle)
{
	size_t n = strlen(needle);
	for (; *text; ++text) if (!strncasecmp(text, needle, n)) return 1;
	return 0;
}

static void ace_default_lyrics(char *out, size_t cap, const char *language, double seconds)
{
	static const char *ja[][2] = {
		{"[Verse]\n", "朝の光が 窓を照らして\n新しい風が 心を揺らす\n迷いながらも 前を向いて\nまだ見ぬ空へ 歩き出すんだ\n\n"},
		{"[Chorus]\n", "走り出せ 未来へ\n輝く明日を信じて\n届けたい この想い\n果てしない空の向こうまで\n\n"},
		{"[Verse 2]\n", "夢を見ていた あの日の僕と\n約束をした 星空の下\n涙の後に 笑顔が咲いて\n強くなれると 教えてくれた\n\n"},
		{"[Bridge]\n", "ほら 聞こえるよ\n胸の奥で 鳴り響く声\n\n"},
	};
	static const char *en[][2] = {
		{"[Verse]\n", "Morning light is breaking through the window\nA brand new wind is moving in my heart\nEven when I'm lost I'll keep on walking\nToward the sky I've never seen before\n\n"},
		{"[Chorus]\n", "Run, run toward tomorrow\nBelieve in the shining day ahead\nI'll send you all my feelings\nTo the endless sky beyond\n\n"},
		{"[Verse 2]\n", "I was dreaming back in those days\nWe made a promise under the stars\nAfter the tears there came a smile\nAnd it taught me I could be strong\n\n"},
		{"[Bridge]\n", "Listen, can you hear it now\nA voice that echoes deep inside\n\n"},
	};
	static const int order[] = {0, 1, 2, 1, 3, 1, 0, 1, 2, 1, 3, 1};
	const char *(*song)[2] = !strcmp(language, "ja") ? ja : en;
	int sections = (int)(seconds/22.0);
	if (sections < 2) sections = 2;
	if (sections > 12) sections = 12;
	size_t used = 0;
	for (int i = 0; i < sections; ++i) {
		const char *head = song[order[i]][0], *body = song[order[i]][1];
		if (used+strlen(head)+strlen(body)+1 > cap) break;
		used += (size_t)snprintf(out+used, cap-used, "%s%s", head, body);
	}
}

static int generate(int argc, char **argv)
{
	enum { OPT_EXACT_DURATION = 256 };
	static const struct option options[] = {
		{"models", required_argument, NULL, 'm'},
		{"duration", required_argument, NULL, 'd'},
		{"exact-duration", no_argument, NULL, OPT_EXACT_DURATION},
		{"seed", required_argument, NULL, 's'},
		{"lyrics", required_argument, NULL, 'l'},
		{"language", required_argument, NULL, 'L'},
		{"steps", required_argument, NULL, 'S'},
		{"threads", required_argument, NULL, 'j'},
		{"instrumental", no_argument, NULL, 'I'},
		{"help", no_argument, NULL, 'h'},
		{0},
	};
	const char *models = "models", *language = "en", *lyrics_path = NULL;
	double duration = 8;
	int steps = 15, exact = 0, option, threads = 0, instrumental = 0, language_set = 0;
	uint64_t seed = 42;
	optind = 2;
	while ((option = getopt_long(argc, argv, "m:d:s:l:L:S:j:h", options, NULL)) != -1) {
		char *end;
		switch (option) {
		case 'm': models = optarg; break;
		case 'l': lyrics_path = optarg; break;
		case OPT_EXACT_DURATION: exact = 1; break;
		case 'L':
			if (strlen(optarg) != 2 || strspn(optarg, "abcdefghijklmnopqrstuvwxyz") != 2) goto invalid;
			language = optarg;
			language_set = 1;
			break;
		case 'd':
			duration = strtod(optarg, &end);
			if (end == optarg || *end || !isfinite(duration) || duration < 0.08 || duration > ACE_MAX_MUSIC_SECONDS)
				goto invalid;
			break;
		case 's':
			errno = 0;
			seed = strtoumax(optarg, &end, 10);
			if (*optarg < '0' || *optarg > '9' || *end || errno) goto invalid;
			break;
		case 'S': {
			long value = strtol(optarg, &end, 10);
			if (end == optarg || *end || value < 1 || value > 50) goto invalid;
			steps = (int)value;
			break;
		}
		case 'I': instrumental = 1; break;
		case 'j': {
			long value = strtol(optarg, &end, 10);
			if (end == optarg || *end || value < 1 || value > 1024) goto invalid;
			threads = (int)value;
			break;
		}
		case 'h': usage(stdout); return 0;
		default: goto invalid;
		}
	}
	if (argc-optind != 2) goto invalid;
#ifdef _OPENMP
	if (threads) {
		int logical = omp_get_num_procs();
		cats_set_threads(threads < logical ? threads : logical);
	}
#endif
	const char *description = argv[optind], *output = argv[optind+1];
	if (!description[strspn(description, " \r\n\t")] || !*output || !new_output(output)) goto invalid;

	char lyrics[4096] = {0}, lm[4096], dit[4096], decoder[4096], mark[4096];
	if (lyrics_path && read_lyrics(lyrics_path, lyrics, sizeof(lyrics))) return 1;
	if (!*lyrics && !instrumental && !ace_has(description, "instrumental") && !ace_has(description, "インスト")) {
		if (!language_set && (ace_has(description, "japan") || ace_has(description, "anime") ||
		    ace_has(description, "j-pop") || ace_has(description, "日本") || ace_has(description, "アニメ") ||
		    ace_has(description, "楽曲") || ace_has(description, "アイドル"))) language = "ja";
		ace_default_lyrics(lyrics, sizeof(lyrics), language, duration);
		fprintf(stderr, "No lyrics given: using placeholder %s lyrics (use --lyrics FILE for your own, --instrumental for none)\n", language);
	}
	if (strlen(description) + strlen(lyrics) > 4096) {
		fprintf(stderr, "ace-music: description and lyrics together must fit in 4096 UTF-8 bytes\n");
		return 2;
	}
	if (ace_path(lm, sizeof(lm), models, "lm") || ace_path(dit, sizeof(dit), models, "dit") ||
	    ace_path(decoder, sizeof(decoder), models, "decoder-q8.safetensors")) return 1;
	if (access(decoder, R_OK) != 0 &&
	    ace_path(decoder, sizeof(decoder), models, "decoder-f16.safetensors")) return 1;
	if (access(decoder, R_OK) != 0) { perror(decoder); return 1; }
	if (ace_path(mark, sizeof(mark), dit, "weights.safetensors")) return 1;
	if (access(mark, R_OK) != 0) { perror(mark); return 1; }

	int limit = (int)floor(duration*ACE_MUSIC_RATE + 1e-9);
	int *codes = cats_malloc((size_t)limit*sizeof(*codes));
	if (!codes) { fprintf(stderr, "ace-music: out of memory\n"); return 1; }
	uint64_t lm_seed = seed ^ UINT64_C(0xa0761d6478bd642f);
	uint64_t dit_seed = seed ^ UINT64_C(0x9e3779b97f4a7c15);
	ace_plan plan = {.bpm = "N/A", .meter = "N/A", .key = "N/A"};
	int frames = ace_music_tokens(lm, description, lyrics, language, duration, lm_seed ? lm_seed : 1, codes, limit, exact, &plan);
	if (frames < 2) {
		cats_free(codes);
		fprintf(stderr, "ace-music: music token generation failed\n");
		return 1;
	}
	fprintf(stderr, "Generated %d music tokens (%.2f s)\n", frames, (double)frames/ACE_MUSIC_RATE);
	const char *caption = plan.caption[0] ? plan.caption : description;
	float *latents = ace_diffuse(dit, caption, lyrics, language, (double)frames/ACE_MUSIC_RATE,
		dit_seed ? dit_seed : 1, codes, frames, steps, &plan);
	cats_free(codes);
	if (!latents) {
		fprintf(stderr, "ace-music: DiT generation failed\n");
		return 1;
	}
	if (getenv("ACE_DUMP_LATENTS")) {
		FILE *f = fopen(getenv("ACE_DUMP_LATENTS"), "wb");
		if (f) { fwrite(latents, sizeof(float)*ACE_LATENT_CHANNELS, (size_t)frames, f); fclose(f); }
	}
	int rc = render(decoder, latents, (size_t)frames, output);
	cats_free(latents);
	return rc;

invalid:
	usage(stderr);
	return 2;
}

static void ace_set_cpu_threads(void)
{
#ifdef _OPENMP
	int available = omp_get_num_procs();
	int limit = available >= 2 ? available / 2 : 1;
	int requested = omp_get_max_threads();
	int threads = requested < limit ? requested : limit;
	cats_set_threads(threads);
#endif
}

int main(int argc, char **argv)
{
	if (argc == 2 && !strcmp(argv[1], "--help")) {
		usage(stdout);
		return 0;
	}
	uint16_t little_endian = 1;
	if (*(const unsigned char *)&little_endian != 1 || sizeof(float) != 4) {
		fprintf(stderr, "ace-music: requires little-endian 32-bit floats\n");
		return 1;
	}
	ace_set_cpu_threads();
	if (argc > 1 && !strcmp(argv[1], "generate")) return generate(argc, argv);
	if (argc == 5 && !strcmp(argv[1], "decode"))
		return new_output(argv[4]) ? decode(argv[2], argv[3], argv[4]) : 2;
	if ((argc == 4 || argc == 5) && !strcmp(argv[1], "compact-decoder")) {
		int bits = argc == 5 ? atoi(argv[4]) : 16;
		if (bits != 16 && bits != 8 && bits != 4) { usage(stderr); return 2; }
		return new_output(argv[3]) ? compact_decoder(argv[2], argv[3], bits) : 2;
	}
	if (argc >= 4 && !strcmp(argv[1], "compact-majorana"))
		return new_output(argv[3]) ? compact_majorana(argv[2], argv[3], argc-4, argv+4) : 2;
	if (argc == 4 && !strcmp(argv[1], "compact-dit"))
		return new_output(argv[3]) ? compact_dit(argv[2], argv[3]) : 2;
	usage(stderr);
	return 2;
}
