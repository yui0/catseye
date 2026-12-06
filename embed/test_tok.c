// Prints the token ids of every stdin line (for comparison with the Hugging Face tokenizer): test_tok TOKENIZER.mm2t < lines.txt
#include "mme2_tokenizer.h"
int main(int argc, char **argv)
{
	mme2_tok t;
	if (argc < 2 || mm2t_load(&t, argv[1])) { fprintf(stderr, "usage: test_tok TOKENIZER.mm2t < lines\n"); return 2; }
	static char line[1 << 16];
	static int ids[1 << 16];
	while (fgets(line, sizeof line, stdin)) {
		size_t n = strlen(line);
		if (n && line[n - 1] == '\n') line[--n] = 0;
		for (size_t i = 0, j = 0; ; i++) {			// "\n" in the input stands for a newline, "\t" for a tab
			if (line[i] == '\\' && line[i + 1] == 'n') { line[j++] = '\n'; i++; }
			else if (line[i] == '\\' && line[i + 1] == 't') { line[j++] = '\t'; i++; }
			else if (line[i] == '\\' && line[i + 1] == 'r') { line[j++] = '\r'; i++; }
			else if (!(line[j++] = line[i])) break;
		}
		int c = mm2t_encode(&t, line, ids, 1 << 16);
		for (int i = 0; i < c; i++) printf("%d%c", ids[i], i + 1 < c ? ' ' : '\n');
		if (c <= 0) printf("ERR\n");
	}
	return 0;
}
