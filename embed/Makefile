# eg2e: EmbeddingGemma 2 image / text vectors and similarity search (C, OpenMP, no Python at run time)
CC ?= cc
CFLAGS ?= -O3 -std=gnu11 -fopenmp
WARN = -Wall -Wno-comment -Wno-unused-function
LDLIBS = -lm

# GPU GEMM through EGL + OpenGL ES 3.1 compute (make GPU=1); off by default because weights are fp16 on the GPU
GPU ?= 0
GPU_FLAGS := $(if $(filter 1,$(GPU)),-DCATS_GPU $(shell pkg-config --cflags egl glesv2 2>/dev/null),)
GPU_LIBS  := $(if $(filter 1,$(GPU)),$(shell pkg-config --libs egl glesv2 2>/dev/null),)

all: eg2e mme2

eg2e: eg2e.c eg2_embed.h eg2_tokenizer.h ../catseye.h ../catseye_data.h ../cats_gpu.h
	$(CC) $(CFLAGS) $(GPU_FLAGS) $(WARN) -o $@ eg2e.c $(LDLIBS) $(GPU_LIBS)

# mme2: Mistral-Multimodal-Embed-1B (see README.mme2.md)
mme2: mme2.c mme2_embed.h mme2_tokenizer.h mj_encode.h mj_book_data.h ../inkling/majorana.h ../catseye.h
	$(CC) $(CFLAGS) $(WARN) -o $@ mme2.c $(LDLIBS)

mj_test: mj_test.c mj_encode.h ../inkling/majorana.h ../catseye.h
	$(CC) $(CFLAGS) -march=native -o $@ mj_test.c $(LDLIBS)

# tokenizer check:  ./test_tok tok.mm2t < lines.txt   (compare with tools/mme2_reference.py's tokenizers output)
test_tok: test_tok.c mme2_tokenizer.h
	$(CC) -O2 -std=gnu11 $(WARN) -o $@ test_tok.c

test_ref: test_ref.c eg2_embed.h ../catseye.h ../catseye_data.h
	$(CC) $(CFLAGS) $(WARN) -o $@ test_ref.c $(LDLIBS)

# Layer-by-layer comparison with the Python reference:
#   make test MODEL=/path/to/embeddinggemma-2 REF=/path/to/ref NAMES="text_0 image_0"
test: test_ref
	./test_ref $(MODEL) $(REF) $(NAMES)

# Browser build (Emscripten, WASM SIMD):  source /root/image/emsdk/emsdk_env.sh; make web
#   eg2e_web.js     single thread; works anywhere
#   eg2e_web_mt.js  pthreads (SharedArrayBuffer: the page needs COOP/COEP headers, see web/serve.py)
WEB_FLAGS = -O3 -msimd128 -Wno-comment -Wno-unused-function eg2e_web.c \
	-s MODULARIZE=1 -s EXPORT_NAME=Eg2eModule -s ALLOW_MEMORY_GROWTH=1 -s MAXIMUM_MEMORY=3GB -s INITIAL_MEMORY=64MB \
	-s EXPORTED_RUNTIME_METHODS='["ccall","cwrap","FS","HEAPU8","HEAPF32","UTF8ToString","stringToUTF8"]' \
	-s EXPORTED_FUNCTIONS='["_malloc","_free"]' -s ENVIRONMENT=web,worker,node -s FILESYSTEM=1
WEB_THREADS ?= 11

web: eg2e_web.js eg2e_web_mt.js
eg2e_web.js: eg2e_web.c eg2_embed.h eg2_tokenizer.h ../catseye.h ../catseye_data.h
	emcc $(WEB_FLAGS) -o $@
eg2e_web_mt.js: eg2e_web.c eg2_embed.h eg2_tokenizer.h ../catseye.h ../catseye_data.h
	emcc $(WEB_FLAGS) -pthread -s PTHREAD_POOL_SIZE=$(WEB_THREADS) -o $@

MME2_FLAGS = -O3 -msimd128 -Wno-comment -Wno-unused-function mme2_web.c \
	-s MODULARIZE=1 -s EXPORT_NAME=Mme2Module -s ALLOW_MEMORY_GROWTH=1 -s MAXIMUM_MEMORY=3GB -s INITIAL_MEMORY=64MB \
	-s EXPORTED_RUNTIME_METHODS='["ccall","cwrap","FS","HEAPU8","HEAPF32","UTF8ToString","stringToUTF8"]' \
	-s EXPORTED_FUNCTIONS='["_malloc","_free"]' -s ENVIRONMENT=web,worker,node -s FILESYSTEM=1
web-mme2: mme2_web.js mme2_web_mt.js
mme2_web.js: mme2_web.c mme2_embed.h mme2_tokenizer.h ../inkling/majorana.h ../catseye.h
	emcc $(MME2_FLAGS) -o $@
mme2_web_mt.js: mme2_web.c mme2_embed.h mme2_tokenizer.h ../inkling/majorana.h ../catseye.h
	emcc $(MME2_FLAGS) -pthread -s PTHREAD_POOL_SIZE=$(WEB_THREADS) -o $@

clean:
	rm -f mme2 mj_test test_tok mme2_web.js mme2_web.wasm mme2_web_mt.js mme2_web_mt.wasm mme2_web_mt.worker.js
	rm -f eg2e test_ref eg2e_web.js eg2e_web.wasm eg2e_web_mt.js eg2e_web_mt.wasm eg2e_web_mt.worker.js

.PHONY: all test clean web web-mme2
