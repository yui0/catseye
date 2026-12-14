CFLAGS ?= -O3 -Wall -Wextra
OPENMP ?= -fopenmp

.PHONY: all
all: ace-music

ace-music: ace-music.c decoder.h compact.h trellis.h tower.h language.h dit.h ../catseye.h ../catseye_data.h ../inkling/majorana.h
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(OPENMP) $(LDFLAGS) -o $@ $< -lm $(LDLIBS)
