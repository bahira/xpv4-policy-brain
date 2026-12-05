CC      ?= gcc
CFLAGS  ?= -O3 -march=native -ffp-contract=off -fopenmp
LDLIBS  ?= -lm

xp_policy: xp_policy_brain.c
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)

.PHONY: smoke run clean

smoke: xp_policy
	./xp_policy smoke

run: xp_policy
	./xp_policy

clean:
	rm -f xp_policy xp_policy.exe
