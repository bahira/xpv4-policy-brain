#!/usr/bin/env bash
set -e
cd /mnt/c/Users/Yuri/Documents/xeno-repos/xpv4-policy-brain
echo "== ASAN smoke =="
gcc -O1 -g -march=native -fsanitize=address,undefined -fopenmp xp_policy_brain.c -o /tmp/pol_asan -lm
/tmp/pol_asan smoke; echo "exit=$?"
echo "== -O3 full (1M) =="
gcc -O3 -march=native -ffp-contract=off -fopenmp xp_policy_brain.c -o /tmp/pol_rel -lm
/tmp/pol_rel; echo "exit=$?"
