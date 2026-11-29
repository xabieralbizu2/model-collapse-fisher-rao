#!/bin/bash
# Nivel 3 completo: dos semillas, control solo humano y regularizador.
# Los números pueden variar ligeramente entre máquinas.
cd "$(dirname "$0")"; PY=${PY:-python}; export PYTHONUTF8=1 HF_HUB_DISABLE_TELEMETRY=1
C="--T 0.7 --K 4 --max_new 512 --lr 2e-5 --warmup 40"
for s in 0 1; do
  o=../../results/lm/semilla$s
  mkdir -p $o/control_humano
  $PY lm_loop.py --mus 0,1,4 $C --seed $s --out $o > $o/log.txt 2>&1
  $PY lm_loop.py --mus 0 --human_only $C --seed $s --out $o/control_humano > $o/control_humano/log.txt 2>&1
  $PY lm_loop.py --mus 1 --lam 1.0 $C --seed $s --out $o > $o/log_lam1.txt 2>&1
done
