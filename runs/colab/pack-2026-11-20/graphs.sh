#!/bin/sh
# 20 November 2026 (delta d1 of the pack, runs/colab/pack-2026-11-20/README.md): the --compile-graphs check of the tree at
# 4c563b7 on the card, as o-sp2's list says it (build/lapsB/colab-laps.txt): two runs of build/es1/graphs_check.py without
# the switch (their difference is the floor: atomic adds can differ in the last bits), one with it (GRAPHS=1), the two
# comparisons, and prof_step.py's step profile with and without it. From the pack's code-tree-4c563b7 (PYTHONPATH=.),
# SLM_ROOT a folder holding data/mix/mix1-train.txt (the runtime's mixed text) and runs/exp-mx8-sw (the pack's).
#   sh graphs.sh OUT          (chain10: "lap laps-graphs graphs"; OUT = /content/slmx/runs/laps-graphs)
# Verdict: every "worst abs" of the comparison with the switch at most the floor's largest (0 when the floor is equal to
# the bit), and no more losses that differ than the floor has: then OUT/.graphs-ok, and laps.sh times the "graphs" label.
# The texts go to Drive e2e_out/slm/laps/NAME/ (not the 25 MB .pt files).
P=${P:-/content/slmx/pack-2026-11-20}; PY=${PY:-python}; MIX=${MIX:-/content/slmx/text/mix1-train.txt}
DR=${LAPS_DRIVE:-"${OUT:-/content/drive/MyDrive/Colab Notebooks/data/e2e_out/slm}/laps"}; TRAINING=${TRAINING:-'trai[n].py --out'}
O=$1; T=$P/code-tree-4c563b7
case "$O" in /*) ;; *) O=$PWD/$O ;; esac
[ -e "$O" ] && { echo "$O exists"; exit 2; }
[ -f $T/build/es1/graphs_check.py ] && [ -f $P/runs/exp-mx8-sw/model.pt ] && [ -s "$MIX" ] || { echo "no $T/build/es1/graphs_check.py, exp-mx8-sw or $MIX"; exit 2; }
pgrep -f "$TRAINING" > /dev/null && { echo "a training is running: no check"; exit 3; }
mkdir -p $O/root/data/mix $O/root/runs && ln -s "$MIX" $O/root/data/mix/mix1-train.txt && ln -s $P/runs/exp-mx8-sw $O/root/runs/exp-mx8-sw || exit 2
D="$DR/$(basename $O)"; mkdir -p "$D"
cd $T || exit 2
export SLM_ROOT=$O/root PYTHONPATH=. CKPT=$P/runs/exp-mx8-sw/model.pt COMPILE_ROWS=1 COMPILE_PRE=1
run() {  # name, then the command
  n=$1; shift; t0=$(date +%s)
  "$@" > $O/$n.txt 2>&1; rc=$?
  echo "$n: exit $rc in $(( $(date +%s) - t0 )) s"
  cp $O/$n.txt "$D/" 2>/dev/null
}
run g-off1 $PY -B build/es1/graphs_check.py $O/g-off1.pt
run g-off2 $PY -B build/es1/graphs_check.py $O/g-off2.pt
run g-on env GRAPHS=1 $PY -B build/es1/graphs_check.py $O/g-on.pt
run cmp-floor $PY -B build/es1/graphs_check.py cmp $O/g-off1.pt $O/g-off2.pt
run cmp-graphs $PY -B build/es1/graphs_check.py cmp $O/g-off1.pt $O/g-on.pt
run prof-graphs env GRAPHS=1 $PY -B build/es1/prof_step.py
run prof-base $PY -B build/es1/prof_step.py
$PY - $O > $O/verdict.txt 2>&1 <<'PYEOF'
import re, sys
o = sys.argv[1]
def read(name):
    t = open(f"{o}/{name}.txt", errors="replace").read()
    worst = [float(x) for x in re.findall(r"worst abs ([0-9.eE+-]+)", t)]
    steps = re.findall(r"^step \d+ ", t, re.M)
    return max(worst, default=0.0), t.count("(differ)"), len(steps), "weights after the steps" in t
fw, fd, fn, fok = read("cmp-floor")
gw, gd, gn, gok = read("cmp-graphs")
ok = fok and gok and fn == gn and fn > 0 and gw <= fw and gd <= fd
print(f"--compile-graphs {'PASSES' if ok else 'FAILS'}: with the switch worst abs {gw:.2e}, losses that differ {gd} of {gn}; "
      f"the floor (two runs without) worst abs {fw:.2e}, losses that differ {fd} of {fn}")
sys.exit(0 if ok else 1)
PYEOF
v=$?
cat $O/verdict.txt; grep -h -A 3 "^least of the laps" $O/prof-graphs.txt $O/prof-base.txt 2>/dev/null | cut -c1-140 | head -n 8
[ $v = 0 ] && touch $O/.graphs-ok "$D/.graphs-ok"
cp $O/verdict.txt "$D/"
rm -f $O/*.pt   # 25 MB each: the comparisons above are what they were for
exit 0
