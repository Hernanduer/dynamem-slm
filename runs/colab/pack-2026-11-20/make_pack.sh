#!/bin/sh
# 20 November 2026. Make the Colab upload pack of 20 November, or a delta (README.md here). Run from the project folder.
#   sh runs/colab/pack-2026-11-20/make_pack.sh ARCHIVE base ITEM...   the whole pack: chain10.sh, chain10.list.orig,
#        colab_w4.sh, laps.sh, diag/reach.py, diag/unseen.py, words/8193-plural.txt, runs/exp-mx8-sw and the ITEMs; its
#        check list is MANIFEST.md5 (made so once, 09:03: slm_pack_2026-11-20.tar.gz, frozen)
#   sh runs/colab/pack-2026-11-20/make_pack.sh ARCHIVE d2 ITEM...     a delta (any tag but base): the ITEMs only, check list
#        MANIFEST-d2.md5; the small unpack cell takes it (add the archive's name and md5 to ARCHIVES in cell_unpack.py)
# ITEM:
#   code-cot3es        a frozen folder under runs/diag/ (it must hold FROZEN; __pycache__ and .pytest_cache left out)
#   +cot3es            its three: code-cot3es, code-t1-cot3es, code-t1-rec1-cot3es (one slm/model.py, checked)
#   tree:COMMIT        code-tree-COMMIT: `git archive COMMIT` of slm/, train.py, evaluate.py, probe.py, hops.py, chat.py, tell.py,
#                      make_pools.py, make_words.py, runs/diag/reach.py, runs/diag/unseen.py, with build/es1/graphs_check.py and
#                      prof_step.py (the working copies) and a FROZEN note
#   run:NAME           runs/NAME/model.pt, vocab.pt, optim.pt as the pack's runs/NAME/
#   file:PATH[=DEST]   one file (PATH from the project folder) as the pack's DEST (default: its name)
# Everything sits under pack-2026-11-20/ in the archive, which unpacks into /content/slmx. Writes build/colab-pack/TAG/
# (scratch), the archive, MANIFEST[-TAG].txt (md5, size, path) and a line in ARCHIVES.txt here.
H=runs/colab/pack-2026-11-20; T=pack-2026-11-20
A=$1; tag=$2; shift 2
[ -n "$A" ] && [ -n "$tag" ] && [ $# -gt 0 ] || { echo "usage: make_pack.sh ARCHIVE TAG ITEM..."; exit 2; }
[ -f $H/chain10.sh ] || { echo "run from the project folder"; exit 2; }
[ -e "$A" ] && { echo "$A exists"; exit 2; }
S=build/colab-pack/$tag
[ -e $S ] && { echo "$S exists"; exit 2; }
[ "$(df -m --output=avail . | tail -1)" -gt 2048 ] || { echo "under 2 GB free on this disk"; exit 2; }
F=; X=
for f in "$@"; do case $f in +*) F="$F code-${f#+} code-t1-${f#+} code-t1-rec1-${f#+}" ;; code-*) F="$F $f" ;; *) X="$X $f" ;; esac; done
for f in $F; do
  [ -e runs/diag/$f/FROZEN ] || { echo "runs/diag/$f is not there or not frozen"; exit 2; }
  case $f in code-t1-rec1-*) b=code-${f#code-t1-rec1-} ;; code-t1-*) b=code-${f#code-t1-} ;; *) b=$f ;; esac
  [ -d runs/diag/$b ] && ! cmp -s runs/diag/$b/slm/model.py runs/diag/$f/slm/model.py && { echo "$f and $b differ in slm/model.py"; exit 2; }
done
mkdir -p $S/$T || exit 2
[ -n "$F" ] && { tar -C runs/diag --exclude=__pycache__ --exclude=.pytest_cache -cf - $F | tar -C $S/$T -xf - || exit 2; }
for x in $X; do
  case $x in
    tree:*) c=${x#tree:}; d=$S/$T/code-tree-$c; mkdir -p $d/build/es1 || exit 2
      git archive $c slm train.py evaluate.py probe.py hops.py chat.py tell.py make_pools.py make_words.py runs/diag/reach.py runs/diag/unseen.py | tar -C $d -xf - || exit 2
      cp build/es1/graphs_check.py build/es1/prof_step.py $d/build/es1/ || exit 2
      sed -i 's|os.environ.get("SLM_ROOT", "/home/[a-z]*/agents/slm")|os.environ.get("SLM_ROOT", "/content/slmx")|' $d/build/es1/prof_step.py   # no home path in the pack
      { echo "Made for Colab by make_pack.sh ($tag), $(date '+%d %B %Y %H:%M'): git archive $c ($(git log -1 --format='%h %s' $c | cut -c1-100))"
        echo "of slm/, train.py, evaluate.py, probe.py, hops.py, chat.py, tell.py, make_pools.py, make_words.py, runs/diag/reach.py, unseen.py;"
        echo "build/es1/graphs_check.py $(md5sum < build/es1/graphs_check.py | cut -c1-8) and prof_step.py $(md5sum < build/es1/prof_step.py | cut -c1-8) from the working copy (build/ is not in git);"
        echo "in prof_step.py the default of SLM_ROOT is made /content/slmx (the pack carries no home path; SLM_ROOT is always given)."
        echo "slm/model.py md5 $(md5sum < $d/slm/model.py | cut -d' ' -f1), train.py md5 $(md5sum < $d/train.py | cut -d' ' -f1)."; } > $d/FROZEN ;;
    run:*) r=${x#run:}; mkdir -p $S/$T/runs/$r && cp runs/$r/model.pt runs/$r/vocab.pt runs/$r/optim.pt $S/$T/runs/$r/ || exit 2 ;;
    file:*) p=${x#file:}; dst=$(basename ${p%%=*}); case $p in *=*) dst=${p#*=} ;; esac; p=${p%%=*}
      mkdir -p $(dirname $S/$T/$dst) && cp $p $S/$T/$dst || exit 2 ;;
    *) echo "unknown item $x"; exit 2 ;;
  esac
done
if [ $tag = base ]; then
  mkdir -p $S/$T/diag $S/$T/words $S/$T/runs/exp-mx8-sw
  cp $H/chain10.sh $H/colab_w4.sh $H/laps.sh $S/$T/ && cp $H/chain10.list $S/$T/chain10.list.orig &&
  cp runs/diag/reach.py runs/diag/unseen.py $S/$T/diag/ && cp runs/diag/words/8193-plural.txt $S/$T/words/ &&
  cp runs/exp-mx8-sw/model.pt runs/exp-mx8-sw/vocab.pt runs/exp-mx8-sw/optim.pt $S/$T/runs/exp-mx8-sw/ || exit 2
  M=MANIFEST
else M=MANIFEST-$tag; fi
(cd $S/$T && find . -type f ! -name 'MANIFEST*' | sed 's|^\./||' | LC_ALL=C sort | xargs md5sum > $M.md5) || exit 2
(cd $S/$T && while read -r h p; do printf '%s %10s  %s\n' $h $(stat -c %s "$p") "$p"; done < $M.md5) > $H/$M.txt
tar -C $S --sort=name --owner=0 --group=0 --numeric-owner --mtime='2026-11-20 00:00Z' -czf "$A.part" $T && mv "$A.part" "$A" || exit 2
h=$(md5sum < "$A" | cut -d' ' -f1); z=$(stat -c %s "$A")
echo "$(basename "$A") $h $z $tag $M.md5 $(wc -l < $S/$T/$M.md5) files: $F $X" >> $H/ARCHIVES.txt
echo "$(basename "$A"): $z bytes, md5 $h, $(wc -l < $S/$T/$M.md5) files ($M.md5)"
