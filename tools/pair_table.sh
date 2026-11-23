#!/bin/bash
# Paired comparison of every GRPO run against its lambda=0 partner, read from the training logs (no GPU).
# Run from anywhere:  bash ~/Iggy/thesis/gpt-neox/tools/pair_table.sh
# For each pair: mean over the chosen steps of (run - partner) at the same step, so batch difficulty cancels.
# Steps that either run skipped (fp16 overflow, logged as 0) are left out.
# Columns: n = steps used | reward gain, its standard error, % of steps with a positive gain |
#          monitor gains (MiniLM, pythia_ref) | CE cost (lm_loss run - partner) and its standard error |
#          val = last validation lm_loss, run - partner | sample NLL and distinct-2 differences |
#          gain/CE = reward gain / CE cost (higher = more reward per unit of CE damage)
# The standard errors treat steps as independent; neighbouring steps are correlated, so they are a little optimistic.
cd "$(dirname "$0")/.." || exit 1

ex() {  # log -> "step reward lm_loss minilm pythia_ref sample_nll distinct2", one line per logged step
  awk -F'|' 'BEGIN{n=split("grpo_reward,lm_loss,grpo_monitor_minilm,grpo_monitor_pythia_ref,grpo_sample_nll,grpo_distinct2",K,",")}
    /iteration +[0-9]+\// {
      for (i = 1; i <= NF; i++) {
        if ($i ~ /iteration +[0-9]+\//) { match($i, /[0-9]+\//); s = substr($i, RSTART, RLENGTH - 1) }
        split($i, a, ":"); k = a[1]; gsub(/^ +| +$/, "", k); v = a[2]; gsub(/ /, "", v); f[k] = v
      }
      printf "%s", s; for (j = 1; j <= n; j++) printf " %s", ((K[j] in f) ? f[K[j]] : "nan"); print ""; delete f
    }' "$1"
}

val() { grep -E "validation results at" "$1" | tail -1 | grep -oE "lm_loss value: [^ ]+" | awk '{print $3}'; }

row() {  # label, run log, partner log, first step, last step [, noval]
  [ -f "$2" ] && [ -f "$3" ] || { printf "%-30s missing %s or %s\n" "$1" "$2" "$3"; return; }
  local vr="" vf=""
  [ "$6" = noval ] || { vr=$(val "$2"); vf=$(val "$3"); }
  join <(ex "$2") <(ex "$3") | awk -v name="$1" -v a="$4" -v b="$5" -v vr="$vr" -v vf="$vf" '
    $1 >= a && $1 <= b && $3 + 0 > 0 && $9 + 0 > 0 {
      n++; d = $2 - $8; e = $3 - $9; sd += d; sdd += d * d; se += e; see += e * e; if (d > 0) p++
      m1 += $4 - $10; m2 += $5 - $11; nl += $6 - $12; d2 += $7 - $13 }
    END {
      if (n < 2) { printf "%-30s no common steps in %s-%s\n", name, a, b; exit }
      r = sd / n; rs = sqrt((sdd / n - r * r) / (n - 1)); c = se / n; cs = sqrt((see / n - c * c) / (n - 1))
      v = (vr != "" && vf != "") ? sprintf("%+.4f", vr - vf) : "    -  "
      printf "%-30s %3d | %+.4f %.4f %3.0f%% | %+.4f %+.4f | %+.4f %.4f | %s | %+.3f %+.4f | %5.2f\n",
        name, n, r, rs, 100 * p / n, m1 / n, m2 / n, c, cs, v, nl / n, d2 / n, (c > 0 ? r / c : 0) }'
}

hdr() {
  echo; echo "== $1"
  printf "%-30s %3s | %-19s | %-15s | %-15s | %-7s | %-14s | %s\n" "run (minus partner)" "n" "reward  SE    pos" \
    "minilm  pyref" "CE cost SE" "val" "nll   dist2" "gain/CE"
}

vals() { grep -E "validation results at iteration" "$1" | sed -E 's#.*iteration +([0-9]+).*lm_loss value: ([^ ]+).*#\1 \2#'; }

valcurve() {  # label, run log, partner log
  [ -f "$2" ] && [ -f "$3" ] || return
  echo "   val curve $1:"
  join <(vals "$2") <(vals "$3") | awk '{printf "      step %s  run %.4f  partner %.4f  diff %+.4f\n", $1, $2, $3, $2 - $3}'
}

hdr "from 143k, 50 steps, 2 GPUs - late steps 143026-143050"
for L in 0.1 0.3 1; do row "16x8 lam$L" B2-l$L.txt B2-l0.txt 143026 143050; done
row "32x4 lam0.1" p32g4-lam0.1.txt p32g4-lam0.txt 143026 143050
for L in 0.05 0.1 0.15; do row "32x8 lam$L" p32g8-lam$L.txt p32g4-lam0.txt 143026 143050; done

hdr "from 71k, 50 steps, 4 GPUs - late steps 71026-71050"
for L in 0.03 0.05 0.1 0.3; do row "16x8 lam$L" ck71-lam$L.txt ck71-lam0.txt 71026 71050; done

L4C0=4gpu-500it-from143k-lam0-g32x8-eff2048-s16384-seed4321-hyst2.txt
L4C1=4gpu-500it-from143k-lam0.1-g32x8-eff2048-s16384-seed4321-hyst2.txt
L4C2=4gpu-500it-from143k-lam0.2-g32x8-eff2048-s16384-seed4321-hyst2.txt
hdr "from 143k, 500 steps, in 100-step blocks (val = end of run, shown on the last block)"
for spec in "2gpu 16x8 lam0.1|long-lam0.1.txt|long-lam0.txt" "4gpu 32x8 lam0.2|long4-lam0.2.txt|long4-lam0.txt" \
            "4gpu 32x8 lam0.1 seed4321|$L4C1|$L4C0" "4gpu 32x8 lam0.2 seed4321|$L4C2|$L4C0"; do
  IFS='|' read -r name run ref <<< "$spec"
  for b in 1 2 3 4 5; do
    a=$((143000 + (b - 1) * 100 + 1)); z=$((143000 + b * 100))
    if [ $b -eq 5 ]; then row "$name $a-$z" "$run" "$ref" $a $z; else row "$name $a-$z" "$run" "$ref" $a $z noval; fi
  done
done
echo "   note: long-lam0 halved its loss scale at 143258 and long4-lam0 at 143205 (partner handicapped from then on)"
valcurve "2gpu 16x8 lam0.1" long-lam0.1.txt long-lam0.txt
valcurve "4gpu 32x8 lam0.2" long4-lam0.2.txt long4-lam0.txt
valcurve "4gpu 32x8 lam0.1 seed4321" "$L4C1" "$L4C0"
valcurve "4gpu 32x8 lam0.2 seed4321" "$L4C2" "$L4C0"
