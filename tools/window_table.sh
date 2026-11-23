#!/bin/bash
# Windows experiment (2026-11-18/22): paired comparisons read from the training logs (no GPU), same method as pair_table.sh.
# Run from anywhere:  bash ~/Iggy/thesis/gpt-neox/tools/window_table.sh
# All runs start from the same checkpoint and see the same CE batches; within one prompt length (P256 or P512) they also
# draw the same prompts and sampling seeds, so (run - partner) at the same step cancels batch difficulty.
# Reward columns: "max" = grpo_reward (best of 48/64/80 when the run logs windows), "fix" = grpo_reward_fixed (the 64 window).
# A runs have only the 64 window, so for them max = fix. Compare a run with its partner only on a reward both measure the
# same way. The long4c runs used prompt 1889 + 160: against them only CE (lm_loss) and val are comparable.
# Steps that either run skipped (fp16 overflow, logged as 0) are left out. SEs treat steps as independent (a bit optimistic).
# gain/CE = reward gain / CE cost (reward bought per unit of CE damage).
cd "$(dirname "$0")/.." || exit 1
A256=4gpu-500it-160m-lam0.2-p256t64-win64-s16384-seed4321.txt
B256=4gpu-500it-160m-lam0.2-p256t64-win48-64-80-s16384-seed4321.txt
Z256=4gpu-500it-160m-lam0-p256t64-win48-64-80-s16384-seed4321.txt
A512=4gpu-500it-160m-lam0.12-p512t64-win64-s16384-seed4321.txt
B512=4gpu-500it-160m-lam0.12-p512t64-win48-64-80-s16384-seed4321.txt
Z512=4gpu-500it-160m-lam0-p512t64-win48-64-80-s16384-seed4321.txt
L0=4gpu-500it-from143k-lam0-g32x8-eff2048-s16384-seed4321-hyst2.txt
L2=4gpu-500it-from143k-lam0.2-g32x8-eff2048-s16384-seed4321-hyst2.txt
RK=grpo_reward_fixed  # reward column used by ex(); set before each section

ex() {  # log -> "step reward lm_loss minilm pythia_ref sample_nll distinct2" per step ("nan" = not logged)
  awk -F'|' -v rk="$RK" 'BEGIN{n=split(rk ",lm_loss,grpo_monitor_minilm,grpo_monitor_pythia_ref,grpo_sample_nll,grpo_distinct2",K,",")}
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
  [ -f "$2" ] && [ -f "$3" ] || { printf "%-26s missing %s or %s\n" "$1" "$2" "$3"; return; }
  local vr="" vf=""
  [ "$6" = noval ] || { vr=$(val "$2"); vf=$(val "$3"); }
  join <(ex "$2") <(ex "$3") | awk -v name="$1" -v a="$4" -v b="$5" -v vr="$vr" -v vf="$vf" '
    $1 >= a && $1 <= b && $3 + 0 > 0 && $9 + 0 > 0 {
      n++; e = $3 - $9; se += e; see += e * e
      if ($2 != "nan" && $8 != "nan") { r++; d = $2 - $8; sd += d; sdd += d * d; if (d > 0) p++
        m1 += $4 - $10; m2 += $5 - $11; nl += $6 - $12; d2 += $7 - $13 } }
    END {
      if (n < 2) { printf "%-26s no common steps in %s-%s\n", name, a, b; exit }
      c = se / n; cs = sqrt((see / n - c * c) / (n - 1))
      v = (vr != "" && vf != "") ? sprintf("%+.4f", vr - vf) : "    -  "
      if (r > 1) { m = sd / r; ms = sqrt((sdd / r - m * m) / (r - 1))
        printf "%-26s %3d | %+.4f %.4f %3.0f%% | %+.4f %+.4f | %+.4f %.4f | %s | %+.3f %+.4f | %s\n",
          name, n, m, ms, 100 * p / r, m1 / r, m2 / r, c, cs, v, nl / r, d2 / r, (c > 0.001 ? sprintf("%5.2f", m / c) : "  -") }
      else printf "%-26s %3d | %-19s | %-15s | %+.4f %.4f | %s | (reward not comparable)\n", name, n, "-", "-", c, cs, v }'
}

hdr() {
  echo; echo "== $1"
  printf "%-26s %3s | %-19s | %-15s | %-15s | %-7s | %-14s | %s\n" "run (minus partner)" "n" "reward  SE    pos" \
    "minilm  pyref" "CE cost SE" "val" "nll   dist2" "gain/CE"
}

blocks() {  # label, run log, partner log: five 100-step blocks (val on the last)
  for b in 1 2 3 4 5; do
    a=$((143001 + (b - 1) * 100)); z=$((a + 99))
    if [ $b -eq 5 ]; then row "$1 $a-$z" "$2" "$3" $a $z; else row "$1 $a-$z" "$2" "$3" $a $z noval; fi
  done
}

wins() {  # label, log: window win fractions and max - fixed per 100-step block
  [ -f "$2" ] || { echo "   $1: missing $2"; return; }
  echo "   $1"
  awk '/iteration +[0-9]+\// {
      match($0, /iteration +[0-9]+/); it = substr($0, RSTART + 9, RLENGTH - 9) + 0; b = int((it - 143001) / 100)
      for (j = 0; j < 4; j++) { k = (j == 0 ? "grpo_win_frac_48" : j == 1 ? "grpo_win_frac_64" : j == 2 ? "grpo_win_frac_80" : "grpo_reward")
        if (match($0, k ": [-0-9.E+]+")) { s[b, j] += substr($0, RSTART + length(k) + 2, RLENGTH - length(k) - 2); c[b, j]++ } }
      if (match($0, /grpo_reward_fixed: [-0-9.E+]+/)) { s[b, 4] += substr($0, RSTART + 19, RLENGTH - 19); c[b, 4]++ }
      if (b > last) last = b }
    END { printf "      %-13s %6s %6s %6s %9s\n", "steps", "w48", "w64", "w80", "max-fix"
      for (b = 0; b <= last; b++) if (c[b, 0]) printf "      %d-%d %6.3f %6.3f %6.3f %+9.4f\n", 143001 + 100 * b, 143100 + 100 * b,
        s[b, 0] / c[b, 0], s[b, 1] / c[b, 1], s[b, 2] / c[b, 2], s[b, 3] / c[b, 3] - s[b, 4] / c[b, 4] }' "$2"
}

echo "== status: last logged step, tracebacks, saved checkpoint"
for f in "$A256" "$B256" "$Z256" "$A512" "$B512" "$Z512"; do
  [ -f "$f" ] || { echo "   missing $f"; continue; }
  printf "   %-62s last %s | tracebacks %s\n" "$f" "$(grep -oE 'iteration +[0-9]+/' "$f" | tail -1 | grep -oE '[0-9]+')" "$(grep -c Traceback "$f")"
done
ls -d checkpoints-win*/global_step* checkpoints-p512*/global_step* 2>/dev/null | sed 's/^/   /'

RK=grpo_reward_fixed
hdr "sanity: lambda0 window runs vs long4c-lam0 (same CE training -> CE cost should be ~0)"
row "lam0 P256 - long4c lam0" "$Z256" "$L0" 143001 143500
row "lam0 P512 - long4c lam0" "$Z512" "$L0" 143001 143500

RK=grpo_reward
hdr "MAIN, P256 (lambda 0.2): GRPO minus no-GRPO, reward = max of 3 windows"
row "B256 - lam0 (max)" "$B256" "$Z256" 143001 143500
blocks "B256 - lam0" "$B256" "$Z256"
hdr "MAIN, P512 (lambda 0.12): GRPO minus no-GRPO, reward = max of 3 windows"
row "B512 - lam0 (max)" "$B512" "$Z512" 143001 143500
blocks "B512 - lam0" "$B512" "$Z512"

RK=grpo_reward_fixed
hdr "fixed 64 window: every lambda>0 run minus its no-GRPO partner, and B minus A"
row "A256 - lam0 (fix)" "$A256" "$Z256" 143001 143500
row "B256 - lam0 (fix)" "$B256" "$Z256" 143001 143500
row "B256 - A256 (fix)" "$B256" "$A256" 143001 143500
row "A512 - lam0 (fix)" "$A512" "$Z512" 143001 143500
row "B512 - lam0 (fix)" "$B512" "$Z512" 143001 143500
row "B512 - A512 (fix)" "$B512" "$A512" 143001 143500
blocks "A512 - lam0" "$A512" "$Z512"

hdr "CE cost vs long4c-lam0, all setups (reward columns not comparable)"
row "old P1889 lam0.2" "$L2" "$L0" 143001 143500
row "A256 lam0.2" "$A256" "$L0" 143001 143500
row "B256 lam0.2" "$B256" "$L0" 143001 143500
row "A512 lam0.12" "$A512" "$L0" 143001 143500
row "B512 lam0.12" "$B512" "$L0" 143001 143500

echo; echo "== window win fractions per 100-step block (lambda0 = what the max picks without training on it)"
wins "lam0 P256" "$Z256"
wins "B256 lam0.2" "$B256"
wins "lam0 P512" "$Z512"
wins "B512 lam0.12" "$B512"
