# WEEK1-EXT gate helpers, sourced at run time by slurm/week1_gated_{train,score,sealed}.sbatch.
# SUMMARY.md (written by job 28131, results/week1/week1_summary.py) carries machine-readable lines
#   GATE <tag> PROMISING|DROP|AMBIGUOUS|INCOMPLETE      and      BEST <tag>|none
# A gate is OPEN only if SUMMARY.md exists and is newer than $GATE_AFTER (the log of the last week1
# scoring job, logs/nbcpu_28130.log), so a stale or hand-made summary never trains anything.
W1_DIR=${WEEK1_DIR:-results/week1}
W1_SUMMARY=$W1_DIR/SUMMARY.md
W1_TAGS="wd03 bs128 bs256"

w1_summary_fresh() {  # prints the reason and returns 1 if the summary cannot be trusted
  if [[ ! -e "$W1_SUMMARY" ]]; then echo "[week1-gate] no $W1_SUMMARY"; return 1; fi
  if [[ -z "${GATE_AFTER:-}" || ! -e "$GATE_AFTER" ]]; then
    echo "[week1-gate] GATE_AFTER=${GATE_AFTER:-<unset>} does not exist"; return 1; fi
  if [[ ! "$W1_SUMMARY" -nt "$GATE_AFTER" ]]; then
    echo "[week1-gate] $W1_SUMMARY ($(date -r "$W1_SUMMARY" -Is)) is not newer than $GATE_AFTER ($(date -r "$GATE_AFTER" -Is)): stale"; return 1; fi
  return 0
}

w1_gate_open() {  # $1 = tag; returns 0 only for an exact "GATE <tag> PROMISING" line in a fresh summary
  local tag=$1 line n
  [[ " $W1_TAGS " == *" $tag "* ]] || { echo "[week1-gate] unknown tag '$tag'"; return 1; }
  w1_summary_fresh || return 1
  n=$(grep -c -E "^GATE $tag " "$W1_SUMMARY")
  line=$(grep -E "^GATE $tag " "$W1_SUMMARY" | tail -n 1)
  echo "[week1-gate] $W1_SUMMARY: ${line:-<no GATE line for $tag>}"
  [[ "$n" == 1 ]] || { echo "[week1-gate] expected exactly 1 GATE line for $tag, found $n"; return 1; }
  [[ "$line" == "GATE $tag PROMISING" ]]
}

w1_best() {  # prints the BEST tag (wd03|bs128|bs256) and returns 0; otherwise explains and returns 1
  local n line tag
  w1_summary_fresh >&2 || return 1
  n=$(grep -c -E "^BEST " "$W1_SUMMARY")
  line=$(grep -E "^BEST " "$W1_SUMMARY" | tail -n 1)
  echo "[week1-gate] $W1_SUMMARY: ${line:-<no BEST line>}" >&2
  [[ "$n" == 1 ]] || { echo "[week1-gate] expected exactly 1 BEST line, found $n" >&2; return 1; }
  tag=${line#BEST }
  [[ "$tag" == none ]] && { echo "[week1-gate] BEST none" >&2; return 1; }
  [[ " $W1_TAGS " == *" $tag "* ]] || { echo "[week1-gate] BEST '$tag' is not one of: $W1_TAGS" >&2; return 1; }
  echo "$tag"
}
