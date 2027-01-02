#!/usr/bin/env bash
# EXPERIMENT: relocation only. Dyninst moves whole functions with calls and returns in them.
#
# vaddcall computes C = A + B through the NON-INLINED device function fadd (the compiler folds
# fscale away). The kernel reaches fadd through the s_getpc_b64 + s_add_u32/s_addc_u32 ->
# s_swappc_b64 idiom, and fadd returns with s_setpc_b64 s[30:31]. reloc_probe inserts an empty
# snippet at the entry of each function in RELOC_FUNCS (default: the kernel), so Dyninst
# relocates them and nothing else changes: no calls, no hostcall runtime. The kernel must still
# compute C == A + B.
#
# Relocated, the getpc idiom must still reach fadd, and the s_swappc_b64 (and, with fadd in
# RELOC_FUNCS, its s_setpc_b64) must be kept. Master asserts when asked to instrument a device
# function (AmdgpuPointHandler::maximizeSgprAllocationIfKernel), hence the kernel-only default.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/env.sh"

MUTATEE="${RELOC_MUTATEE:-vaddcall}"   # another mutatee from $MUTATEES, e.g. vaddinreg
EXE="$MUTATEES/$MUTATEE"
FUNCS=(${RELOC_FUNCS:-_Z8vaddcallPfPKfS1_i})
GFX="${TARGET##*--}"; GFX="${GFX%%:*}"
RUN="$ROOT/experiments/runs/reloc_probe"; rm -rf "$RUN"; mkdir -p "$RUN"

echo ">> build mutator + mutatee ($GFX)"
cmake --build "$MUTATORS" --target reloc_probe >/dev/null
make -C "$MUTATEES" "$MUTATEE" >/dev/null

echo ">> [1] extract the app co"
"$OBJDUMP" --offloading "$EXE" >/dev/null 2>&1
cp -f "$(ls -t "$EXE".0.hipv4*"$GFX"* | head -1)" "$EXE.co"
"$OBJDUMP" -d --no-show-raw-insn "$EXE.co" > "$RUN/orig.dis"
echo "   original: s_getpc_b64=$(grep -c s_getpc_b64 "$RUN/orig.dis") s_swappc_b64=$(grep -c s_swappc_b64 "$RUN/orig.dis") s_setpc_b64=$(grep -c s_setpc_b64 "$RUN/orig.dis")"

echo ">> [2] relocate ${FUNCS[*]}"
if ! DYNINST_DEBUG_RELOC=1 "$MUTATORS/reloc_probe" "$EXE.co" "$EXE.reloc.co" "${FUNCS[@]}" > "$RUN/mutate.log" 2>&1; then
  grep -E '^reloc_probe|Assertion|assert|Abort|Segmentation' "$RUN/mutate.log" | head -5 | sed 's/^/   /'
  echo "   FAIL: the rewrite did not complete (see $RUN/mutate.log)"; exit 1
fi
grep -E '^reloc_probe' "$RUN/mutate.log" | sed 's/^/   /'
"$OBJDUMP" -d --no-show-raw-insn "$EXE.reloc.co" > "$RUN/reloc.dis"
echo "   rewritten: s_getpc_b64=$(grep -c s_getpc_b64 "$RUN/reloc.dis") s_swappc_b64=$(grep -c s_swappc_b64 "$RUN/reloc.dis") s_setpc_b64=$(grep -c s_setpc_b64 "$RUN/reloc.dis")"

echo ">> [3] run the relocated co"
cp -f "$EXE.reloc.co" "$EXE.reloc.synced.co"
python3 "$TOOLS/sync_note_from_kd.py" "$EXE.reloc.synced.co" >/dev/null
printf '' > "$RUN/empty.host"
"$BUNDLER" --type=o --targets=host-x86_64-unknown-linux-gnu-,$TARGET \
  --input="$RUN/empty.host" --input="$EXE.reloc.synced.co" --output="$RUN/reloc.bundle" 2>/dev/null
(cd "$RUN" && timeout 120 env \
  HOSTCALL_ORIG_CO="$EXE.co" HOSTCALL_INST_CO="$EXE.reloc.synced.co" \
  HOSTCALL_LIB="$RUNTIME_LIB" HOSTCALL_BUNDLE="$RUN/reloc.bundle" \
  ROCR_VISIBLE_DEVICES=1 $(hc_inject) "$EXE" > "$RUN/run.log" 2>&1 || echo "   exit $?")
grep -iE 'PASSED|FAILED|fault|illegal|abort' "$RUN/run.log" | head -5 | sed 's/^/   /' || true
if grep -q PASSED "$RUN/run.log" && ! grep -qiE 'fault|illegal' "$RUN/run.log"; then
  echo "   PASS: the relocated code computes C = A + B"; exit 0
fi
echo "   FAIL: see $RUN/run.log"; exit 1
