#!/usr/bin/env bash
# EXPERIMENT: a device call whose arguments are in s0-s3 ('inreg'), instrumented right before it.
#
# vaddinreg computes C = mix(a, b, c, d, A, B) = A + B * (a + b - c - d) with a + b - c - d == 1,
# through a NON-INLINED call. Its device code is compiled through LLVM IR with 'inreg' on a-d
# (mutatees/vectoradd/Makefile), so the caller puts them in s0-s3 just before s_swappc_b64 and
# the callee reads them there. Instrumentation must treat s0-s3 as live at that call: a probe
# that reused one as a scratch register would change the result.
#
# Checks: (1) Dyninst's liveness reports s0-s3 live before the call (inreg_call_instrument fails
# otherwise); (2) with hc_write_id(1) inserted between the argument set-up and the call, the
# kernel still computes C == A + B (PASSED) and the probe's hostcalls are serviced.
#
# SKIP when this LLVM does not pass the arguments where the callee reads them (ROCm 7.0.2 on
# gfx908: the caller sets s0-s3, mix() reads s4-s7), checked statically and by running the
# uninstrumented inreg code object first.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/env.sh"

KERNEL=_Z9vaddinregPfPKfS1_iiiii
EXE="$MUTATEES/vaddinreg"
CO="$EXE.inreg.co"
GFX="${TARGET##*--}"; GFX="${GFX%%:*}"
RUN="$ROOT/experiments/runs/inreg_call"; rm -rf "$RUN"; mkdir -p "$RUN"

echo ">> build runtime + mutator + mutatee ($GFX)"
make -C "$ROOT/runtime/device" >/dev/null
cmake --build "$MUTATORS" --target inreg_call_instrument >/dev/null
make -C "$MUTATEES" vaddinreg vaddinreg.inreg.co >/dev/null 2>&1

echo ">> [1] extract the app co (the one HIP registers) and check the inreg co"
"$OBJDUMP" --offloading "$EXE" >/dev/null 2>&1
cp -f "$(ls -t "$EXE".0.hipv4*"$GFX"* | head -1)" "$EXE.co"
"$OBJDUMP" -d --no-show-raw-insn "$CO" > "$RUN/inreg.dis"
NCALL=$(grep -c s_swappc_b64 "$RUN/inreg.dis" || true)
SET=$(sed -n '/<_Z9vaddinreg/,/s_swappc_b64/p' "$RUN/inreg.dis" | grep -cE 's_mov_b32 s[0-3],' || true)
READ=$(sed -n '/<mix>:/,/s_setpc_b64/p' "$RUN/inreg.dis" | grep -cE ', s[0-3]( |$)' || true)
echo "   calls=$NCALL  s0-s3 set before the call=$SET  mix() reads of s0-s3=$READ"
[ "$NCALL" -gt 0 ] && [ "$SET" -gt 0 ] || { echo "   FAIL: no call with arguments in s0-s3 in $CO"; exit 1; }

# run <co> <tag>: run the app with <co> substituted for its own code object.
run() {
  local co="$1" tag="$2"
  printf '' > "$RUN/empty.host"
  "$BUNDLER" --type=o --targets=host-x86_64-unknown-linux-gnu-,$TARGET \
    --input="$RUN/empty.host" --input="$co" --output="$RUN/$tag.bundle" 2>/dev/null
  (cd "$RUN" && env \
    HOSTCALL_ORIG_CO="$EXE.co" HOSTCALL_INST_CO="$co" \
    HOSTCALL_LIB="$RUNTIME_LIB" HOSTCALL_BUNDLE="$RUN/$tag.bundle" \
    ROCR_VISIBLE_DEVICES=1 $(hc_inject) "$EXE" > "$RUN/$tag.log" 2>&1 || true)
  grep -iE 'PASSED|FAILED|serviced|fault|illegal' "$RUN/$tag.log" | sed 's/^/   /' || true
  grep -q PASSED "$RUN/$tag.log" && ! grep -qiE 'fault|illegal' "$RUN/$tag.log"
}

echo ">> [2] baseline: the uninstrumented inreg co"
if ! run "$CO" baseline; then
  if [ "$READ" -eq 0 ]; then
    echo "   SKIP: on $GFX this compiler passes the arguments in s0-s3 but mix() does not read them there"
    exit 0
  fi
  echo "   FAIL: the uninstrumented inreg co does not compute C = A + B (see $RUN/baseline.log)"; exit 1
fi
[ "$READ" -gt 0 ] || { echo "   FAIL: baseline passes but mix() does not read s0-s3; the test would be vacuous"; exit 1; }

echo ">> [3] liveness check + probe before the call"
"$MUTATORS/inreg_call_instrument" "$CO" "$EXE.inreg.inst.co" "$KERNEL" "$RUNTIME_LIB" > "$RUN/mutate.log" 2>&1 \
  || { cat "$RUN/mutate.log"; echo "   FAIL: liveness or instrumentation (see above)"; exit 1; }
grep -E '^inreg_call:|^wrote' "$RUN/mutate.log" | sed 's/^/   /'

echo ">> [4] sync .note; expand_args (+1 kernarg for the per-wave buffer); bake stride"
cp -f "$EXE.inreg.inst.co" "$EXE.inreg.inst.synced.co"
python3 "$TOOLS/sync_note_from_kd.py" "$EXE.inreg.inst.synced.co" >/dev/null
STRIDE=$("$OBJDUMP" -d "$EXE.inreg.inst.synced.co" 2>/dev/null | grep -oE 's_mulk_i32 s[0-9]+, 0x[0-9a-f]+' | head -1 | grep -oE '0x[0-9a-f]+' || true)
STRIDE=$((${STRIDE:-0})); [ "$STRIDE" -gt 0 ] || STRIDE=4096
python3 "$TOOLS/expand_args.py" "$EXE.inreg.inst.synced.co" --kernel "$KERNEL" --count 1 >/dev/null
"$ROCM/lib/llvm/bin/llvm-objcopy" --add-symbol "__dyninst_pw_stride=${STRIDE},global" "$EXE.inreg.inst.synced.co"

echo ">> [5] run the instrumented co under ${HC_INJECTOR:-preload}"
if run "$EXE.inreg.inst.synced.co" inst && grep -q serviced "$RUN/inst.log"; then
  echo "   PASS: inreg arguments in s0-s3 survive a probe right before the call (C = A + B)"; exit 0
fi
echo "   FAIL: see $RUN/inst.log and $RUN/mutate.log"; exit 1
