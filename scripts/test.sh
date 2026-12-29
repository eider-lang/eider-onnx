#!/bin/sh
# eider-onnx's tests.
#
#   ONNXRUNTIME=/path/to/libonnxruntime.so.1 sh scripts/test.sh
#
# scripts/build.sh, then tests/onnx_test.ei: as it is, under AddressSanitizer and UBSan, and under ThreadSanitizer, each
# compared with tests/onnx_test.out. A sanitizer $CC cannot build for is skipped. The C half is built with the same
# flags; ONNX Runtime itself is not. Last, that `load` turns usage data off (Linux). Exits 1 on a failure, 2 when there
# is no usable toolchain or no ONNX Runtime.
here=$(cd "$(dirname "$0")/.." && pwd -P)
[ -f "$ONNXRUNTIME" ] || { echo "test.sh: set ONNXRUNTIME to ONNX Runtime's shared library" >&2; exit 2; }
ONNXRUNTIME=$(realpath "$ONNXRUNTIME"); export ONNXRUNTIME
sh "$here/scripts/build.sh" || exit $?
. "$here/scripts/env.sh"
cd "$here" || exit 1
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
fail=0
f=tests/onnx_test
flags=$EIDER_CFLAGS
run() { # <name> <sanitizer flags>
  mkdir "$T/$1"
  if [ -n "$2" ]; then
    echo 'int main(void) { return 0; }' > "$T/probe.c"
    { ${CC:-cc} $2 -o "$T/probe" "$T/probe.c" && "$T/probe"; } > /dev/null 2>&1 || { echo "skip $f ($1): ${CC:-cc} cannot build for it"; return; }
  fi
  ${CC:-cc} -std=c11 -D_DEFAULT_SOURCE -Wall -Wextra -Werror -O1 -g $flags $2 -c c/eider_onnx.c -o "$T/$1/o.o" && ${AR:-ar} rcs "$T/$1/libeider_onnx.a" "$T/$1/o.o" || { fail=1; return; }
  if ! (EIDER_CACHE=off EIDER_CFLAGS="$flags -g $2 -L$T/$1"; export EIDER_CACHE EIDER_CFLAGS; ei build $f.ei -o "$T/$1/t") > "$T/log" 2>&1; then
    echo "FAIL $f ($1): build"; cat "$T/log"; fail=1; return
  fi
  got=$(TSAN_OPTIONS="halt_on_error=1 exitcode=66 $TSAN_OPTIONS" UBSAN_OPTIONS="halt_on_error=1" "$T/$1/t" < /dev/null 2>&1)
  if [ "$got" = "$(cat $f.out)" ]; then echo "ok   $f ($1)"; else echo "FAIL $f ($1)"; echo "$got" | diff $f.out - | head -40; fail=1; fi
}
run plain ""
run asan "-fsanitize=address,undefined -fno-sanitize-recover=undefined"
run tsan "-fsanitize=thread"

# ONNX Runtime's usage reporting runs `hostname` when it starts, which the documentation does not promise. So this
# first checks that it does so when it is allowed to, and says `skip` if not.
mkdir "$T/bin"
printf '#!/bin/sh\necho x >> "%s"\necho test\n' "$T/calls" > "$T/bin/hostname"; chmod +x "$T/bin/hostname"
calls() { rm -f "$T/calls"; PATH="$T/bin:$PATH" "$@" "$T/plain/t" > /dev/null 2>&1; [ -f "$T/calls" ]; }
if ! unshare -rn true 2>/dev/null; then echo "skip usage data: no network namespace to try it in"
elif ! calls unshare -rn env ORT_DISABLE_TELEMETRY=0; then echo "skip usage data: this ONNX Runtime shows no sign of it"
elif calls unshare -rn env -u ORT_DISABLE_TELEMETRY; then echo "FAIL usage data is on"; fail=1
else echo "ok   usage data is off"; fi
[ $fail = 0 ] && echo "ALL OK"
exit $fail
