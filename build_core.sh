#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
R267="$HERE/Gemini_Revision_R267_ZeroDefect_and_Q1Pivot/Gemini_Results"
CSRC="$R267/c_src"
BIN="$R267/bin"
mkdir -p "$BIN"
CC="${CC:-cc}"

# Override MPFR_CFLAGS/MPFR_LIBS or FLINT_CFLAGS/FLINT_LIBS for custom installs.
if [[ -z "${MPFR_CFLAGS:-}" ]]; then
  if command -v pkg-config >/dev/null 2>&1 && pkg-config --exists mpfr; then
    MPFR_CFLAGS="$(pkg-config --cflags mpfr)"
    MPFR_LIBS="$(pkg-config --libs mpfr)"
  else
    MPFR_CFLAGS=""
    MPFR_LIBS="-lmpfr -lgmp"
  fi
fi
MPFR_LIBS="${MPFR_LIBS:--lmpfr -lgmp}"
if [[ -z "${FLINT_CFLAGS:-}" ]]; then
  if command -v pkg-config >/dev/null 2>&1 && pkg-config --exists flint; then
    FLINT_CFLAGS="$(pkg-config --cflags flint)"
    FLINT_LIBS="$(pkg-config --libs flint)"
  else
    FLINT_CFLAGS=""
    FLINT_LIBS="-lflint -lmpfr -lgmp"
  fi
fi
FLINT_LIBS="${FLINT_LIBS:--lflint -lmpfr -lgmp}"

# Intentionally split pkg-config/compiler flag strings into shell words.
read -r -a MPFR_CFLAGS_ARR <<< "$MPFR_CFLAGS"
read -r -a MPFR_LIBS_ARR <<< "$MPFR_LIBS"
read -r -a FLINT_CFLAGS_ARR <<< "$FLINT_CFLAGS"
read -r -a FLINT_LIBS_ARR <<< "$FLINT_LIBS"

"$CC" -O3 -Wall -Wextra -shared -fPIC -frounding-math -ffp-contract=off \
  "${MPFR_CFLAGS_ARR[@]}" -I"$CSRC" "$CSRC/r267_verifier.c" \
  "${MPFR_LIBS_ARR[@]}" -lm -o "$BIN/libr267_verifier.so"
"$CC" -O3 -Wall -Wextra -shared -fPIC -frounding-math -ffp-contract=off \
  "${MPFR_CFLAGS_ARR[@]}" -I"$CSRC" "$CSRC/r267_multidim_verifier.c" \
  "${MPFR_LIBS_ARR[@]}" -lm -o "$BIN/libr267_multidim_verifier.so"
"$CC" -O3 -Wall -Wextra -shared -fPIC -I"$CSRC" \
  "$CSRC/r267_point_eval_helper.c" -lm -o "$BIN/libr267_point_eval.so"
"$CC" -O3 -Wall -Wextra -shared -fPIC -frounding-math -ffp-contract=off \
  "${FLINT_CFLAGS_ARR[@]}" -I"$CSRC" "$CSRC/r267_arb_verifier.c" \
  "${FLINT_LIBS_ARR[@]}" -lm -o "$BIN/libr267_arb_verifier.so"

echo "Built R267 native libraries into $BIN"
