#!/bin/sh
set -eu
cd "$(dirname "$0")"
: "${CT2_SOURCE:?set CT2_SOURCE to pinned CTranslate2 checkout}"
: "${CT2_BUILD:?set CT2_BUILD to completed CTranslate2 macOS Ninja build}"
: "${MODEL:?set MODEL to local converted tiny.en directory}"
export CT2_SOURCE CT2_BUILD MODEL HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export DATA="${DATA:-$PWD}"
PY="${PY:-python3}"
if [ ! -d "$DATA/audio" ]; then
    "$PY" select_speech.py "${LIBRI:?set LIBRI to test-clean.tar.gz when audio/ is absent}"
fi
"$PY" patch.py "$CT2_SOURCE"
"$PY" link.py stock rolling network paired noswap
"$PY" prepare.py
"$PY" trial.py >trials.jsonl
"$PY" app.py >app.jsonl
"$PY" capture.py
c++ -O3 -std=c++17 validate.cpp -o validate
./validate >kernel-first.jsonl
./validate >kernel.jsonl
"$PY" trial.py >trials-repeat.jsonl
"$PY" report.py
c++ -std=c++17 -fsanitize=address,undefined -O2 test.cpp -o test
./test
"$PY" release.py
"$PY" link.py rolling-final network-final
"$PY" gtest.py
DYLD_LIBRARY_PATH="$PWD/network-final/ctranslate2" ./gtest '--gtest_filter=*MedianFilter*' "$CT2_SOURCE/tests/data"
"$PY" final_trial.py >final.jsonl
"$PY" finalapp.py >finalapp.jsonl
"$PY" verify.py
