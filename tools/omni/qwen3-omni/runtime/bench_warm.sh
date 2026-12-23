#!/bin/sh
set -eu
umask 077
ulimit -c 0
unset PYTHONOPTIMIZE PYTHONPATH
H=$(CDPATH='' cd -P "$(dirname "$0")" && pwd)
export HOME="$H" TMPDIR="$H"
exec python3 -B "$H/measure.py" "$@"
