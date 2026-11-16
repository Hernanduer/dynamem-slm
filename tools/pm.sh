#!/bin/sh
# Two startup costs matter more than the search itself. A version-manager shim (mise, pyenv, asdf)
# adds about 15 ms, so call the interpreter directly. A script run by path is recompiled on every
# call, about 11 ms, so import it as a module, which reuses __pycache__. -IS skips site and
# environment processing; pm.py is one standard-library file and needs neither.
case $0 in
    */*) dir=${0%/*} ;;
    *) dir=$(dirname "$(command -v "$0")") ;;
esac
[ -f "$dir/pm.py" ] || dir=$(dirname "$(readlink -f "$0")")
py=python3
# /proc stands in for Linux and WSL without a subprocess; on macOS /usr/bin/python3 may be a stub.
[ -d /proc ] && [ -x /usr/bin/python3 ] && py=/usr/bin/python3
exec "$py" -IS -c 'import sys
sys.path.insert(0, sys.argv.pop(1))
import pm
sys.exit(pm.run())' "$dir" "$@"
