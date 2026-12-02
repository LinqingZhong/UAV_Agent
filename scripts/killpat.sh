#!/bin/bash
# Kill processes whose command line matches $1, never this script or its caller (pkill -f would match itself over ssh).
for p in $(pgrep -f "$1"); do [ "$p" != "$$" ] && [ "$p" != "$PPID" ] && kill "$p" 2>/dev/null; done; true
