#!/bin/bash
# New independent 30 timing + 6 profile series, reuses the existing build.
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec bash "$HERE/submit.sh" --cuda-only "$@"
