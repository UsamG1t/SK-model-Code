#!/bin/bash
# Six diagnostic jobs; preserves the completed 30 native timing measurements.
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec bash "$HERE/submit.sh" --profile-only "$@"
