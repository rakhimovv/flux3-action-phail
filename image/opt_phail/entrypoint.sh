#!/bin/sh
# positronic's interpreter runs the session server on 0.0.0.0:8000; it starts flux_backend.py in BFL's
# interpreter on 127.0.0.1:9000 and binds only after the backend has warmed the 80, 160 and 240 text buckets.
exec /positronic/.venv/bin/python -P /opt/phail/flux_server.py droid_3cam \
  --model.flux_python=/opt/flux-action/.venv/bin/python \
  --model.checkpoint="$FLUX_POLICY_REPO" ${FLUX_POLICY_REVISION:+--model.revision="$FLUX_POLICY_REVISION"} \
  ${FLUX_POLICY_SUBFOLDER:+--model.subfolder="$FLUX_POLICY_SUBFOLDER"} "$@"
