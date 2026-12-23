.PHONY: setup install test test-offline test-live demo cleanup

# Install the locked dependencies into .venv.
setup:
	uv sync --locked

# Install the b2-video-labels command from this checkout, available from any directory.
install:
	uv tool install --editable .

# Offline tests (no credentials), then the tests against real B2 (skipped without credentials).
test: test-offline test-live

# Offline tests: a local S3 server, real Ray, test doubles for the models. What CI runs.
test-offline:
	uv run --locked pytest

# Against real B2: both buckets, the real models, interruption and resume, delivery, cleanup.
test-live:
	uv run --locked pytest -m live

# Upload the example clips, label them, write a release and deliver it; prints the label summary,
# the delivery receipt and the throughput report, and the cleanup command for its prefix.
# Writes under PREFIX, else B2_SAMPLE_ROOT, else a fresh ray-data-b2-batch-inference/<timestamp>/.
DEMO_PREFIX = $(or $(PREFIX),$(B2_SAMPLE_ROOT))
demo:
	uv run --locked b2-video-labels demo $(if $(DEMO_PREFIX),--prefix "$(DEMO_PREFIX)")

# Remove what the demo or a run wrote under PREFIX, in both buckets: make cleanup PREFIX=...
cleanup:
	@test -n "$(PREFIX)" || { echo "usage: make cleanup PREFIX=<prefix printed by the demo>"; exit 2; }
	uv run --locked b2-video-labels cleanup --prefix "$(PREFIX)"
