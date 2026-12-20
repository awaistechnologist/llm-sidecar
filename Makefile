# Working on llm-sidecar itself. To just use it: pipx install llm-sidecar
.PHONY: setup dev test doctor install-service uninstall-service install-omlx-service uninstall-omlx-service

setup:
	uv sync --extra dev

dev:
	uv run --extra dev llm-sidecar serve

test:
	uv run --extra dev pytest -q

doctor:
	uv run --extra dev llm-sidecar doctor

# A background service cannot read ~/Documents and the like on macOS, so it is
# run from an installed copy, not from this checkout.
install-service:
	pipx install --force .
	llm-sidecar service install

uninstall-service:
	llm-sidecar service uninstall

install-omlx-service:
	scripts/omlx-service.sh install

uninstall-omlx-service:
	scripts/omlx-service.sh uninstall
