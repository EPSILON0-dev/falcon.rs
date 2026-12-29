MODEL := model/Falcon-H1-Tiny-90M-Instruct-Q8_0.gguf
MODEL_URL := https://huggingface.co/tiiuae/Falcon-H1-Tiny-90M-Instruct-GGUF/resolve/main/$(notdir $(MODEL))?download=true
BENCH_ARGS ?= --turbo
NSYS ?= nsys
TARGET_DIR := $(or $(CARGO_TARGET_DIR),target)

.PHONY: build benchmark profile clean download-model

build:
	cargo build --release --locked

benchmark: build download-model
	$(TARGET_DIR)/release/falconrs --benchmark $(BENCH_ARGS)

profile: build download-model
	$(NSYS) profile --trace=cuda --sample=none --cpuctxsw=none --cuda-graph-trace=node \
		--output=$(TARGET_DIR)/falcon-%p --export=sqlite \
		$(TARGET_DIR)/release/falconrs --benchmark $(BENCH_ARGS)

clean:
	cargo clean

download-model:
	@set -eu; \
	for file in '$(MODEL)' '$(MODEL)?download=true'; do \
		if test -s "$$file"; then echo "Using $$file"; exit 0; fi; \
	done; \
	mkdir -p model; \
	tmp=$$(mktemp '$(MODEL).part.XXXXXX'); \
	trap 'rm -f "$$tmp"' EXIT; \
	wget -O "$$tmp" '$(MODEL_URL)'; \
	test "$$(head -c 4 "$$tmp")" = GGUF || { echo "Invalid GGUF download" >&2; exit 1; }; \
	mv "$$tmp" '$(MODEL)'

.PHONY: benchmark-contexts
benchmark-contexts: build download-model
	@set -e; for mode in "" "--full-context"; do \
		for n in 1 64 256; do \
			$(TARGET_DIR)/release/falconrs --benchmark $(BENCH_ARGS) --batch-size $$n $$mode; \
		done; \
	done
