.PHONY: build linux clean

# Ubuntu 22.04 (glibc 2.35), x86_64. The suffix pins the glibc version zig links against.
LINUX_TARGET := x86_64-unknown-linux-gnu
GLIBC := 2.35

# Native build for this machine.
build:
	cargo build --release

# Cross-compile natively (no Docker, no emulation) -> dist/mail-indexer.
# zig is the C cross-compiler for SQLite, sqlite-vec and ring.
# Needs: brew install zig && cargo install cargo-zigbuild --locked
linux:
	@command -v zig >/dev/null || { echo "zig not found: brew install zig"; exit 1; }
	@command -v cargo-zigbuild >/dev/null || { echo "cargo-zigbuild not found: cargo install cargo-zigbuild --locked"; exit 1; }
	rustup target add $(LINUX_TARGET) >/dev/null 2>&1 || true
	cargo zigbuild --release --locked --target $(LINUX_TARGET).$(GLIBC)
	mkdir -p dist
	cp target/$(LINUX_TARGET)/release/mail-indexer dist/
	@file dist/mail-indexer

clean:
	cargo clean
	rm -rf dist
