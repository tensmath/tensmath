# Checks to run before every commit. `make check` runs them all, and any warning counts as an error.
#
#   fmt      the code is formatted with rustfmt
#   ascii    comments and Markdown hold ASCII characters only (COMMENTING.md)
#   clippy   clippy and the crate's lints (see [lints] in Cargo.toml) pass
#   doc      the API docs build, with no broken links and no missing docs
#   test     the tests pass: every fast path gives its reference's bits on the CPU the tests run on. Built twice,
#            plainly and optimised: the optimised build is the one a program runs, and the compiler arranges its
#            arithmetic differently
#
# The AVX2 code is compiled and tested on x86-64 only and the NEON code on AArch64 only: a change to either needs
# `make check` on a machine of that kind.
#
# `make targets` is not part of `check`: it lints the library as built for the other kinds of processor and system
# (the plain definitions, with none of the AVX2 or NEON code, and Windows), which finds what only they compile or
# leave unused. It needs their toolchain targets (`rustup target add ...`).

#
# `make asan` is not part of `check` either: it runs the tests under AddressSanitizer, which stops at a read or a
# write outside a buffer, for the `unsafe` code (the loads and stores of the AVX2 or NEON kernels of the machine it
# runs on). It needs a nightly toolchain (`rustup toolchain install nightly`), and builds into its own directory.

.PHONY: check fmt ascii clippy doc test targets asan

check: fmt ascii clippy doc test

TARGETS = aarch64-unknown-linux-gnu armv7-unknown-linux-gnueabihf i686-unknown-linux-gnu riscv64gc-unknown-linux-gnu \
	s390x-unknown-linux-gnu wasm32-unknown-unknown x86_64-pc-windows-msvc

targets:
	set -e; for t in $(TARGETS); do cargo clippy --target $$t --all-targets -- -D warnings; done

fmt:
	cargo fmt --all -- --check

# A non-ASCII byte after a comment marker on a line of source, or anywhere in a Markdown file, is refused: the lines
# are printed. String literals and data files are not looked at (COMMENTING.md, "ASCII only").
ascii:
	@! git ls-files '*.rs' '*.cu' '*.cuh' | LC_ALL=C xargs grep -n '//.*[^[:print:][:space:]]' /dev/null
	@! git ls-files '*.py' '*.sh' '*.yml' '*.toml' Makefile | LC_ALL=C xargs grep -n '#.*[^[:print:][:space:]]' /dev/null
	@! git ls-files '*.md' | LC_ALL=C xargs grep -n '[^[:print:][:space:]]' /dev/null

clippy:
	cargo clippy --all-targets -- -D warnings

doc:
	RUSTDOCFLAGS="-D warnings" cargo doc --no-deps

test:
	cargo test
	cargo test --release

# The sanitizer wants the target named, which keeps it out of build scripts: the host's, as rustc reports it.
asan:
	RUSTFLAGS="-Zsanitizer=address" CARGO_TARGET_DIR=target/asan \
		cargo +nightly test --target `rustc -vV | sed -n 's/^host: //p'` --lib --tests
