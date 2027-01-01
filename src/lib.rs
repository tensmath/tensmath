//! # tensmath: the CPU arithmetic for running language models, with full-precision or quantised weights
//!
//! What a language model computes on the CPU, below the level of a model: the weights of a model file decoded from the
//! formats they are stored in, dot products and matrix products with them, fast products with activations packed to 8
//! bits, and the other operations of a model's graph, on a thread pool made for them. The library reads no files and
//! knows no model: a caller hands it the bytes of a tensor and the name of their format ([`DTypeId`]).
//!
//! ```text
//!   stored weights (bytes, DTypeId) --> quant, dtype --> f32 values
//!                    |
//!                    +--> linear (StoredRows * activations) --> dot (exact) or packing, packed (fast) --> f32
//!                                              all of it on pool's threads
//! ```
//!
//! ## Every result is defined
//!
//! Each computation here has a definition in plain scalar code: which float32 operations, in which order. Each is
//! stated in the comments of its reference function; where the arithmetic a definition follows leaves an order open,
//! the choice is fixed here and marked `DECISION`. The fast code for a CPU (AVX2 with FMA on x86-64, NEON on
//! AArch64) must give that definition's bits, and a test beside each demands it on the machine it runs on. So a
//! result does not depend on the CPU or the thread count, and a kernel written elsewhere to the same definition (for
//! a GPU, say) can be checked against it value for value.
//!
//! No function of the platform's C library is in any of it: `exp`, `tanh`, `cos`, `sin`, `ln` and powers are
//! defined in [`math`] from IEEE operations, because two systems' libraries round them differently (measured: Linux
//! and macOS gave different last bits in the rotary position tables, and so in a prompt's results, until
//! [`math::sin_cos`] replaced the platform's).
//!
//! The one exception is a result that is not a number. A weight block whose scale is a NaN (no model's is) decodes
//! to NaNs, and which NaN an operation gives for NaN operands, its sign and its payload, is left open by the
//! language: it differs between two builds of the same code. Such a result is a NaN on every path, and its bits are
//! not defined.
//!
//! Two kinds of product with quantised weights are defined ([`linear::Precision`]): the exact one, the decoded
//! weights summed in [`dot`]'s order, and the fast one, integer arithmetic on activations packed to 8-bit
//! blocks.
//!
//! | module | what |
//! |---|---|
//! | [`dtype`] | the list of number formats, their names in model files and their sizes, and any stored format to f32 |
//! | [`quant`] | GGUF's block formats decoded (Q4_0 to IQ1_M, MXFP4, NVFP4) by their definitions, and 22 of them written as the reference encoder writes them (25 with an importance matrix) |
//! | [`dot`] | the dot product and attention's weighted sum, in one fixed order |
//! | [`packing`], [`packed`] | the fast products: activations packed to 8-bit blocks, and integer products with them |
//! | [`linear`] | matrix products of stored weight rows with activations, exact or fast |
//! | [`ops`] | RMS and layer normalisation, GELU and the gated activations, softmax, rotary positions |
//! | [`math`] | `exp`, `tanh`, `sigmoid`, `cos` and `sin`, `ln` and powers, the same bits on every CPU and system |
//! | [`hadamard`] | the transforms of Hadamard-folded weights |
//! | [`pool`] | the thread pool all of it computes on |
//! | [`generated`] | the format list and the block formats' lookup tables, generated: not to be edited by hand |
//! | [`error`] | the one error: arithmetic this library does not have |
//!
//! ## Dependencies
//!
//! `half` (the half-float conversions), `libm` (the error function of the exact GELU) and, on macOS, `libc` (to ask
//! which cores are the faster ones). Nothing else: no BLAS, no build script, no C.
//!
//! ## One CPU's code beside another's
//!
//! A module with CPU-specific code holds the definition, picks an implementation once at run time (the CPU's
//! features are asked, never assumed from the build), and keeps each CPU's code apart: `x86` modules for AVX2,
//! `arm` modules for NEON. A new instruction set is a new module of that kind and a branch in the choice; the
//! tests that compare with the definition then cover it without change.
//!
//! ## Unsafe code
//!
//! The crate denies `unsafe` code, except in the modules below, which allow it where they are declared. Each
//! `unsafe` block in them says why it is sound in a `// SAFETY:` comment, and the API they give is safe. A unit
//! test keeps this list and the modules' permissions the same (only module paths are quoted in it).
//!
//! - `dot` `packed` `packing` `math` `quant::codes` `quant::correct` `quant::simd`: AVX2 and NEON code
//! - `pool`: lending disjoint parts of one buffer to the worker threads, and asking macOS for its kinds of core
//!
//! ## Comments
//!
//! The comments in this crate follow `COMMENTING.md` at the repository root.

#![deny(unsafe_code)]

// The README's example compiles as a doc test, so that it cannot drift from the API.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

#[allow(unsafe_code)]
pub mod dot;
pub mod dtype;
pub mod error;
pub mod generated;
pub mod hadamard;
pub mod linear;
#[allow(unsafe_code)]
pub mod math;
pub mod ops;
#[allow(unsafe_code)]
pub mod packed;
#[allow(unsafe_code)]
pub mod packing;
#[allow(unsafe_code)]
pub mod pool;
pub mod quant;

pub use dtype::{DTypeId, DTypeKind};
pub use error::{Error, Result};

/// What this crate's tests demand of a fast path's result against its definition's, where the data may hold a NaN:
/// the same bits, or a NaN for a NaN (crate docs: a NaN's bits are not defined).
#[cfg(test)]
pub(crate) fn same(got: f32, want: f32) -> bool {
    got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan())
}

/// The modules that allow `unsafe` code are exactly those the crate docs list under "Unsafe code": a module given
/// `#[allow(unsafe_code)]` without being listed, or listed without it, fails this test.
#[cfg(test)]
mod unsafe_modules {
    use std::collections::BTreeSet;
    use std::path::Path;

    /// The module path of `file` under `src`: `a/b.rs` and `a/b/mod.rs` are `a::b`, `lib.rs` the crate root.
    fn module_of(src: &Path, file: &Path) -> Vec<String> {
        let mut parts: Vec<String> = file
            .strip_prefix(src)
            .expect("a file under src")
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect();
        let last = parts.pop().expect("a file name");
        if !matches!(last.as_str(), "mod.rs" | "lib.rs" | "main.rs") {
            parts.push(last.trim_end_matches(".rs").to_string());
        }
        parts
    }

    /// The modules declared under `#[allow(unsafe_code)]` in the files of `dir`, as paths from the crate root.
    fn allowed(src: &Path, dir: &Path, found: &mut BTreeSet<String>) {
        for entry in std::fs::read_dir(dir).expect("a source directory") {
            let path = entry.expect("a directory entry").path();
            if path.is_dir() {
                allowed(src, &path, found);
                continue;
            }
            if path.extension().is_none_or(|e| e != "rs") {
                continue;
            }
            let text = std::fs::read_to_string(&path).expect("a source file");
            let lines: Vec<&str> = text.lines().map(str::trim).collect();
            for (i, line) in lines.iter().enumerate() {
                if *line != "#[allow(unsafe_code)]" {
                    continue;
                }
                // The declaration follows, perhaps after other attributes (a `cfg`).
                let declaration = lines[i + 1..].iter().find(|l| !l.starts_with("#[")).expect("a declaration");
                let name = declaration
                    .split_whitespace()
                    .skip_while(|w| *w != "mod")
                    .nth(1)
                    .unwrap_or_else(|| {
                        panic!("{}: #[allow(unsafe_code)] on {declaration:?}, not a module", path.display())
                    })
                    .trim_end_matches(';');
                let mut module = module_of(src, &path);
                module.push(name.to_string());
                found.insert(module.join("::"));
            }
        }
    }

    #[test]
    fn the_modules_allowed_unsafe_code_are_those_the_docs_list() {
        let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut found = BTreeSet::new();
        allowed(&src, &src, &mut found);
        let docs = std::fs::read_to_string(src.join("lib.rs")).expect("lib.rs");
        let section = docs.split("//! ## Unsafe code").nth(1).expect("an \"Unsafe code\" section");
        let section = section.split("//! ## ").next().unwrap_or(section);
        let listed: BTreeSet<String> = section
            .lines()
            .filter(|l| l.starts_with("//! - "))
            .flat_map(|l| l.split('`').skip(1).step_by(2).map(str::to_string).collect::<Vec<_>>())
            .collect();
        assert_eq!(
            found, listed,
            "the modules with #[allow(unsafe_code)] (left) and those the crate docs list (right)"
        );
    }
}
