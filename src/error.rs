//! # Errors
//!
//! Almost nothing here can fail: a kernel is given slices and fills a slice. What can be refused is a request for
//! arithmetic the library does not have (a format with no decoder, bytes that are not a whole number of blocks, a
//! mode's name it does not know), and that is this module's one error.

use std::fmt;

/// Why a computation was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// There is no arithmetic here for what was asked. Nothing was computed.
    Unsupported {
        /// What is not supported, and why where that helps.
        detail: String,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Unsupported { detail } => write!(f, "not supported: {detail}"),
        }
    }
}

impl std::error::Error for Error {}

/// A result whose error is this library's [`Error`].
pub type Result<T> = std::result::Result<T, Error>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_message_says_what_is_not_supported() {
        let error = Error::Unsupported { detail: "x".into() };
        assert_eq!(error.to_string(), "not supported: x");
    }
}
