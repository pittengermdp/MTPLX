//! `mtplx bench` without a model: what the Python CLI's benchmark actions
//! compute, ported so that `mtplx-rs bench` answers as `mtplx bench` does.
//!
//! The contract tests in `tests/contract.rs` replay Python's own answers,
//! recorded by `rust/tools/contract/bench/record.py` into
//! `tests/fixtures/python/`.

pub mod aime;
pub mod aime_report;
pub mod aime_run;
pub mod compare;
pub mod declared;
pub mod envelope;
pub mod http;
pub mod jsoncheck;
pub mod pyjson;
pub mod pytext;
pub mod run;
pub mod serve;
pub mod suite;
pub mod validators;
