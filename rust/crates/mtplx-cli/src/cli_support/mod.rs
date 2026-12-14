//! Plumbing shared by the commands that talk to a running server: the API
//! key (`api_key`) and finding the server (`discover`), as Python's CLI
//! does them.

pub mod api_key;
pub mod discover;
#[cfg(test)]
pub mod test_server;
