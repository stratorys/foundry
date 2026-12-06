#[cfg_attr(
    not(target_os = "macos"),
    expect(dead_code, reason = "no device on this platform")
)]
mod cli;

use std::process::ExitCode;

use clap::Parser;
use tracing::{
    Level,
    error,
};
use tracing_subscriber::filter::Targets;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

use crate::cli::{
    Cli,
    execute,
};

fn main() -> ExitCode {
    // Dependencies such as the download client log their internals at info
    // level.
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_target(false)
        .finish()
        .with(
            Targets::new()
                .with_target(env!("CARGO_CRATE_NAME"), Level::INFO)
                .with_default(Level::WARN),
        )
        .init();
    match execute(Cli::parse().command) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            error!(message = "Command failed.", %error);
            ExitCode::FAILURE
        }
    }
}
