#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum TraceError {
    #[error("The traced device failed.")]
    Device,

    #[error("Reading device memory on the host is not allowed during a capture.")]
    ReadDuringCapture,

    #[error("A capture is already running.")]
    AlreadyCapturing,

    #[error("No capture is running.")]
    NotCapturing,

    #[error("A value of a finished capture was used.")]
    StaleValue,

    #[error("A constant id does not exist.")]
    UnknownConstant,

    #[error("A graph value is missing during execution.")]
    MissingValue,

    #[error("A bound tensor does not match the captured parameter.")]
    ParameterMismatch,
}
