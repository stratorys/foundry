// The only module that names concrete backends. Adding a backend adds its
// module, its Cargo feature, one `Backend` variant, its entry in `COMPILED` and
// one arm in `run_on`.

#[cfg(all(feature = "metal", target_os = "macos"))]
pub mod metal;

use std::fmt;
use std::str::FromStr;

use tracing::error;

use crate::nn::{
    Device,
    ProfileMode,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    Metal,
}

const COMPILED: &[Backend] = &[
    #[cfg(all(feature = "metal", target_os = "macos"))]
    Backend::Metal,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum BackendError {
    #[error("Backend is unknown or not compiled in.")]
    Unknown,

    #[error("Creating the device failed.")]
    Open,
}

// Work that needs a device without naming its type. `open_device` creates the
// device when the task needs it, with or without profiling.
pub trait DeviceTask {
    type Output;

    fn run<D: Device>(
        self,
        backend: Backend,
        open_device: impl FnOnce(Option<ProfileMode>) -> Result<D, BackendError>,
    ) -> Self::Output;
}

impl Backend {
    pub fn compiled() -> &'static [Self] { COMPILED }

    pub fn default_compiled() -> Option<Self> { COMPILED.first().copied() }

    pub fn name(self) -> &'static str {
        match self {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal => "metal",
        }
    }
}

impl fmt::Display for Backend {
    fn fmt(
        &self,
        formatter: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

impl FromStr for Backend {
    type Err = BackendError;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        COMPILED
            .iter()
            .copied()
            .find(|backend| backend.name() == name)
            .ok_or_else(|| {
                error!(
                    message = "Backend is unknown or not compiled in.",
                    name,
                    compiled = ?COMPILED.iter().map(|backend| backend.name()).collect::<Vec<&str>>(),
                );
                BackendError::Unknown
            })
    }
}

#[cfg_attr(
    not(all(feature = "metal", target_os = "macos")),
    expect(unused_variables, reason = "no backend is compiled in")
)]
pub fn run_on<T: DeviceTask>(
    backend: Backend,
    task: T,
) -> T::Output {
    match backend {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        Backend::Metal => task.run(backend, open_metal),
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
fn open_metal(profile: Option<ProfileMode>) -> Result<metal::MetalDevice, BackendError> {
    profile
        .map_or_else(metal::MetalDevice::new, metal::MetalDevice::profiled)
        .map_err(|error| {
            error!(message = "Creating the device failed.", backend = "metal", %error);
            BackendError::Open
        })
}

#[cfg(test)]
mod tests {
    use crate::backends::{
        Backend,
        BackendError,
    };

    #[test]
    fn names_parse_back_to_compiled_backends_and_unknown_names_are_rejected() {
        assert_eq!(
            Backend::compiled()
                .iter()
                .map(|backend| backend.name().parse::<Backend>())
                .collect::<Vec<Result<Backend, BackendError>>>(),
            Backend::compiled()
                .iter()
                .copied()
                .map(Ok)
                .collect::<Vec<Result<Backend, BackendError>>>(),
            "every compiled backend parses from its name"
        );
        assert_eq!(
            "no-such-backend".parse::<Backend>(),
            Err(BackendError::Unknown),
            "an unknown name"
        );
        assert_eq!(
            Backend::default_compiled(),
            Backend::compiled().first().copied(),
            "the default is the first compiled backend"
        );
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn metal_is_compiled_in_with_its_feature() {
        assert_eq!(
            "metal".parse::<Backend>(),
            Ok(Backend::Metal),
            "the metal feature compiles the Metal backend"
        );
    }
}
