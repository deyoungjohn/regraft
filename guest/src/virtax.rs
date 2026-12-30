//! The contract between a Virtax machine's init and a guest service, `virtax/init/guest.proto` in Virtax 0.1.27.

include!(concat!(env!("OUT_DIR"), "/virtax.init.Guest.rs"));

#[derive(Clone, PartialEq, prost::Message)]
pub struct ConfigureRequest {
    /// JSON text.
    #[prost(string, tag = "1")]
    pub config: String,
    #[prost(string, tag = "2")]
    pub machine: String,
    /// 0 when the service has started, 1 when its config has changed.
    #[prost(int32, tag = "3")]
    pub why: i32,
}

#[derive(Clone, PartialEq, prost::Message)]
pub struct ConfigureAnswer {
    #[prost(bool, tag = "1")]
    pub configured: bool,
}

#[derive(Clone, PartialEq, prost::Message)]
pub struct HookRequest {
    #[prost(enumeration = "Moment", tag = "1")]
    pub moment: i32,
}

#[derive(Clone, PartialEq, prost::Message)]
pub struct HookAnswer {
    #[prost(bool, tag = "1")]
    pub done: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, prost::Enumeration)]
#[repr(i32)]
pub enum Moment {
    BeforeCapture = 0,
    AfterStartFromPoint = 1,
    AfterWake = 2,
}

impl Moment {
    /// The line that tells a shim about it.
    pub fn line(self) -> &'static str {
        match self {
            Self::BeforeCapture => "before-capture",
            Self::AfterStartFromPoint => "after-start-from-point",
            Self::AfterWake => "after-wake",
        }
    }
}
