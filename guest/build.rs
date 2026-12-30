//! Generates the server side of Virtax's `virtax.init.Guest` service. Its four small messages are written by
//! hand in `src/virtax.rs`, so the build needs no protobuf compiler.

use tonic_build::manual::{Builder, Method, Service};

fn method(name: &str, route: &str) -> Method {
    Method::builder()
        .name(name)
        .route_name(route)
        .input_type(format!("crate::virtax::{route}Request"))
        .output_type(format!("crate::virtax::{route}Answer"))
        .codec_path("tonic_prost::ProstCodec")
        .build()
}

fn main() {
    let guest = Service::builder()
        .name("Guest")
        .package("virtax.init")
        .method(method("configure", "Configure"))
        .method(method("hook", "Hook"))
        .build();
    Builder::new().build_client(false).compile(&[guest]);
    println!("cargo:rerun-if-changed=build.rs");
}
