//! Regraft's stand-in for NVIDIA's driver library. See PROTOCOL.md section 8.
//!
//! Skeleton: every call is exported under its final name but refused.

use std::sync::Once;

type CuResult = i32;
const CUDA_ERROR_NOT_SUPPORTED: CuResult = 801;

/// Export calls that are refused, each printing its name the first time.
///
/// The argument list is left out because a refused call never reads its arguments. An implemented
/// call needs its real signature.
macro_rules! refuse {
    ($($name:ident)*) => {$(
        #[no_mangle]
        #[allow(non_snake_case)]
        pub extern "C" fn $name() -> CuResult {
            static ONCE: Once = Once::new();
            ONCE.call_once(|| eprintln!("regraft: unsupported call: {}", stringify!($name)));
            CUDA_ERROR_NOT_SUPPORTED
        }
    )*};
}

// To be implemented. These are the names a CUDA 12.x header compiles to.
refuse! {
    cuInit cuDriverGetVersion cuDeviceGetCount cuDeviceGet cuDeviceGetName
    cuCtxCreate_v2 cuCtxSetCurrent cuCtxDestroy_v2

    cuMemAlloc_v2 cuMemFree_v2 cuMemsetD8_v2 cuMemsetD32_v2
    cuMemcpyHtoD_v2 cuMemcpyDtoH_v2 cuMemcpyDtoD_v2

    cuModuleLoadData cuModuleGetFunction cuLaunchKernel cuModuleUnload

    cuCtxSynchronize cuStreamCreate cuStreamSynchronize cuStreamDestroy_v2
}

// Refused for good. Without an export here, a program that calls one would fail in the dynamic
// linker instead of getting an error, so add the rest of the driver API to this list.
refuse! {
    cuGetProcAddress cuGetProcAddress_v2
}
