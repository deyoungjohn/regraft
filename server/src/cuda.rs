//! Dynamic loading of `libcuda.so.1` and `libnvidia-ml.so.1`, plus arena reservation.
//!
//! No CUDA SDK or GPU is required at build time.

use libc::{c_char, c_int, c_uint, c_ulonglong, c_void};
use regraft_proto::{ARENA_BASE, ARENA_LEN, MIN_CUDA_VERSION};
use std::ffi::{CStr, CString};
use std::ptr;

pub type CUresult = c_uint;
pub type CUdevice = c_int;
pub type CUdeviceptr = u64;
pub type CUcontext = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUmemGenericAllocationHandle = c_ulonglong;

pub const CUDA_SUCCESS: CUresult = 0;

const CU_MEM_ALLOCATION_TYPE_PINNED: c_uint = 1;
const CU_MEM_HANDLE_TYPE_NONE: c_uint = 0;
const CU_MEM_LOCATION_TYPE_DEVICE: c_uint = 1;
const CU_MEM_ALLOC_GRANULARITY_MINIMUM: c_uint = 0;
const CU_MEM_ACCESS_FLAGS_PROT_READWRITE: c_uint = 3;

const NVML_SUCCESS: c_uint = 0;
const NVML_DRIVER_VERSION_BUF: c_uint = 80;

#[repr(C)]
#[derive(Clone, Copy)]
struct CUmemLocation {
    kind: c_uint,
    id: c_int,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CUmemAllocationProp {
    kind: c_uint,
    requested_handle_types: c_uint,
    location: CUmemLocation,
    win32_handle_meta_data: *mut c_void,
    alloc_flags: [u8; 8],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CUmemAccessDesc {
    location: CUmemLocation,
    flags: c_uint,
}

/// Errors that can happen while setting up the GPU and arena before the TLS handshake.
#[derive(Debug)]
pub enum SetupError {
    /// No usable GPU, missing driver/NVML, or CUDA older than 12.4.
    NoGpu(String),
    /// Could not reserve the arena at the exact requested base address.
    WrongAddress(String),
}

pub struct GpuContext {
    _cuda_lib: *mut c_void,
    pub cuda_version: u32,
    pub gpu_name: String,
    pub driver_version: String,
    pub arena_base: u64,
    pub arena_len: u64,
    _stream: CUstream,
    _ctx: CUcontext,
    _handle: CUmemGenericAllocationHandle,
}

struct CudaFns {
    cu_init: unsafe extern "C" fn(c_uint) -> CUresult,
    cu_driver_get_version: unsafe extern "C" fn(*mut c_int) -> CUresult,
    cu_device_get_count: unsafe extern "C" fn(*mut c_int) -> CUresult,
    cu_device_get: unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult,
    cu_device_get_name: unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> CUresult,
    cu_ctx_create: unsafe extern "C" fn(*mut CUcontext, c_uint, CUdevice) -> CUresult,
    cu_stream_create: unsafe extern "C" fn(*mut CUstream, c_uint) -> CUresult,
    cu_stream_synchronize: unsafe extern "C" fn(CUstream) -> CUresult,
    cu_mem_get_allocation_granularity: unsafe extern "C" fn(*mut usize, *const CUmemAllocationProp, c_uint) -> CUresult,
    cu_mem_address_reserve: unsafe extern "C" fn(*mut CUdeviceptr, usize, usize, CUdeviceptr, c_ulonglong) -> CUresult,
    cu_mem_address_free: unsafe extern "C" fn(CUdeviceptr, usize) -> CUresult,
    cu_mem_create: unsafe extern "C" fn(
        *mut CUmemGenericAllocationHandle,
        usize,
        *const CUmemAllocationProp,
        c_ulonglong,
    ) -> CUresult,
    cu_mem_map: unsafe extern "C" fn(CUdeviceptr, usize, usize, CUmemGenericAllocationHandle, c_ulonglong) -> CUresult,
    cu_mem_set_access: unsafe extern "C" fn(CUdeviceptr, usize, *const CUmemAccessDesc, usize) -> CUresult,
    cu_memset_d8: unsafe extern "C" fn(CUdeviceptr, u8, usize) -> CUresult,
    cu_ctx_synchronize: unsafe extern "C" fn() -> CUresult,
}

unsafe fn load_sym<T>(handle: *mut c_void, name: &str) -> Result<T, String> {
    let cname = CString::new(name).map_err(|_| format!("invalid symbol name {name}"))?;
    let sym = libc::dlsym(handle, cname.as_ptr());
    if sym.is_null() {
        return Err(format!("missing symbol {name}"));
    }
    Ok(std::mem::transmute_copy(&sym))
}

fn dlopen_lib(name: &str) -> Result<*mut c_void, String> {
    let cname = CString::new(name).map_err(|_| format!("invalid library name {name}"))?;
    let handle = unsafe { libc::dlopen(cname.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
    if handle.is_null() {
        let err = unsafe {
            let p = libc::dlerror();
            if p.is_null() {
                "unknown dlopen error".to_owned()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        };
        return Err(format!("cannot load {name}: {err}"));
    }
    Ok(handle)
}

/// Read the NVIDIA driver version (e.g. `580.82.07`) from NVML.
fn read_nvml_driver_version() -> Result<String, String> {
    let handle = dlopen_lib("libnvidia-ml.so.1")?;
    let result = unsafe {
        let init: unsafe extern "C" fn() -> c_uint =
            load_sym(handle, "nvmlInit_v2").or_else(|_| load_sym(handle, "nvmlInit"))?;
        let get_ver: unsafe extern "C" fn(*mut c_char, c_uint) -> c_uint =
            load_sym(handle, "nvmlSystemGetDriverVersion")?;
        let shutdown: Result<unsafe extern "C" fn() -> c_uint, _> = load_sym(handle, "nvmlShutdown");

        let rc = init();
        if rc != NVML_SUCCESS {
            return Err(format!("nvmlInit failed with code {rc}"));
        }
        let mut buf = [0u8; NVML_DRIVER_VERSION_BUF as usize];
        let rc = get_ver(buf.as_mut_ptr() as *mut c_char, NVML_DRIVER_VERSION_BUF);
        if let Ok(sh) = shutdown {
            let _ = sh();
        }
        if rc != NVML_SUCCESS {
            return Err(format!("nvmlSystemGetDriverVersion failed with code {rc}"));
        }
        let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        let ver = String::from_utf8_lossy(&buf[..end]).trim().to_owned();
        if ver.is_empty() {
            return Err("nvmlSystemGetDriverVersion returned an empty string".into());
        }
        Ok(ver)
    };
    unsafe {
        libc::dlclose(handle);
    }
    result
}

impl GpuContext {
    /// Initialise CUDA, check version >= 12.4, read GPU name and NVML driver version,
    /// reserve 256 MiB at `0x300000000000`, map it, set RW access, and zero it.
    pub fn setup_and_reserve() -> Result<Self, SetupError> {
        let driver_version = read_nvml_driver_version().map_err(SetupError::NoGpu)?;

        let lib = dlopen_lib("libcuda.so.1").map_err(SetupError::NoGpu)?;
        let fns = unsafe {
            CudaFns {
                cu_init: load_sym(lib, "cuInit").map_err(SetupError::NoGpu)?,
                cu_driver_get_version: load_sym(lib, "cuDriverGetVersion").map_err(SetupError::NoGpu)?,
                cu_device_get_count: load_sym(lib, "cuDeviceGetCount").map_err(SetupError::NoGpu)?,
                cu_device_get: load_sym(lib, "cuDeviceGet").map_err(SetupError::NoGpu)?,
                cu_device_get_name: load_sym(lib, "cuDeviceGetName").map_err(SetupError::NoGpu)?,
                cu_ctx_create: load_sym(lib, "cuCtxCreate_v2").map_err(SetupError::NoGpu)?,
                cu_stream_create: load_sym(lib, "cuStreamCreate").map_err(SetupError::NoGpu)?,
                cu_stream_synchronize: load_sym(lib, "cuStreamSynchronize").map_err(SetupError::NoGpu)?,
                cu_mem_get_allocation_granularity: load_sym(lib, "cuMemGetAllocationGranularity")
                    .map_err(SetupError::NoGpu)?,
                cu_mem_address_reserve: load_sym(lib, "cuMemAddressReserve").map_err(SetupError::NoGpu)?,
                cu_mem_address_free: load_sym(lib, "cuMemAddressFree").map_err(SetupError::NoGpu)?,
                cu_mem_create: load_sym(lib, "cuMemCreate").map_err(SetupError::NoGpu)?,
                cu_mem_map: load_sym(lib, "cuMemMap").map_err(SetupError::NoGpu)?,
                cu_mem_set_access: load_sym(lib, "cuMemSetAccess").map_err(SetupError::NoGpu)?,
                cu_memset_d8: load_sym(lib, "cuMemsetD8_v2").map_err(SetupError::NoGpu)?,
                cu_ctx_synchronize: load_sym(lib, "cuCtxSynchronize").map_err(SetupError::NoGpu)?,
            }
        };

        unsafe {
            let rc = (fns.cu_init)(0);
            if rc != CUDA_SUCCESS {
                return Err(SetupError::NoGpu(format!("cuInit failed: {rc}")));
            }

            let mut cuda_ver: c_int = 0;
            let rc = (fns.cu_driver_get_version)(&mut cuda_ver);
            if rc != CUDA_SUCCESS {
                return Err(SetupError::NoGpu(format!("cuDriverGetVersion failed: {rc}")));
            }
            if cuda_ver < 0 || (cuda_ver as u32) < MIN_CUDA_VERSION {
                return Err(SetupError::NoGpu(format!(
                    "CUDA version {cuda_ver} is older than required {MIN_CUDA_VERSION}"
                )));
            }

            let mut count: c_int = 0;
            let rc = (fns.cu_device_get_count)(&mut count);
            if rc != CUDA_SUCCESS || count < 1 {
                return Err(SetupError::NoGpu(format!("no CUDA device available (rc={rc}, count={count})")));
            }

            let mut dev: CUdevice = 0;
            let rc = (fns.cu_device_get)(&mut dev, 0);
            if rc != CUDA_SUCCESS {
                return Err(SetupError::NoGpu(format!("cuDeviceGet failed: {rc}")));
            }

            let mut name_buf = [0u8; 256];
            let rc = (fns.cu_device_get_name)(name_buf.as_mut_ptr() as *mut c_char, name_buf.len() as c_int, dev);
            if rc != CUDA_SUCCESS {
                return Err(SetupError::NoGpu(format!("cuDeviceGetName failed: {rc}")));
            }
            let end = name_buf.iter().position(|&b| b == 0).unwrap_or(name_buf.len());
            let gpu_name = String::from_utf8_lossy(&name_buf[..end]).trim().to_owned();

            let mut ctx: CUcontext = ptr::null_mut();
            let rc = (fns.cu_ctx_create)(&mut ctx, 0, dev);
            if rc != CUDA_SUCCESS {
                return Err(SetupError::NoGpu(format!("cuCtxCreate_v2 failed: {rc}")));
            }

            let mut stream: CUstream = ptr::null_mut();
            let rc = (fns.cu_stream_create)(&mut stream, 0);
            if rc != CUDA_SUCCESS {
                return Err(SetupError::NoGpu(format!("cuStreamCreate failed: {rc}")));
            }

            let prop = CUmemAllocationProp {
                kind: CU_MEM_ALLOCATION_TYPE_PINNED,
                requested_handle_types: CU_MEM_HANDLE_TYPE_NONE,
                location: CUmemLocation { kind: CU_MEM_LOCATION_TYPE_DEVICE, id: dev },
                win32_handle_meta_data: ptr::null_mut(),
                alloc_flags: [0; 8],
            };

            let mut granularity: usize = 0;
            let rc = (fns.cu_mem_get_allocation_granularity)(&mut granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
            if rc != CUDA_SUCCESS {
                return Err(SetupError::NoGpu(format!("cuMemGetAllocationGranularity failed: {rc}")));
            }
            let arena_len = ARENA_LEN as usize;
            if granularity == 0 || !arena_len.is_multiple_of(granularity) {
                return Err(SetupError::NoGpu(format!(
                    "arena length {arena_len} is not a multiple of allocation granularity {granularity}"
                )));
            }

            let mut ptr_got: CUdeviceptr = 0;
            let rc = (fns.cu_mem_address_reserve)(&mut ptr_got, arena_len, granularity, ARENA_BASE, 0);
            if rc != CUDA_SUCCESS {
                return Err(SetupError::WrongAddress(format!("cuMemAddressReserve failed with code {rc}")));
            }
            if ptr_got != ARENA_BASE {
                let _ = (fns.cu_mem_address_free)(ptr_got, arena_len);
                return Err(SetupError::WrongAddress(format!("wanted {ARENA_BASE:#x}, got {ptr_got:#x}")));
            }

            let mut alloc_handle: CUmemGenericAllocationHandle = 0;
            let rc = (fns.cu_mem_create)(&mut alloc_handle, arena_len, &prop, 0);
            if rc != CUDA_SUCCESS {
                let _ = (fns.cu_mem_address_free)(ptr_got, arena_len);
                return Err(SetupError::NoGpu(format!("cuMemCreate failed: {rc}")));
            }

            let rc = (fns.cu_mem_map)(ptr_got, arena_len, 0, alloc_handle, 0);
            if rc != CUDA_SUCCESS {
                return Err(SetupError::NoGpu(format!("cuMemMap failed: {rc}")));
            }

            let access = CUmemAccessDesc {
                location: CUmemLocation { kind: CU_MEM_LOCATION_TYPE_DEVICE, id: dev },
                flags: CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
            };
            let rc = (fns.cu_mem_set_access)(ptr_got, arena_len, &access, 1);
            if rc != CUDA_SUCCESS {
                return Err(SetupError::NoGpu(format!("cuMemSetAccess failed: {rc}")));
            }

            // Clear the whole arena to zero before sending WELCOME (PROTOCOL.md section 3).
            let rc = (fns.cu_memset_d8)(ptr_got, 0, arena_len);
            if rc != CUDA_SUCCESS {
                return Err(SetupError::NoGpu(format!("cuMemsetD8_v2 failed while clearing arena: {rc}")));
            }
            let rc = (fns.cu_ctx_synchronize)();
            if rc != CUDA_SUCCESS {
                return Err(SetupError::NoGpu(format!("cuCtxSynchronize failed while clearing arena: {rc}")));
            }
            let rc = (fns.cu_stream_synchronize)(stream);
            if rc != CUDA_SUCCESS {
                return Err(SetupError::NoGpu(format!("cuStreamSynchronize failed: {rc}")));
            }

            Ok(Self {
                _cuda_lib: lib,
                cuda_version: cuda_ver as u32,
                gpu_name,
                driver_version,
                arena_base: ptr_got,
                arena_len: ARENA_LEN,
                _stream: stream,
                _ctx: ctx,
                _handle: alloc_handle,
            })
        }
    }
}
