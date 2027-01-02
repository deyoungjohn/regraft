//! Dynamic loading of `libcuda.so.1` and `libnvidia-ml.so.1`, arena reservation, and GPU execution.
//!
//! No CUDA SDK or GPU is required at build time.

use libc::{c_char, c_int, c_uint, c_ulonglong, c_void};
use regraft_proto::{Kernel, ARENA_BASE, ARENA_LEN, MAX_ARGS, MIN_CUDA_VERSION};
use std::ffi::{CStr, CString};
use std::ptr;

pub type CUresult = c_uint;
pub type CUdevice = c_int;
pub type CUdeviceptr = u64;
pub type CUcontext = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUevent = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUmemGenericAllocationHandle = c_ulonglong;

pub const CUDA_SUCCESS: CUresult = 0;
pub const CUDA_ERROR_INVALID_VALUE: CUresult = 1;
pub const CUDA_ERROR_NOT_READY: CUresult = 600;

const CU_EVENT_DISABLE_TIMING: c_uint = 0x2;
const CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS: c_uint = 88;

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

/// Errors that can happen while setting up the GPU and arena, before `WELCOME`.
#[derive(Debug)]
pub enum SetupError {
    /// No usable GPU, missing driver/NVML, or CUDA older than 12.4.
    NoGpu(String),
    /// Could not reserve the arena at the exact requested base address.
    WrongAddress(String),
}

pub struct LoadedKernel {
    pub func: CUfunction,
    pub args_len: u32,
    pub args: Vec<(u32, u32)>,
}

pub struct LoadedModule {
    _handle: CUmodule,
    pub kernels: Vec<LoadedKernel>,
}

/// Page-locked host buffer allocated with `cuMemAllocHost_v2` so `cuMemcpyHtoDAsync_v2`
/// never blocks waiting for earlier stream work.
pub struct PinnedBuf {
    ptr: *mut u8,
    cap: usize,
}

impl PinnedBuf {
    pub fn as_ptr(&self) -> *const c_void {
        self.ptr as *const c_void
    }

    pub fn write_from(&mut self, data: &[u8]) {
        assert!(data.len() <= self.cap);
        unsafe {
            ptr::copy_nonoverlapping(data.as_ptr(), self.ptr, data.len());
        }
    }
}

pub struct GpuContext {
    _cuda_lib: *mut c_void,
    fns: CudaFns,
    pub cuda_version: u32,
    pub gpu_name: String,
    pub driver_version: String,
    /// GPU code can read and write all memory of this process, not only the arena. True on Linux with HMM.
    pub reaches_host_memory: bool,
    pub arena_base: u64,
    pub arena_len: u64,
    stream: CUstream,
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
    cu_ctx_synchronize: unsafe extern "C" fn() -> CUresult,
    cu_stream_create: unsafe extern "C" fn(*mut CUstream, c_uint) -> CUresult,
    cu_stream_synchronize: unsafe extern "C" fn(CUstream) -> CUresult,
    cu_stream_query: unsafe extern "C" fn(CUstream) -> CUresult,
    cu_event_create: unsafe extern "C" fn(*mut CUevent, c_uint) -> CUresult,
    cu_event_destroy: unsafe extern "C" fn(CUevent) -> CUresult,
    cu_event_record: unsafe extern "C" fn(CUevent, CUstream) -> CUresult,
    cu_event_query: unsafe extern "C" fn(CUevent) -> CUresult,
    cu_mem_alloc_host: unsafe extern "C" fn(*mut *mut c_void, usize) -> CUresult,
    cu_mem_free_host: unsafe extern "C" fn(*mut c_void) -> CUresult,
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
    cu_memset_d8_async: unsafe extern "C" fn(CUdeviceptr, u8, usize, CUstream) -> CUresult,
    cu_memset_d32_async: unsafe extern "C" fn(CUdeviceptr, c_uint, usize, CUstream) -> CUresult,
    cu_memcpy_htod_async: unsafe extern "C" fn(CUdeviceptr, *const c_void, usize, CUstream) -> CUresult,
    cu_memcpy_dtoh: unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> CUresult,
    cu_memcpy_dtod_async: unsafe extern "C" fn(CUdeviceptr, CUdeviceptr, usize, CUstream) -> CUresult,
    cu_module_load_data: unsafe extern "C" fn(*mut CUmodule, *const c_void) -> CUresult,
    cu_module_unload: unsafe extern "C" fn(CUmodule) -> CUresult,
    cu_module_get_function_count: unsafe extern "C" fn(*mut c_uint, CUmodule) -> CUresult,
    cu_module_enumerate_functions: unsafe extern "C" fn(*mut CUfunction, c_uint, CUmodule) -> CUresult,
    cu_func_get_name: unsafe extern "C" fn(*mut *const c_char, CUfunction) -> CUresult,
    cu_func_get_param_info: unsafe extern "C" fn(CUfunction, usize, *mut usize, *mut usize) -> CUresult,
    cu_launch_kernel: unsafe extern "C" fn(
        CUfunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CUstream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CUresult,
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
                cu_ctx_synchronize: load_sym(lib, "cuCtxSynchronize").map_err(SetupError::NoGpu)?,
                cu_stream_create: load_sym(lib, "cuStreamCreate").map_err(SetupError::NoGpu)?,
                cu_stream_synchronize: load_sym(lib, "cuStreamSynchronize").map_err(SetupError::NoGpu)?,
                cu_stream_query: load_sym(lib, "cuStreamQuery").map_err(SetupError::NoGpu)?,
                cu_event_create: load_sym(lib, "cuEventCreate").map_err(SetupError::NoGpu)?,
                cu_event_destroy: load_sym(lib, "cuEventDestroy_v2").map_err(SetupError::NoGpu)?,
                cu_event_record: load_sym(lib, "cuEventRecord").map_err(SetupError::NoGpu)?,
                cu_event_query: load_sym(lib, "cuEventQuery").map_err(SetupError::NoGpu)?,
                cu_mem_alloc_host: load_sym(lib, "cuMemAllocHost_v2").map_err(SetupError::NoGpu)?,
                cu_mem_free_host: load_sym(lib, "cuMemFreeHost").map_err(SetupError::NoGpu)?,
                cu_mem_get_allocation_granularity: load_sym(lib, "cuMemGetAllocationGranularity")
                    .map_err(SetupError::NoGpu)?,
                cu_mem_address_reserve: load_sym(lib, "cuMemAddressReserve").map_err(SetupError::NoGpu)?,
                cu_mem_address_free: load_sym(lib, "cuMemAddressFree").map_err(SetupError::NoGpu)?,
                cu_mem_create: load_sym(lib, "cuMemCreate").map_err(SetupError::NoGpu)?,
                cu_mem_map: load_sym(lib, "cuMemMap").map_err(SetupError::NoGpu)?,
                cu_mem_set_access: load_sym(lib, "cuMemSetAccess").map_err(SetupError::NoGpu)?,
                cu_memset_d8: load_sym(lib, "cuMemsetD8_v2").map_err(SetupError::NoGpu)?,
                cu_memset_d8_async: load_sym(lib, "cuMemsetD8Async").map_err(SetupError::NoGpu)?,
                cu_memset_d32_async: load_sym(lib, "cuMemsetD32Async").map_err(SetupError::NoGpu)?,
                cu_memcpy_htod_async: load_sym(lib, "cuMemcpyHtoDAsync_v2").map_err(SetupError::NoGpu)?,
                cu_memcpy_dtoh: load_sym(lib, "cuMemcpyDtoH_v2").map_err(SetupError::NoGpu)?,
                cu_memcpy_dtod_async: load_sym(lib, "cuMemcpyDtoDAsync_v2").map_err(SetupError::NoGpu)?,
                cu_module_load_data: load_sym(lib, "cuModuleLoadData").map_err(SetupError::NoGpu)?,
                cu_module_unload: load_sym(lib, "cuModuleUnload").map_err(SetupError::NoGpu)?,
                cu_module_get_function_count: load_sym(lib, "cuModuleGetFunctionCount").map_err(SetupError::NoGpu)?,
                cu_module_enumerate_functions: load_sym(lib, "cuModuleEnumerateFunctions")
                    .map_err(SetupError::NoGpu)?,
                cu_func_get_name: load_sym(lib, "cuFuncGetName").map_err(SetupError::NoGpu)?,
                cu_func_get_param_info: load_sym(lib, "cuFuncGetParamInfo").map_err(SetupError::NoGpu)?,
                cu_launch_kernel: load_sym(lib, "cuLaunchKernel").map_err(SetupError::NoGpu)?,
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

            // Only asked to warn about it, so a driver without this call is fine.
            type GetAttribute = unsafe extern "C" fn(*mut c_int, c_uint, CUdevice) -> CUresult;
            let mut pageable: c_int = 0;
            if let Ok(get) = load_sym::<GetAttribute>(lib, "cuDeviceGetAttribute") {
                if get(&mut pageable, CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS, dev) != CUDA_SUCCESS {
                    pageable = 0;
                }
            }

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
                fns,
                cuda_version: cuda_ver as u32,
                gpu_name,
                driver_version,
                reaches_host_memory: pageable != 0,
                arena_base: ptr_got,
                arena_len: ARENA_LEN,
                stream,
                _ctx: ctx,
                _handle: alloc_handle,
            })
        }
    }

    /// Check that `[addr, addr + len)` is non-empty and lies inside the arena.
    pub fn check_range(&self, addr: u64, len: u64) -> Result<(), String> {
        if len == 0 {
            return Err("address range is empty".into());
        }
        let end = addr.checked_add(len).ok_or_else(|| "address range overflows u64".to_owned())?;
        let arena_end = self.arena_base + self.arena_len;
        if addr < self.arena_base || end > arena_end {
            return Err(format!(
                "range [{addr:#x}, {end:#x}) is outside arena [{:#x}, {arena_end:#x})",
                self.arena_base
            ));
        }
        Ok(())
    }

    pub fn create_event(&self) -> Result<CUevent, CUresult> {
        let mut ev: CUevent = ptr::null_mut();
        let rc = unsafe { (self.fns.cu_event_create)(&mut ev, CU_EVENT_DISABLE_TIMING) };
        if rc == CUDA_SUCCESS {
            Ok(ev)
        } else {
            Err(rc)
        }
    }

    pub fn destroy_event(&self, ev: CUevent) {
        unsafe {
            let _ = (self.fns.cu_event_destroy)(ev);
        }
    }

    pub fn record_event(&self, ev: CUevent) -> Result<(), CUresult> {
        let rc = unsafe { (self.fns.cu_event_record)(ev, self.stream) };
        if rc == CUDA_SUCCESS {
            Ok(())
        } else {
            Err(rc)
        }
    }

    pub fn event_query(&self, ev: CUevent) -> Result<(), CUresult> {
        let rc = unsafe { (self.fns.cu_event_query)(ev) };
        if rc == CUDA_SUCCESS {
            Ok(())
        } else {
            Err(rc)
        }
    }

    pub fn alloc_pinned(&self, size: usize) -> Result<PinnedBuf, CUresult> {
        let mut p: *mut c_void = ptr::null_mut();
        let rc = unsafe { (self.fns.cu_mem_alloc_host)(&mut p, size) };
        if rc == CUDA_SUCCESS {
            Ok(PinnedBuf { ptr: p as *mut u8, cap: size })
        } else {
            Err(rc)
        }
    }

    #[allow(dead_code)]
    pub fn free_pinned(&self, buf: PinnedBuf) {
        unsafe {
            let _ = (self.fns.cu_mem_free_host)(buf.ptr as *mut c_void);
        }
    }

    /// Load a PTX module and enumerate its kernels sorted by name bytes.
    pub fn load_module(&self, ptx: &[u8]) -> Result<(LoadedModule, Vec<Kernel>), CUresult> {
        let mut ptx_z = Vec::with_capacity(ptx.len() + 1);
        ptx_z.extend_from_slice(ptx);
        ptx_z.push(0);

        unsafe {
            let mut module: CUmodule = ptr::null_mut();
            let rc = (self.fns.cu_module_load_data)(&mut module, ptx_z.as_ptr() as *const c_void);
            if rc != CUDA_SUCCESS {
                return Err(rc);
            }

            let res = self.inspect_module(module);
            match res {
                Ok((loaded_kernels, proto_kernels)) => {
                    Ok((LoadedModule { _handle: module, kernels: loaded_kernels }, proto_kernels))
                }
                Err(rc) => {
                    let _ = (self.fns.cu_module_unload)(module);
                    Err(rc)
                }
            }
        }
    }

    unsafe fn inspect_module(&self, module: CUmodule) -> Result<(Vec<LoadedKernel>, Vec<Kernel>), CUresult> {
        let mut count: c_uint = 0;
        let rc = (self.fns.cu_module_get_function_count)(&mut count, module);
        if rc != CUDA_SUCCESS {
            return Err(rc);
        }

        let mut funcs = vec![ptr::null_mut(); count as usize];
        if count > 0 {
            let rc = (self.fns.cu_module_enumerate_functions)(funcs.as_mut_ptr(), count, module);
            if rc != CUDA_SUCCESS {
                return Err(rc);
            }
        }

        let mut entries: Vec<(String, LoadedKernel, Kernel)> = Vec::with_capacity(funcs.len());
        for func in funcs {
            let mut name_ptr: *const c_char = ptr::null();
            let rc = (self.fns.cu_func_get_name)(&mut name_ptr, func);
            if rc != CUDA_SUCCESS || name_ptr.is_null() {
                return Err(if rc != CUDA_SUCCESS { rc } else { CUDA_ERROR_INVALID_VALUE });
            }
            let name = CStr::from_ptr(name_ptr).to_string_lossy().into_owned();

            let mut args: Vec<(u32, u32)> = Vec::new();
            let mut args_len: u32 = 0;
            let mut idx: usize = 0;
            loop {
                let mut offset: usize = 0;
                let mut size: usize = 0;
                let rc = (self.fns.cu_func_get_param_info)(func, idx, &mut offset, &mut size);
                if rc == CUDA_ERROR_INVALID_VALUE {
                    break;
                }
                if rc != CUDA_SUCCESS {
                    return Err(rc);
                }
                let off32 = u32::try_from(offset).map_err(|_| CUDA_ERROR_INVALID_VALUE)?;
                let sz32 = u32::try_from(size).map_err(|_| CUDA_ERROR_INVALID_VALUE)?;
                let end = off32.checked_add(sz32).ok_or(CUDA_ERROR_INVALID_VALUE)?;
                if end as usize > MAX_ARGS {
                    return Err(CUDA_ERROR_INVALID_VALUE);
                }
                args_len = args_len.max(end);
                args.push((off32, sz32));
                idx += 1;
            }

            let proto_k = Kernel { name: name.clone(), args_len, args: args.clone() };
            let loaded_k = LoadedKernel { func, args_len, args };
            entries.push((name, loaded_k, proto_k));
        }

        // PROTOCOL.md section 3: sort kernels by the bytes of their names.
        entries.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));

        let mut loaded_kernels = Vec::with_capacity(entries.len());
        let mut proto_kernels = Vec::with_capacity(entries.len());
        for (_, lk, pk) in entries {
            loaded_kernels.push(lk);
            proto_kernels.push(pk);
        }
        Ok((loaded_kernels, proto_kernels))
    }

    pub fn memset(&self, addr: u64, count: u64, value: u32, width: u32) -> Result<(), CUresult> {
        let rc = unsafe {
            match width {
                1 => (self.fns.cu_memset_d8_async)(addr, value as u8, count as usize, self.stream),
                4 => (self.fns.cu_memset_d32_async)(addr, value, count as usize, self.stream),
                _ => CUDA_ERROR_INVALID_VALUE,
            }
        };
        if rc == CUDA_SUCCESS {
            Ok(())
        } else {
            Err(rc)
        }
    }

    /// Upload `len` bytes from a page-locked `PinnedBuf` asynchronously on the session stream.
    pub fn put_pinned(&self, addr: u64, buf: &PinnedBuf, len: usize) -> Result<(), CUresult> {
        let rc = unsafe { (self.fns.cu_memcpy_htod_async)(addr, buf.as_ptr(), len, self.stream) };
        if rc == CUDA_SUCCESS {
            Ok(())
        } else {
            Err(rc)
        }
    }

    pub fn copy(&self, dst: u64, src: u64, len: u64) -> Result<(), CUresult> {
        let rc = unsafe { (self.fns.cu_memcpy_dtod_async)(dst, src, len as usize, self.stream) };
        if rc == CUDA_SUCCESS {
            Ok(())
        } else {
            Err(rc)
        }
    }

    pub fn launch(
        &self,
        kernel: &LoadedKernel,
        grid: [u32; 3],
        block: [u32; 3],
        shared_bytes: u32,
        args: &[u8],
    ) -> Result<(), CUresult> {
        let mut ptrs: Vec<*mut c_void> =
            kernel.args.iter().map(|&(off, _)| unsafe { args.as_ptr().add(off as usize) as *mut c_void }).collect();
        let params_ptr = if ptrs.is_empty() { ptr::null_mut() } else { ptrs.as_mut_ptr() };
        let rc = unsafe {
            (self.fns.cu_launch_kernel)(
                kernel.func,
                grid[0],
                grid[1],
                grid[2],
                block[0],
                block[1],
                block[2],
                shared_bytes,
                self.stream,
                params_ptr,
                ptr::null_mut(),
            )
        };
        if rc == CUDA_SUCCESS {
            Ok(())
        } else {
            Err(rc)
        }
    }

    /// Non-blocking stream status poll: `Ok(())` if idle, `Err(CUDA_ERROR_NOT_READY)` if busy,
    /// or `Err(rc)` on a fatal CUDA error.
    pub fn stream_query(&self) -> Result<(), CUresult> {
        let rc = unsafe { (self.fns.cu_stream_query)(self.stream) };
        if rc == CUDA_SUCCESS {
            Ok(())
        } else {
            Err(rc)
        }
    }

    /// Copy from device arena into host buffer (caller must ensure the stream is already idle).
    pub fn dtoh(&self, dst: &mut [u8], src: u64) -> Result<(), CUresult> {
        let rc = unsafe { (self.fns.cu_memcpy_dtoh)(dst.as_mut_ptr() as *mut c_void, src, dst.len()) };
        if rc == CUDA_SUCCESS {
            Ok(())
        } else {
            Err(rc)
        }
    }
}
