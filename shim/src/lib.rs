//! Regraft's stand-in for NVIDIA's driver library. See PROTOCOL.md section 8.
//!
//! This file holds the exported calls. They check arguments and handles, then pass the work to
//! [`session::Session`].

mod config;
mod connection;
mod gate;
mod log;
mod memory;
mod mirror;
mod ptx;
mod refused;
mod session;

use config::Config;
use regraft_proto::{Message, MAX_PTX};
use session::Session;
use std::cell::Cell;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::io::Write;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Mutex;

/// `CUresult` values.
mod cu {
    pub const SUCCESS: i32 = 0;
    pub const INVALID_VALUE: i32 = 1;
    pub const OUT_OF_MEMORY: i32 = 2;
    pub const NOT_INITIALIZED: i32 = 3;
    pub const INVALID_DEVICE: i32 = 101;
    pub const INVALID_IMAGE: i32 = 200;
    pub const INVALID_CONTEXT: i32 = 201;
    pub const INVALID_HANDLE: i32 = 400;
    pub const NOT_FOUND: i32 = 500;
    pub const NOT_SUPPORTED: i32 = 801;
    pub const UNKNOWN: i32 = 999;
}

/// One line on stderr. Unlike `eprintln!`, it does not panic when stderr is closed. Parts of the line may come from a
/// server, so it must not look like more lines or control the terminal.
fn say(line: &str) {
    let _ = std::io::stderr().write_all(format!("regraft: {}\n", one_line(line)).as_bytes());
}

fn one_line(text: &str) -> String {
    text.replace(char::is_control, " ")
}

/// Refuse something the call list allows but Regraft does not.
fn refuse<T>(what: &str) -> Result<T, i32> {
    say(&format!("not supported: {what}"));
    Err(cu::NOT_SUPPORTED)
}

struct Shim {
    session: Session,
    initialized: bool,
    /// Handles of the one context and the one stream, while they exist.
    context: Option<u64>,
    stream: Option<u64>,
    handles: u64,
}

enum Library {
    New,
    Ready(Box<Shim>),
    /// The settings are unusable, or Regraft itself failed.
    Broken,
}

static LIBRARY: Mutex<Library> = Mutex::new(Library::New);
static OWNER: AtomicU32 = AtomicU32::new(0);

thread_local! {
    /// CUDA keeps the current context per thread.
    static CURRENT: Cell<u64> = const { Cell::new(0) };
}

// Handles are numbers that no valid pointer can equal, so that a mix-up is always noticed.
const CONTEXT_TAG: u64 = 0xC0DE_0001 << 32;
const STREAM_TAG: u64 = 0xC0DE_0002 << 32;
// A function is its module's handle plus its kernel index plus 1.
const MODULE_TAG: u64 = 0xA << 60;
const MODULE_SHIFT: u32 = 24;

fn module_handle(id: u32) -> u64 {
    MODULE_TAG | (id as u64) << MODULE_SHIFT
}

/// Split a module or function handle into module ID and the low bits.
fn split_handle(handle: u64) -> Option<(u32, u64)> {
    (handle >> 60 == MODULE_TAG >> 60).then_some(())?;
    let id = (handle & !MODULE_TAG) >> MODULE_SHIFT;
    Some((u32::try_from(id).ok()?, handle & ((1 << MODULE_SHIFT) - 1)))
}

impl Shim {
    fn require_context(&self) -> Result<(), i32> {
        match self.context {
            Some(c) if CURRENT.get() == c => Ok(()),
            _ => Err(cu::INVALID_CONTEXT),
        }
    }

    fn check_stream(&self, stream: u64) -> Result<(), i32> {
        // 0, 1 and 2 are CUDA's default streams. Regraft runs everything in one order, so all are the same.
        match stream <= 2 || self.stream == Some(stream) {
            true => Ok(()),
            false => Err(cu::INVALID_HANDLE),
        }
    }

    fn check_range(&self, addr: u64, len: u64) -> Result<(), i32> {
        self.session.memory.contains(addr, len).then_some(()).ok_or(cu::INVALID_VALUE)
    }

    fn new_handle(&mut self, tag: u64) -> u64 {
        self.handles += 1;
        tag | self.handles
    }
}

/// Run a call that works before `cuInit`.
fn early(f: impl FnOnce(&mut Shim) -> Result<(), i32>) -> c_int {
    let run = std::panic::AssertUnwindSafe(|| {
        let pid = std::process::id();
        // Like CUDA itself, Regraft does not work in a child made by fork().
        if OWNER.compare_exchange(0, pid, Ordering::Relaxed, Ordering::Relaxed).is_err_and(|owner| owner != pid) {
            return Err(cu::NOT_INITIALIZED);
        }
        let mut library = LIBRARY.lock().map_err(|_| cu::UNKNOWN)?;
        if matches!(*library, Library::New) {
            *library = match Config::from_env() {
                Ok(config) => Library::Ready(Box::new(Shim {
                    session: Session::new(config),
                    initialized: false,
                    context: None,
                    stream: None,
                    handles: 0,
                })),
                Err(why) => {
                    say(&format!("stopped: NO_SERVER: {why}"));
                    Library::Broken
                }
            };
        }
        let Library::Ready(shim) = &mut *library else { return Err(cu::UNKNOWN) };
        shim.session.check()?;
        f(shim)
    });
    match std::panic::catch_unwind(run) {
        Ok(Ok(())) => cu::SUCCESS,
        Ok(Err(code)) => code,
        // The lock is now poisoned, so every later call fails too.
        Err(_) => {
            say("stopped: PROTOCOL_BUG: internal fault in the shim");
            cu::UNKNOWN
        }
    }
}

fn call(f: impl FnOnce(&mut Shim) -> Result<(), i32>) -> c_int {
    early(|s| if s.initialized { f(s) } else { Err(cu::NOT_INITIALIZED) })
}

/// Run a call that also needs the current context.
fn work(f: impl FnOnce(&mut Shim) -> Result<(), i32>) -> c_int {
    call(|s| s.require_context().and_then(|()| f(s)))
}

/// # Safety
/// `out` is null or valid for writing.
unsafe fn give<T>(out: *mut T, value: T) -> Result<(), i32> {
    if out.is_null() {
        return Err(cu::INVALID_VALUE);
    }
    unsafe { out.write(value) };
    Ok(())
}

fn need<T>(p: *const T) -> Result<(), i32> {
    (!p.is_null()).then_some(()).ok_or(cu::INVALID_VALUE)
}

/// Export functions with C names and signatures. Every pointer comes from the program, which
/// promises what NVIDIA's documentation of the call asks for.
macro_rules! export {
    ($(fn $name:ident($($arg:ident: $type:ty),* $(,)?) $body:expr)*) => {$(
        #[no_mangle]
        #[allow(non_snake_case, clippy::missing_safety_doc)]
        pub unsafe extern "C" fn $name($($arg: $type),*) -> c_int {
            #[allow(unused_unsafe)]
            unsafe { $body }
        }
    )*};
}

// Setup
export! {
    fn cuInit(flags: c_uint) early(|s| {
        if flags != 0 {
            return Err(cu::INVALID_VALUE);
        }
        s.initialized = true;
        Ok(())
    })

    fn cuDriverGetVersion(version: *mut c_int) early(|s| {
        need(version)?;
        give(version, s.session.identity()?.cuda_version as c_int)
    })

    fn cuDeviceGetCount(count: *mut c_int) call(|_| give(count, 1))

    fn cuDeviceGet(device: *mut c_int, ordinal: c_int) call(|_| match ordinal {
        0 => give(device, 0),
        _ => Err(cu::INVALID_DEVICE),
    })

    fn cuDeviceGetName(name: *mut c_char, len: c_int, device: c_int) call(|s| {
        need(name)?;
        if len <= 0 {
            return Err(cu::INVALID_VALUE);
        }
        if device != 0 {
            return Err(cu::INVALID_DEVICE);
        }
        let gpu = s.session.identity()?.gpu;
        let n = gpu.len().min(len as usize - 1);
        std::ptr::copy_nonoverlapping(gpu.as_ptr().cast(), name, n);
        name.add(n).write(0);
        Ok(())
    })

    fn cuCtxCreate_v2(context: *mut u64, flags: c_uint, device: c_int) call(|s| {
        need(context)?;
        if device != 0 {
            return Err(cu::INVALID_DEVICE);
        }
        // The low bits choose how the CPU waits, which means nothing here.
        if flags & !7 != 0 {
            return refuse("these context flags");
        }
        if s.context.is_some() {
            return refuse("a second context");
        }
        let handle = s.new_handle(CONTEXT_TAG);
        s.context = Some(handle);
        CURRENT.set(handle);
        give(context, handle)
    })

    fn cuCtxSetCurrent(context: u64) call(|s| {
        if context != 0 && s.context != Some(context) {
            return Err(cu::INVALID_CONTEXT);
        }
        CURRENT.set(context);
        Ok(())
    })

    fn cuCtxDestroy_v2(context: u64) call(|s| {
        if context == 0 || s.context != Some(context) {
            return Err(cu::INVALID_CONTEXT);
        }
        s.context = None;
        s.stream = None;
        s.session.memory.free_all();
        for id in s.session.modules.keys().copied().collect::<Vec<_>>() {
            s.session.unload(id);
        }
        if CURRENT.get() == context {
            CURRENT.set(0);
        }
        Ok(())
    })
}

// Memory
export! {
    fn cuMemAlloc_v2(address: *mut u64, size: usize) work(|s| {
        need(address)?;
        if size == 0 {
            return Err(cu::INVALID_VALUE);
        }
        give(address, s.session.memory.alloc(size as u64).ok_or(cu::OUT_OF_MEMORY)?)
    })

    fn cuMemFree_v2(address: u64) work(|s| {
        // Like free(), CUDA accepts null.
        match address == 0 || s.session.memory.free(address) {
            true => Ok(()),
            false => Err(cu::INVALID_VALUE),
        }
    })

    fn cuMemsetD8_v2(address: u64, value: u8, count: usize) work(|s| fill(s, address, value as u32, 1, count))

    fn cuMemsetD32_v2(address: u64, value: c_uint, count: usize) work(|s| fill(s, address, value, 4, count))

    fn cuMemcpyHtoD_v2(to: u64, from: *const c_void, len: usize) work(|s| {
        if len == 0 {
            return Ok(());
        }
        need(from)?;
        s.check_range(to, len as u64)?;
        s.session.write(to, std::slice::from_raw_parts(from.cast(), len))
    })

    fn cuMemcpyDtoH_v2(to: *mut c_void, from: u64, len: usize) work(|s| {
        if len == 0 {
            return Ok(());
        }
        need(to)?;
        s.check_range(from, len as u64)?;
        let data = s.session.read(from, len as u64)?;
        std::ptr::copy_nonoverlapping(data.as_ptr(), to.cast(), len);
        Ok(())
    })

    fn cuMemcpyDtoD_v2(to: u64, from: u64, len: usize) work(|s| {
        let len = len as u64;
        if len == 0 {
            return Ok(());
        }
        s.check_range(to, len)?;
        s.check_range(from, len)?;
        if to.abs_diff(from) < len {
            return Err(cu::INVALID_VALUE);
        }
        s.session.run(&Message::Copy { dst: to, src: from, len })
    })
}

fn fill(s: &mut Shim, addr: u64, value: u32, width: u32, count: usize) -> Result<(), i32> {
    if count == 0 {
        return Ok(());
    }
    let len = (count as u64).checked_mul(width as u64).ok_or(cu::INVALID_VALUE)?;
    if !addr.is_multiple_of(width as u64) {
        return Err(cu::INVALID_VALUE);
    }
    s.check_range(addr, len)?;
    s.session.run(&Message::Set { addr, count: count as u64, value, width })
}

// Programs
export! {
    fn cuModuleLoadData(module: *mut u64, image: *const c_void) work(|s| {
        need(module)?;
        need(image)?;
        let ptx = read_ptx(image.cast())?;
        give(module, module_handle(s.session.load(ptx)?))
    })

    fn cuModuleGetFunction(function: *mut u64, module: u64, name: *const c_char) work(|s| {
        need(function)?;
        need(name)?;
        let Some((id, 0)) = split_handle(module) else { return Err(cu::INVALID_HANDLE) };
        let found = s.session.modules.get(&id).filter(|m| !m.unloaded).ok_or(cu::INVALID_HANDLE)?;
        let name = CStr::from_ptr(name).to_bytes();
        let index = found.kernels.iter().position(|k| k.name.as_bytes() == name).ok_or(cu::NOT_FOUND)?;
        if !found.checked[index] {
            return refuse("a kernel whose arguments Regraft cannot read from the PTX");
        }
        give(function, module + index as u64 + 1)
    })

    fn cuModuleUnload(module: u64) work(|s| match split_handle(module) {
        Some((id, 0)) if s.session.modules.get(&id).is_some_and(|m| !m.unloaded) => {
            s.session.unload(id);
            Ok(())
        }
        _ => Err(cu::INVALID_HANDLE),
    })

    fn cuLaunchKernel(
        function: u64,
        grid_x: c_uint,
        grid_y: c_uint,
        grid_z: c_uint,
        block_x: c_uint,
        block_y: c_uint,
        block_z: c_uint,
        shared_bytes: c_uint,
        stream: u64,
        params: *const *const c_void,
        extra: *const *const c_void,
    ) work(|s| {
        let Some((module, low @ 1..)) = split_handle(function) else { return Err(cu::INVALID_HANDLE) };
        let index = low as usize - 1;
        let found = s.session.modules.get(&module).filter(|m| !m.unloaded);
        // cuModuleGetFunction gives out no handle for a kernel whose argument sizes are not checked, but a program could
        // make one up.
        let found = found.filter(|m| m.checked.get(index) == Some(&true));
        let kernel = found.and_then(|m| m.kernels.get(index)).ok_or(cu::INVALID_HANDLE)?;
        s.check_stream(stream)?;
        let (grid, block) = ([grid_x, grid_y, grid_z], [block_x, block_y, block_z]);
        if grid.contains(&0) || block.contains(&0) {
            return Err(cu::INVALID_VALUE);
        }
        if !extra.is_null() {
            return refuse("kernel arguments through `extra`");
        }
        if !kernel.args.is_empty() {
            need(params)?;
        }
        let mut args = vec![0; kernel.args_len as usize];
        for (i, &(offset, size)) in kernel.args.iter().enumerate() {
            let value = *params.add(i);
            need(value)?;
            let place = &mut args[offset as usize..][..size as usize];
            std::ptr::copy_nonoverlapping(value.cast(), place.as_mut_ptr(), place.len());
        }
        s.session.run(&Message::Run { module, kernel: index as u32, grid, block, shared_bytes, args })
    })
}

/// Copy a PTX program, which has no length and ends with a zero byte. Compiled images may hold zero
/// bytes anywhere, so they are recognised by their first bytes and refused.
///
/// # Safety
/// `image` points to a PTX text or to one of the image formats CUDA accepts.
unsafe fn read_ptx(image: *const u8) -> Result<Vec<u8>, i32> {
    for i in 0..4 {
        match unsafe { *image.add(i) } {
            0 => return Err(cu::INVALID_IMAGE),
            b'\t' | b'\n' | b'\r' | b' '..=b'~' => {}
            _ => return refuse("a compiled GPU program. Regraft needs PTX text"),
        }
    }
    let len = unsafe { libc::strnlen(image.cast(), MAX_PTX + 1) };
    if len > MAX_PTX {
        return refuse("a PTX program over 16 MiB");
    }
    Ok(unsafe { std::slice::from_raw_parts(image, len) }.to_vec())
}

// Waiting
export! {
    fn cuCtxSynchronize() work(|s| s.session.sync())

    fn cuStreamCreate(stream: *mut u64, flags: c_uint) work(|s| {
        need(stream)?;
        if flags > 1 {
            return Err(cu::INVALID_VALUE);
        }
        if s.stream.is_some() {
            return refuse("a second stream");
        }
        let handle = s.new_handle(STREAM_TAG);
        s.stream = Some(handle);
        give(stream, handle)
    })

    fn cuStreamSynchronize(stream: u64) work(|s| {
        s.check_stream(stream)?;
        s.session.sync()
    })

    fn cuStreamDestroy_v2(stream: u64) work(|s| {
        if stream == 0 || s.stream != Some(stream) {
            return Err(cu::INVALID_HANDLE);
        }
        s.stream = None;
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use regraft_proto::Kernel;
    use std::sync::Arc;

    #[test]
    fn a_server_cannot_add_lines_or_control_the_terminal() {
        assert_eq!(one_line("x\nregraft: stopped\x1b[2J\u{9b}2J\x07"), "x regraft: stopped [2J 2J ");
    }

    #[test]
    fn a_made_up_handle_launches_no_unchecked_kernel() {
        #[allow(deprecated)]
        let provider = Arc::new(rustls::crypto::ring::default_provider());
        let tls = rustls::ClientConfig::builder_with_provider(provider)
            .with_protocol_versions(&[&rustls::version::TLS13])
            .unwrap()
            .with_root_certificates(rustls::RootCertStore::empty())
            .with_no_client_auth();
        let run_dir = std::env::temp_dir().join(format!("regraft-shim-{}-run", std::process::id()));
        let mut session = Session::new(Config {
            servers: Vec::new(),
            tls: config::Tls::for_test(tls),
            secret: [0; 32].into(),
            log_limit: 1 << 20,
            log_on: true,
            checkpoint_age: None,
            standby: false,
            run_dir: run_dir.clone(),
        });
        let kernel = |name: &str| Kernel { name: name.into(), args_len: 8, args: vec![(0, 8)] };
        let module = session::Module::for_test(vec![kernel("a"), kernel("b")], vec![true, false]);
        session.modules.insert(1, module);
        let context = Some(CONTEXT_TAG | 1);
        *LIBRARY.lock().unwrap() =
            Library::Ready(Box::new(Shim { session, initialized: true, context, stream: None, handles: 1 }));
        CURRENT.set(CONTEXT_TAG | 1);

        let none = std::ptr::null();
        // SAFETY: a null `params` is never read.
        let launch =
            |index| unsafe { cuLaunchKernel(module_handle(1) + index + 1, 1, 1, 1, 1, 1, 1, 0, 0, none, none.cast()) };
        // The first launch gets as far as its missing arguments.
        assert_eq!(launch(0), cu::INVALID_VALUE);
        assert_eq!(launch(1), cu::INVALID_HANDLE);
        assert_eq!(launch(2), cu::INVALID_HANDLE);
        let mut function = 0;
        // SAFETY: valid pointers.
        let got = unsafe { cuModuleGetFunction(&mut function, module_handle(1), c"b".as_ptr()) };
        assert_eq!(got, cu::NOT_SUPPORTED);
        let _ = std::fs::remove_dir_all(run_dir);
    }
}
