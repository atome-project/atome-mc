// SPDX-License-Identifier: MIT

//! # Driver — `cudarc` dynamic FFI and hardened NVRTC PTX disk cache
//!
//! Mirrors `atome-nuclear/crates/atome-cuda`'s dynamic-loading driver design:
//!
//! - Host-only metadata ([`GpuArch`], [`GpuDeviceInfo`]) and the SHA-256
//!   [`PtxDiskCache`] compile and test cleanly on macOS/Linux/Windows without
//!   any NVIDIA driver or toolkit installed.
//! - Behind `--features cuda`, `CudaRuntime` dynamically probes `libcuda`
//!   and `libnvrtc` via `cudarc` (`dynamic-loading`), failing closed with
//!   [`McError::Launch`] when no driver or GPU is present instead of panicking.
//! - Every NVRTC compilation request unconditionally pins
//!   [`crate::launch::NVRTC_HARDENED_FLAGS`]
//!   (`--std=c++20 --fmad=false --ftz=false --prec-div=true --prec-sqrt=true`)
//!   per `opgraph/NVRTC_FLAGS.md`.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
#[cfg(feature = "cuda")]
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use atome_mc_kernel::error::McError;
use sha2::{Digest, Sha256};

#[cfg(feature = "cuda")]
use crate::launch::{DEFAULT_BLOCK_DIM, KernelDescriptor, ParamKind, kernel_descriptor};
use crate::launch::{KERNEL_SOURCES, NVRTC_HARDENED_FLAGS};

#[cfg(feature = "cuda")]
pub use cudarc::driver::{CudaFunction, CudaModule, CudaSlice, CudaStream};

// - constants section                                                                - //

/// Schema version mixed into every PTX cache SHA-256 key.
const PTX_CACHE_SCHEMA: &str = "atome-mc-ptx-cache-v1";

/// Monotonic intra-process counter giving every atomic temp file a unique name.
static TMP_NONCE: AtomicU64 = AtomicU64::new(0);

// - architecture and provenance section                                              - //

/// CUDA compute capability pair `(major, minor)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuArch {
    /// Compute capability major version (e.g. `12` for Blackwell RTX).
    pub major: i32,
    /// Compute capability minor version (e.g. `0` for `sm_120`).
    pub minor: i32,
}

impl GpuArch {
    /// Blackwell RTX workstation/consumer compute capability (`sm_120`).
    pub const BLACKWELL_RTX: Self = Self {
        major: 12,
        minor: 0,
    };
    /// Hopper datacenter compute capability (`sm_90`).
    pub const HOPPER: Self = Self { major: 9, minor: 0 };
    /// Ada Lovelace compute capability (`sm_89`).
    pub const ADA: Self = Self { major: 8, minor: 9 };
    /// Ampere datacenter compute capability (`sm_80`).
    pub const AMPERE: Self = Self { major: 8, minor: 0 };

    /// Formats the target `sm_{major}{minor}` identifier.
    #[must_use]
    pub fn sm_tag(self) -> String {
        format!("sm_{}{}", self.major, self.minor)
    }

    /// Formats the NVRTC virtual architecture flag.
    #[must_use]
    pub fn nvrtc_arch_flag(self) -> String {
        format!("--gpu-architecture=compute_{}{}", self.major, self.minor)
    }
}

/// Hardware device provenance and ECC status queried at CUDA startup.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuDeviceInfo {
    /// CUDA device ordinal.
    pub ordinal: usize,
    /// Device name reported by the CUDA driver.
    pub name: String,
    /// Dynamically queried compute capability.
    pub arch: GpuArch,
    /// Whether ECC memory protection is enabled on this device.
    pub ecc_enabled: bool,
    /// CUDA driver toolkit version string (or `"dynamic-loading"`).
    pub cuda_version: String,
    /// Total device memory capacity in bytes.
    pub total_vram_bytes: usize,
}

impl GpuDeviceInfo {
    /// Returns a diagnostic warning if ECC memory is disabled.
    #[must_use]
    pub fn ecc_warning(&self) -> Option<String> {
        if self.ecc_enabled {
            None
        } else {
            Some(format!(
                "GPU {} ({}, {}): ECC is DISABLED; enable ECC for long FP64 MC runs",
                self.ordinal,
                self.name,
                self.arch.sm_tag()
            ))
        }
    }
}

// - dynamic library probe section                                                    - //

/// Returns `true` when both `libcuda` and `libnvrtc` can be dynamically loaded
/// via `cudarc` (`--features cuda`). Always returns `false` on CPU-only builds.
#[must_use]
pub fn cuda_libraries_present() -> bool {
    #[cfg(feature = "cuda")]
    {
        // ---------------------------------- UNSAFE ---------------------------------- //
        // SAFETY: `is_culib_present` attempts to `dlopen` `libcuda` and reports
        // availability; it dereferences no pointers and has no preconditions.
        let driver_ok = unsafe { cudarc::driver::sys::is_culib_present() };
        // ---------------------------------- UNSAFE ---------------------------------- //
        if !driver_ok {
            return false;
        }
        // ---------------------------------- UNSAFE ---------------------------------- //
        // SAFETY: `is_culib_present` attempts to `dlopen` `libnvrtc` and reports
        // availability; it dereferences no pointers and has no preconditions.
        unsafe { cudarc::nvrtc::sys::is_culib_present() }
        // ---------------------------------- UNSAFE ---------------------------------- //
    }
    #[cfg(not(feature = "cuda"))]
    {
        false
    }
}

/// Queries the active NVRTC `(major, minor)` version tag for PTX cache provenance.
#[must_use]
fn active_nvrtc_version_tag() -> String {
    #[cfg(feature = "cuda")]
    {
        // ---------------------------------- UNSAFE ---------------------------------- //
        // SAFETY: `is_culib_present` attempts to `dlopen` `libnvrtc` with no
        // preconditions and dereferences no caller pointers.
        let present = unsafe { cudarc::nvrtc::sys::is_culib_present() };
        // ---------------------------------- UNSAFE ---------------------------------- //
        if !present {
            return "nvrtc-absent".to_owned();
        }
        let mut major = 0_i32;
        let mut minor = 0_i32;
        // ---------------------------------- UNSAFE ---------------------------------- //
        // SAFETY: `libnvrtc` is present and `major`/`minor` are valid, aligned,
        // exclusively borrowed local `i32` out-pointers for `nvrtcVersion`.
        let res = unsafe {
            cudarc::nvrtc::sys::nvrtcVersion(
                std::ptr::addr_of_mut!(major),
                std::ptr::addr_of_mut!(minor),
            )
        };
        // ---------------------------------- UNSAFE ---------------------------------- //
        if res == cudarc::nvrtc::sys::nvrtcResult::NVRTC_SUCCESS && major > 0 {
            format!("nvrtc-{major}.{minor}")
        } else {
            "nvrtc-unknown".to_owned()
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        "nvrtc-host".to_owned()
    }
}

/// Looks up one embedded production `.cu` kernel source by module stem.
#[must_use]
pub fn embedded_kernel_source(module_name: &str) -> Option<&'static str> {
    KERNEL_SOURCES
        .iter()
        .find(|(name, _)| *name == module_name)
        .map(|(_, src)| *src)
}

// - ptx disk cache section                                                           - //

/// Disk-backed NVRTC PTX cache keyed by SHA-256 of schema, NVRTC version,
/// target architecture, hardened NVRTC flags, extra flags, and `.cu` source.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PtxDiskCache {
    root: PathBuf,
}

impl PtxDiskCache {
    /// Creates a PTX disk cache handle rooted at `root`.
    #[must_use]
    pub fn new(root: impl AsRef<Path>) -> Self {
        Self {
            root: root.as_ref().to_path_buf(),
        }
    }

    /// Creates a PTX disk cache rooted at `ATOME_PTX_CACHE_DIR` when set and
    /// non-empty, otherwise a per-process temporary directory prefixed by `tag`.
    #[must_use]
    pub fn from_env_or_temp(tag: &str) -> Self {
        if let Some(dir) = std::env::var_os("ATOME_PTX_CACHE_DIR")
            && !dir.is_empty()
        {
            return Self::new(dir);
        }
        Self::new(std::env::temp_dir().join(format!("{tag}_{}", std::process::id())))
    }

    /// Builds the full hardened NVRTC option list for `arch`, unconditionally
    /// pinning [`NVRTC_HARDENED_FLAGS`] before `extra`.
    #[must_use]
    pub fn nvrtc_options(arch: GpuArch, extra: &[String]) -> Vec<String> {
        let mut opts = Vec::with_capacity(1 + NVRTC_HARDENED_FLAGS.len() + extra.len());
        opts.push(arch.nvrtc_arch_flag());
        for flag in NVRTC_HARDENED_FLAGS {
            opts.push(flag.to_owned());
        }
        opts.extend(extra.iter().cloned());
        opts
    }

    /// Computes the deterministic 64-hex-char SHA-256 key for the active host
    /// NVRTC version.
    #[must_use]
    pub fn cache_key(arch: GpuArch, options: &[String], kernel_src: &str) -> String {
        Self::cache_key_with_nvrtc(arch, &active_nvrtc_version_tag(), options, kernel_src)
    }

    /// Computes the deterministic 64-hex-char SHA-256 key with an explicit
    /// NVRTC version string (testable without an NVRTC library installed).
    #[must_use]
    pub fn cache_key_with_nvrtc(
        arch: GpuArch,
        nvrtc_version: &str,
        options: &[String],
        kernel_src: &str,
    ) -> String {
        let mut hasher = Sha256::new();
        hasher.update(PTX_CACHE_SCHEMA.as_bytes());
        hasher.update(b"\0");
        hasher.update(nvrtc_version.as_bytes());
        hasher.update(b"\0");
        hasher.update(arch.sm_tag().as_bytes());
        hasher.update(b"\0");
        for opt in options {
            hasher.update(opt.len().to_le_bytes());
            hasher.update(opt.as_bytes());
        }
        hasher.update(b"\0src\0");
        hasher.update(kernel_src.as_bytes());
        let digest = hasher.finalize();
        let mut hex = String::with_capacity(64);
        for byte in digest {
            let _ = write!(&mut hex, "{byte:02x}");
        }
        hex
    }

    /// Returns the deterministic `.ptx` cache path for one compilation request.
    #[must_use]
    pub fn ptx_path(
        &self,
        arch: GpuArch,
        kernel_name: &str,
        options: &[String],
        kernel_src: &str,
    ) -> PathBuf {
        let safe_name: String = kernel_name
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let key = Self::cache_key(arch, options, kernel_src);
        let prefix = key.get(..32).unwrap_or(key.as_str());
        self.root
            .join(format!("{safe_name}_{}_{prefix}.ptx", arch.sm_tag()))
    }

    /// Loads cached PTX text from disk when present.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Launch`] if the cache file cannot be read or is empty.
    pub fn load_cached(
        &self,
        arch: GpuArch,
        kernel_name: &str,
        options: &[String],
        kernel_src: &str,
    ) -> Result<Option<String>, McError> {
        let path = self.ptx_path(arch, kernel_name, options, kernel_src);
        if !path.exists() {
            return Ok(None);
        }
        let content = fs::read_to_string(&path)
            .map_err(|e| McError::Launch(format!("PTX read {}: {e}", path.display())))?;
        if content.trim().is_empty() {
            return Err(McError::Launch(format!(
                "PTX cache entry {} is empty",
                path.display()
            )));
        }
        Ok(Some(content))
    }

    /// Atomically writes compiled PTX text to disk via unique temp-file rename.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Launch`] on empty PTX or filesystem errors.
    pub fn store_cached(
        &self,
        arch: GpuArch,
        kernel_name: &str,
        options: &[String],
        kernel_src: &str,
        ptx_src: &str,
    ) -> Result<PathBuf, McError> {
        if ptx_src.trim().is_empty() {
            return Err(McError::Launch("refusing to cache empty PTX source".into()));
        }
        fs::create_dir_all(&self.root)
            .map_err(|e| McError::Launch(format!("PTX cache mkdir: {e}")))?;
        let path = self.ptx_path(arch, kernel_name, options, kernel_src);
        let nonce = TMP_NONCE.fetch_add(1, Ordering::Relaxed);
        let tmp = path.with_extension(format!("ptx.tmp.{}.{nonce}", std::process::id()));
        fs::write(&tmp, ptx_src)
            .map_err(|e| McError::Launch(format!("PTX write {}: {e}", tmp.display())))?;
        if let Err(e) = fs::rename(&tmp, &path) {
            // Best-effort cleanup of the staged temp file on failed atomic rename;
            // preserve and report the primary rename error rather than masking it.
            let _ = fs::remove_file(&tmp);
            return Err(McError::Launch(format!(
                "PTX rename {}: {e}",
                path.display()
            )));
        }
        Ok(path)
    }

    /// Loads cached PTX or compiles `kernel_src` with NVRTC using hardened
    /// IEEE-754 flags (`--features cuda`), returning `(ptx_src, cache_hit)`.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Launch`] when `libnvrtc` is absent, compilation fails,
    /// or cache I/O fails.
    #[cfg(feature = "cuda")]
    pub fn compile_or_load_ptx(
        &self,
        arch: GpuArch,
        kernel_name: &str,
        kernel_src: &str,
        extra_options: &[String],
    ) -> Result<(String, bool), McError> {
        let options = Self::nvrtc_options(arch, extra_options);
        if let Some(hit) = self.load_cached(arch, kernel_name, &options, kernel_src)? {
            return Ok((hit, true));
        }
        if !cuda_libraries_present() {
            return Err(McError::Launch(
                "CUDA driver (libcuda) or NVRTC library not found".into(),
            ));
        }
        let opts = cudarc::nvrtc::CompileOptions {
            options: options.clone(),
            name: Some(kernel_name.to_owned()),
            ..cudarc::nvrtc::CompileOptions::default()
        };
        let ptx =
            cudarc::nvrtc::compile_ptx_with_opts(kernel_src, opts).map_err(|e| {
                McError::Launch(format_nvrtc_error(kernel_name, arch, &options, &e))
            })?;
        let ptx_src = ptx.to_src();
        let _ = self.store_cached(arch, kernel_name, &options, kernel_src, &ptx_src)?;
        Ok((ptx_src, false))
    }

    /// Compiles or loads one of the embedded core `.cu` modules by stem.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Launch`] on unknown module stem or NVRTC failure.
    #[cfg(feature = "cuda")]
    pub fn compile_embedded_kernel(
        &self,
        arch: GpuArch,
        module_name: &str,
        extra_options: &[String],
    ) -> Result<(String, bool), McError> {
        let src = embedded_kernel_source(module_name).ok_or_else(|| {
            McError::Launch(format!("unknown embedded CUDA module: {module_name}"))
        })?;
        self.compile_or_load_ptx(arch, module_name, src, extra_options)
    }
}

// - cuda runtime section                                                             - //

/// Live dynamically loaded `cudarc` runtime context (`--features cuda`).
#[cfg(feature = "cuda")]
#[derive(Clone, Debug)]
pub struct CudaRuntime {
    ctx: std::sync::Arc<cudarc::driver::CudaContext>,
    /// Device provenance sampled at context creation.
    pub info: GpuDeviceInfo,
}

#[cfg(feature = "cuda")]
impl CudaRuntime {
    /// Dynamically binds to `libcuda`, initializes device `ordinal`, and
    /// queries compute capability and ECC status. Fails closed cleanly without
    /// panicking on hosts without an NVIDIA driver.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Launch`] when `libcuda`/`libnvrtc` are absent or
    /// device initialization fails.
    pub fn try_init(ordinal: usize) -> Result<Self, McError> {
        if !cuda_libraries_present() {
            return Err(McError::Launch(
                "CUDA driver (libcuda) or NVRTC library not found".into(),
            ));
        }
        let ctx = cudarc::driver::CudaContext::new(ordinal).map_err(|e| {
            McError::Launch(format!("CUDA init ordinal {ordinal}: {e:?}"))
        })?;
        let (major, minor) = ctx
            .compute_capability()
            .map_err(|e| McError::Launch(format!("CUDA compute_capability: {e:?}")))?;
        let name = ctx
            .name()
            .map_err(|e| McError::Launch(format!("CUDA device name: {e:?}")))?;
        let total_vram_bytes = ctx
            .total_mem()
            .map_err(|e| McError::Launch(format!("CUDA total_mem: {e:?}")))?;
        let ecc_flag = ctx
            .attribute(
                cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_ECC_ENABLED,
            )
            .map_err(|e| McError::Launch(format!("CUDA ecc attribute: {e:?}")))?;
        let mut cuda_ver_int = 0_i32;
        // ---------------------------------- UNSAFE ---------------------------------- //
        // SAFETY: `cuda_ver_int` is a valid, aligned, exclusively borrowed local
        // `i32` passed to `cuDriverGetVersion` after confirming `libcuda` loaded.
        let ver_res = unsafe {
            cudarc::driver::sys::cuDriverGetVersion(std::ptr::addr_of_mut!(cuda_ver_int))
        };
        // ---------------------------------- UNSAFE ---------------------------------- //
        let cuda_version = if ver_res == cudarc::driver::sys::CUresult::CUDA_SUCCESS
            && cuda_ver_int > 0
        {
            format!("{}.{}", cuda_ver_int / 1000, (cuda_ver_int % 1000) / 10)
        } else {
            "dynamic-loading".to_owned()
        };
        let info = GpuDeviceInfo {
            ordinal,
            name,
            arch: GpuArch { major, minor },
            ecc_enabled: ecc_flag != 0,
            cuda_version,
            total_vram_bytes,
        };
        Ok(Self { ctx, info })
    }

    /// Returns a reference to the underlying `cudarc::driver::CudaContext`.
    #[must_use]
    pub fn context(&self) -> &std::sync::Arc<cudarc::driver::CudaContext> {
        &self.ctx
    }

    /// Returns the default CUDA stream associated with this context.
    #[must_use]
    pub fn default_stream(&self) -> std::sync::Arc<CudaStream> {
        self.ctx.default_stream()
    }

    /// Compiles (or loads cached) `PTX` for `src` using hardened IEEE-754 flags
    /// and loads it as a live [`CudaModule`] on this device.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Launch`] on `NVRTC` compilation or module-load failure.
    pub fn compile_and_load_module(
        &self,
        cache: &PtxDiskCache,
        name: &str,
        src: &str,
        extra_options: &[String],
    ) -> Result<std::sync::Arc<CudaModule>, McError> {
        let (ptx_src, _hit) =
            cache.compile_or_load_ptx(self.info.arch, name, src, extra_options)?;
        self.ctx
            .load_module(cudarc::nvrtc::Ptx::from_src(ptx_src))
            .map_err(|e| McError::Launch(format!("CUDA load_module {name}: {e:?}")))
    }

    /// Loads one `extern "C" __global__` entry point from a loaded module.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Launch`] if `fn_name` is missing from `module`.
    pub fn load_function(
        module: &std::sync::Arc<CudaModule>,
        fn_name: &str,
    ) -> Result<CudaFunction, McError> {
        module
            .load_function(fn_name)
            .map_err(|e| McError::Launch(format!("CUDA load_function {fn_name}: {e:?}")))
    }

    /// Copies a host slice to a freshly allocated device buffer.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Launch`] if the host-to-device copy fails.
    pub fn htod<T: cudarc::driver::DeviceRepr>(
        &self,
        stream: &std::sync::Arc<CudaStream>,
        host: &[T],
    ) -> Result<CudaSlice<T>, McError> {
        let _ = &self.ctx;
        let bytes = std::mem::size_of_val(host);
        stream.clone_htod(host).map_err(|e| {
            McError::Launch(format_driver_mem_error(&self.info, "htod", bytes, false, e))
        })
    }

    /// Allocates a zero-initialized device buffer of `len` elements.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Launch`] if device allocation or memset fails.
    pub fn alloc_zeros<
        T: cudarc::driver::DeviceRepr + cudarc::driver::ValidAsZeroBits,
    >(
        &self,
        stream: &std::sync::Arc<CudaStream>,
        len: usize,
    ) -> Result<CudaSlice<T>, McError> {
        let _ = &self.ctx;
        let bytes = len.saturating_mul(std::mem::size_of::<T>());
        stream.alloc_zeros::<T>(len).map_err(|e| {
            McError::Launch(format_driver_mem_error(
                &self.info,
                "alloc_zeros",
                bytes,
                true,
                e,
            ))
        })
    }

    /// Copies a device buffer back to a freshly allocated host `Vec`.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Launch`] if the device-to-host copy fails.
    pub fn dtoh<T: cudarc::driver::DeviceRepr>(
        &self,
        stream: &std::sync::Arc<CudaStream>,
        dev: &CudaSlice<T>,
    ) -> Result<Vec<T>, McError> {
        let _ = &self.ctx;
        let bytes = dev.len().saturating_mul(std::mem::size_of::<T>());
        stream.clone_dtoh(dev).map_err(|e| {
            McError::Launch(format_driver_mem_error(&self.info, "dtoh", bytes, false, e))
        })
    }

    /// Copies a host slice into the prefix of an existing device buffer without
    /// allocating. Empty host slices are a no-op.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Launch`] if `host.len() > dev.len()` or copy fails.
    pub fn htod_into<T: cudarc::driver::DeviceRepr>(
        &self,
        stream: &std::sync::Arc<CudaStream>,
        host: &[T],
        dev: &mut CudaSlice<T>,
    ) -> Result<(), McError> {
        let _ = &self.ctx;
        if host.len() > dev.len() {
            return Err(McError::Launch(format!(
                "CUDA htod_into overflow: host {} > dev {}",
                host.len(),
                dev.len()
            )));
        }
        if host.is_empty() {
            return Ok(());
        }
        let mut view = dev.slice_mut(..host.len());
        stream
            .memcpy_htod(host, &mut view)
            .map_err(|e| McError::Launch(format!("CUDA htod_into: {e:?}")))
    }

    /// Copies the prefix of a device buffer matching `host.len()` into an
    /// existing host slice without allocating. Empty host slices are a no-op.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Launch`] if `host.len() > dev.len()` or copy fails.
    pub fn dtoh_into<T: cudarc::driver::DeviceRepr>(
        &self,
        stream: &std::sync::Arc<CudaStream>,
        dev: &CudaSlice<T>,
        host: &mut [T],
    ) -> Result<(), McError> {
        let _ = &self.ctx;
        if host.len() > dev.len() {
            return Err(McError::Launch(format!(
                "CUDA dtoh_into overflow: host {} > dev {}",
                host.len(),
                dev.len()
            )));
        }
        if host.is_empty() {
            return Ok(());
        }
        let view = dev.slice(..host.len());
        stream
            .memcpy_dtoh(&view, host)
            .map_err(|e| McError::Launch(format!("CUDA dtoh_into: {e:?}")))
    }

    /// Zero-initializes an existing device buffer in place on `stream`.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Launch`] if the device memset fails.
    pub fn memset_zeros<
        T: cudarc::driver::DeviceRepr + cudarc::driver::ValidAsZeroBits,
    >(
        &self,
        stream: &std::sync::Arc<CudaStream>,
        dev: &mut CudaSlice<T>,
    ) -> Result<(), McError> {
        let _ = &self.ctx;
        stream
            .memset_zeros(dev)
            .map_err(|e| McError::Launch(format!("CUDA memset_zeros: {e:?}")))
    }

    /// Copies `len` elements directly between two device buffers on `stream`
    /// without staging through host memory. Empty copies are a no-op.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Launch`] if `len` exceeds either buffer or copy fails.
    pub fn dtod_copy<T: cudarc::driver::DeviceRepr>(
        &self,
        stream: &std::sync::Arc<CudaStream>,
        src: &CudaSlice<T>,
        dst: &mut CudaSlice<T>,
        len: usize,
    ) -> Result<(), McError> {
        let _ = &self.ctx;
        if len > src.len() || len > dst.len() {
            return Err(McError::Launch(format!(
                "CUDA dtod_copy overflow: len {len} > src {} or dst {}",
                src.len(),
                dst.len()
            )));
        }
        if len == 0 {
            return Ok(());
        }
        let src_view = src.slice(..len);
        let mut dst_view = dst.slice_mut(..len);
        stream
            .memcpy_dtod(&src_view, &mut dst_view)
            .map_err(|e| McError::Launch(format!("CUDA dtod_copy: {e:?}")))
    }

    /// Reads the leading scalar element of a device buffer back to host memory
    /// without allocating a `Vec`.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Launch`] if `dev` is empty or the copy fails.
    pub fn dtoh_scalar<T: cudarc::driver::DeviceRepr + Default>(
        &self,
        stream: &std::sync::Arc<CudaStream>,
        dev: &CudaSlice<T>,
    ) -> Result<T, McError> {
        let mut val = [T::default()];
        self.dtoh_into(stream, dev, &mut val)?;
        Ok(val.into_iter().next().unwrap_or_default())
    }

    /// Synchronizes all queued work on `stream`.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Launch`] if a device execution error occurred.
    pub fn sync(stream: &std::sync::Arc<CudaStream>) -> Result<(), McError> {
        stream
            .synchronize()
            .map_err(|e| McError::Launch(format!("CUDA sync: {e:?}")))
    }

    /// Runs the three-kernel `compact_queue.cu` prefix-sum compaction pipeline on
    /// the GPU and returns `(queue_out_compacted, offsets_len_n_plus_1, kept)`.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Launch`] on empty/mismatched inputs, kernel error, or
    /// non-zero device status codes.
    pub fn gpu_compact_queue(
        &self,
        cache: &PtxDiskCache,
        queue_in: &[u32],
        keep: &[u8],
    ) -> Result<(Vec<u32>, Vec<u32>, u32), McError> {
        let n = queue_in.len();
        if n == 0 || n != keep.len() {
            return Err(McError::Launch(
                "gpu_compact_queue requires non-empty equal-length inputs".into(),
            ));
        }
        let src = embedded_kernel_source("compact_queue")
            .ok_or_else(|| McError::Launch("missing embedded compact_queue.cu".into()))?;
        let module = self.compile_and_load_module(cache, "compact_queue", src, &[])?;
        let stream = self.default_stream();
        let mut ws = GpuCompactWorkspace::new(self, &stream, &module, n)?;
        let (qout, offsets, kept) = ws.compact_into(self, &stream, queue_in, keep)?;
        Ok((qout.to_vec(), offsets.to_vec(), kept))
    }

    /// Runs canonical two-pass `reduce_tallies.cu` directly on a device-resident
    /// `f64` buffer laid out as `[n_tallies][n_lanes]`.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Launch`] on empty/oversized dimensions, short buffers,
    /// kernel launch failures, or non-zero device status codes.
    pub fn gpu_reduce_device_tallies(
        &self,
        stream: &std::sync::Arc<CudaStream>,
        reduce_mod: &std::sync::Arc<CudaModule>,
        d_scratch: &CudaSlice<f64>,
        n_lanes: usize,
        n_tallies: usize,
    ) -> Result<Vec<f64>, McError> {
        let total = n_lanes
            .checked_mul(n_tallies)
            .ok_or_else(|| McError::Launch("reduce dimensions overflow".into()))?;
        if n_lanes == 0 || n_tallies == 0 || d_scratch.len() < total {
            return Err(McError::Launch(
                "invalid reduce dimensions or short device scratch".into(),
            ));
        }
        let n_lanes_u32 = u32::try_from(n_lanes)
            .map_err(|_| McError::Launch("n_lanes overflows u32".into()))?;
        let n_tallies_u32 = u32::try_from(n_tallies)
            .map_err(|_| McError::Launch("n_tallies overflows u32".into()))?;
        let n_blocks = n_lanes_u32.div_ceil(DEFAULT_BLOCK_DIM);
        let pass1_grid = n_tallies_u32
            .checked_mul(n_blocks)
            .ok_or_else(|| McError::Launch("pass1 grid overflows u32".into()))?;
        let n_partials = usize::try_from(pass1_grid)
            .map_err(|_| McError::Launch("partials count overflow".into()))?;

        let fn_p1 = Self::load_function(reduce_mod, "reduce_tallies_pass1")?;
        let fn_p2 = Self::load_function(reduce_mod, "reduce_tallies")?;
        let desc_p1 = kernel_descriptor("reduce_tallies_pass1")
            .ok_or_else(|| McError::Launch("missing pass1 descriptor".into()))?;
        let desc_p2 = kernel_descriptor("reduce_tallies")
            .ok_or_else(|| McError::Launch("missing reduce_tallies descriptor".into()))?;

        let mut d_partials = self.alloc_zeros::<f64>(stream, n_partials)?;
        let mut d_blk_st = self.alloc_zeros::<u32>(stream, n_partials)?;
        let mut d_out = self.alloc_zeros::<f64>(stream, n_tallies)?;
        let mut d_status = self.alloc_zeros::<u32>(stream, n_tallies)?;

        GpuLaunch::new(stream, &fn_p1, desc_p1)
            .const_f64(d_scratch, total)
            .mut_f64(&mut d_partials, n_partials)
            .mut_u32(&mut d_blk_st, n_partials)
            .u32(&n_lanes_u32)
            .u32(&n_tallies_u32)
            .u32(&n_blocks)
            .launch_1d(pass1_grid, DEFAULT_BLOCK_DIM)?;

        let pass2_grid = n_tallies_u32.min(65_535);
        GpuLaunch::new(stream, &fn_p2, desc_p2)
            .const_f64(&d_partials, n_partials)
            .const_u32(&d_blk_st, n_partials)
            .mut_f64(&mut d_out, n_tallies)
            .mut_u32(&mut d_status, n_tallies)
            .u32(&n_lanes_u32)
            .u32(&n_tallies_u32)
            .u32(&n_blocks)
            .launch_1d(pass2_grid, DEFAULT_BLOCK_DIM)?;

        check_zero_status(&self.dtoh(stream, &d_status)?, "reduce_tallies")?;
        self.dtoh(stream, &d_out)
    }

    /// Uploads a host `[n_tallies][n_lanes]` slice and runs canonical two-pass
    /// `reduce_tallies.cu` on the GPU.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Launch`] on invalid inputs or device failure.
    pub fn gpu_reduce_tallies(
        &self,
        cache: &PtxDiskCache,
        scratch: &[f64],
        n_lanes: usize,
        n_tallies: usize,
    ) -> Result<Vec<f64>, McError> {
        let src = embedded_kernel_source("reduce_tallies").ok_or_else(|| {
            McError::Launch("missing embedded reduce_tallies.cu".into())
        })?;
        let module = self.compile_and_load_module(cache, "reduce_tallies", src, &[])?;
        let stream = self.default_stream();
        let d_scratch = self.htod(&stream, scratch)?;
        self.gpu_reduce_device_tallies(&stream, &module, &d_scratch, n_lanes, n_tallies)
    }
}

/// Reusable device/host scratch workspace for `compact_queue.cu` invocations
/// with zero per-call VRAM allocations.
#[cfg(feature = "cuda")]
pub struct GpuCompactWorkspace {
    fn_block_scan: CudaFunction,
    fn_scan_blocks: CudaFunction,
    fn_compact: CudaFunction,
    d_queue_in: CudaSlice<u32>,
    d_flags: CudaSlice<u8>,
    d_out_indices: CudaSlice<u32>,
    d_block_counts: CudaSlice<u32>,
    d_block_offsets: CudaSlice<u32>,
    d_queue_out: CudaSlice<u32>,
    d_global_offsets: CudaSlice<u32>,
    d_compact_status: CudaSlice<u32>,
    d_scan_status: CudaSlice<u32>,
    d_kept: CudaSlice<u32>,
    host_status: Vec<u32>,
    host_scan_st: [u32; 1],
    host_kept: [u32; 1],
    host_qout: Vec<u32>,
    host_offsets: Vec<u32>,
    max_n: usize,
    max_blocks: usize,
}

#[cfg(feature = "cuda")]
impl GpuCompactWorkspace {
    /// Pre-allocates device and host buffers sized for up to `max_n` entries.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Launch`] on zero/overflowing capacity, missing kernel
    /// entry points, or device allocation failure.
    pub fn new(
        rt: &CudaRuntime,
        stream: &std::sync::Arc<CudaStream>,
        compact_mod: &std::sync::Arc<CudaModule>,
        max_n: usize,
    ) -> Result<Self, McError> {
        if max_n == 0 {
            return Err(McError::Launch(
                "GpuCompactWorkspace capacity must be non-zero".into(),
            ));
        }
        let max_n_u32 = u32::try_from(max_n)
            .map_err(|_| McError::Launch("max_n overflows u32".into()))?;
        let max_blocks = usize::try_from(max_n_u32.div_ceil(DEFAULT_BLOCK_DIM))
            .map_err(|_| McError::Launch("block count overflow".into()))?;
        let fn_block_scan =
            CudaRuntime::load_function(compact_mod, "compact_queue_block_scan")?;
        let fn_scan_blocks =
            CudaRuntime::load_function(compact_mod, "compact_queue_scan_blocks")?;
        let fn_compact = CudaRuntime::load_function(compact_mod, "compact_queue")?;
        Ok(Self {
            fn_block_scan,
            fn_scan_blocks,
            fn_compact,
            d_queue_in: rt.alloc_zeros::<u32>(stream, max_n)?,
            d_flags: rt.alloc_zeros::<u8>(stream, max_n)?,
            d_out_indices: rt.alloc_zeros::<u32>(stream, max_n)?,
            d_block_counts: rt.alloc_zeros::<u32>(stream, max_blocks)?,
            d_block_offsets: rt.alloc_zeros::<u32>(stream, max_blocks)?,
            d_queue_out: rt.alloc_zeros::<u32>(stream, max_n)?,
            d_global_offsets: rt.alloc_zeros::<u32>(stream, max_n + 1)?,
            d_compact_status: rt.alloc_zeros::<u32>(stream, max_n)?,
            d_scan_status: rt.alloc_zeros::<u32>(stream, 1)?,
            d_kept: rt.alloc_zeros::<u32>(stream, 1)?,
            host_status: vec![0_u32; max_n],
            host_scan_st: [0_u32; 1],
            host_kept: [0_u32; 1],
            host_qout: vec![0_u32; max_n],
            host_offsets: vec![0_u32; max_n + 1],
            max_n,
            max_blocks,
        })
    }

    /// Runs three-phase `compact_queue.cu` on `(queue_in, keep)` reusing
    /// pre-allocated workspace buffers. Returns `(compacted, offsets, kept)`.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Launch`] on invalid/oversized inputs, kernel launch
    /// failure, or non-zero device status codes.
    pub fn compact_into(
        &mut self,
        rt: &CudaRuntime,
        stream: &std::sync::Arc<CudaStream>,
        queue_in: &[u32],
        keep: &[u8],
    ) -> Result<(&[u32], &[u32], u32), McError> {
        let n = queue_in.len();
        if n == 0 || keep.len() != n || n > self.max_n {
            return Err(McError::Launch(
                "compact_into requires equal-length slices within capacity".into(),
            ));
        }
        let n_u32 = u32::try_from(n)
            .map_err(|_| McError::Launch("compact_into n overflows u32".into()))?;
        let n_blocks = n_u32.div_ceil(DEFAULT_BLOCK_DIM);
        let n_blocks_usize = usize::try_from(n_blocks)
            .map_err(|_| McError::Launch("block count overflow".into()))?;
        if n_blocks_usize > self.max_blocks {
            return Err(McError::Launch(
                "compact_into blocks exceed workspace capacity".into(),
            ));
        }
        let desc_bscan = kernel_descriptor("compact_queue_block_scan")
            .ok_or_else(|| McError::Launch("missing block_scan descriptor".into()))?;
        let desc_sblk = kernel_descriptor("compact_queue_scan_blocks")
            .ok_or_else(|| McError::Launch("missing scan_blocks descriptor".into()))?;
        let desc_cmp = kernel_descriptor("compact_queue")
            .ok_or_else(|| McError::Launch("missing compact_queue descriptor".into()))?;

        rt.htod_into(stream, queue_in, &mut self.d_queue_in)?;
        rt.htod_into(stream, keep, &mut self.d_flags)?;

        GpuLaunch::new(stream, &self.fn_block_scan, desc_bscan)
            .const_u8(&self.d_flags, n)
            .mut_u32(&mut self.d_out_indices, n)
            .mut_u32(&mut self.d_block_counts, n_blocks_usize)
            .mut_u32(&mut self.d_compact_status, n)
            .u32(&n_u32)
            .launch_1d(n_blocks, DEFAULT_BLOCK_DIM)?;
        let st_slice = self
            .host_status
            .get_mut(..n)
            .ok_or_else(|| McError::Launch("short workspace status buffer".into()))?;
        rt.dtoh_into(stream, &self.d_compact_status, st_slice)?;
        check_zero_status(st_slice, "compact_queue_block_scan")?;

        GpuLaunch::new(stream, &self.fn_scan_blocks, desc_sblk)
            .const_u32(&self.d_block_counts, n_blocks_usize)
            .mut_u32(&mut self.d_block_offsets, n_blocks_usize)
            .mut_u32(&mut self.d_kept, 1)
            .mut_u32(&mut self.d_scan_status, 1)
            .u32(&n_blocks)
            .launch_1d(1, DEFAULT_BLOCK_DIM)?;
        rt.dtoh_into(stream, &self.d_scan_status, &mut self.host_scan_st)?;
        check_zero_status(&self.host_scan_st, "compact_queue_scan_blocks")?;

        GpuLaunch::new(stream, &self.fn_compact, desc_cmp)
            .const_u32(&self.d_queue_in, n)
            .const_u8(&self.d_flags, n)
            .const_u32(&self.d_out_indices, n)
            .const_u32(&self.d_block_offsets, n_blocks_usize)
            .const_u32(&self.d_kept, 1)
            .mut_u32(&mut self.d_queue_out, n)
            .mut_u32(&mut self.d_global_offsets, n + 1)
            .mut_u32(&mut self.d_compact_status, n)
            .u32(&n_u32)
            .launch_1d(n_blocks, DEFAULT_BLOCK_DIM)?;
        rt.dtoh_into(stream, &self.d_compact_status, st_slice)?;
        check_zero_status(st_slice, "compact_queue")?;

        rt.dtoh_into(stream, &self.d_kept, &mut self.host_kept)?;
        let kept = self.host_kept[0];
        let kept_usize = usize::try_from(kept)
            .map_err(|_| McError::Launch("kept count conversion overflow".into()))?;
        let qout_slice = self
            .host_qout
            .get_mut(..n)
            .ok_or_else(|| McError::Launch("short workspace qout buffer".into()))?;
        rt.dtoh_into(stream, &self.d_queue_out, qout_slice)?;
        let offsets_slice = self
            .host_offsets
            .get_mut(..n + 1)
            .ok_or_else(|| McError::Launch("short workspace offsets buffer".into()))?;
        rt.dtoh_into(stream, &self.d_global_offsets, offsets_slice)?;
        let kept_slice = qout_slice
            .get(..kept_usize)
            .ok_or_else(|| McError::Launch("kept count exceeds queue length".into()))?;
        Ok((kept_slice, offsets_slice, kept))
    }

    /// Runs three-phase `compact_queue.cu` directly on device-resident buffers
    /// `(d_queue_in, d_flags) -> d_queue_out`, transferring **only** the
    /// 4-byte scan status and 4-byte `kept` count back to the host.
    ///
    /// Call [`Self::check_last_compact_status`] at the end of a batch to audit
    /// per-lane compaction statuses without paying per-round `DtoH` overhead.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Launch`] on invalid/oversized lengths, short device
    /// buffers, kernel launch failure, or non-zero scan status.
    pub fn compact_device(
        &mut self,
        rt: &CudaRuntime,
        stream: &std::sync::Arc<CudaStream>,
        d_queue_in: &CudaSlice<u32>,
        d_flags: &CudaSlice<u8>,
        d_queue_out: &mut CudaSlice<u32>,
        n: usize,
    ) -> Result<u32, McError> {
        if n == 0
            || n > self.max_n
            || d_queue_in.len() < n
            || d_flags.len() < n
            || d_queue_out.len() < n
        {
            return Err(McError::Launch(
                "compact_device requires valid length within workspace and buffer sizes"
                    .into(),
            ));
        }
        let n_u32 = u32::try_from(n)
            .map_err(|_| McError::Launch("compact_device n overflows u32".into()))?;
        let n_blocks = n_u32.div_ceil(DEFAULT_BLOCK_DIM);
        let n_blocks_usize = usize::try_from(n_blocks)
            .map_err(|_| McError::Launch("block count overflow".into()))?;
        if n_blocks_usize > self.max_blocks {
            return Err(McError::Launch(
                "compact_device blocks exceed workspace capacity".into(),
            ));
        }
        let desc_bscan = kernel_descriptor("compact_queue_block_scan")
            .ok_or_else(|| McError::Launch("missing block_scan descriptor".into()))?;
        let desc_sblk = kernel_descriptor("compact_queue_scan_blocks")
            .ok_or_else(|| McError::Launch("missing scan_blocks descriptor".into()))?;
        let desc_cmp = kernel_descriptor("compact_queue")
            .ok_or_else(|| McError::Launch("missing compact_queue descriptor".into()))?;

        GpuLaunch::new(stream, &self.fn_block_scan, desc_bscan)
            .const_u8(d_flags, n)
            .mut_u32(&mut self.d_out_indices, n)
            .mut_u32(&mut self.d_block_counts, n_blocks_usize)
            .mut_u32(&mut self.d_compact_status, n)
            .u32(&n_u32)
            .launch_1d(n_blocks, DEFAULT_BLOCK_DIM)?;

        GpuLaunch::new(stream, &self.fn_scan_blocks, desc_sblk)
            .const_u32(&self.d_block_counts, n_blocks_usize)
            .mut_u32(&mut self.d_block_offsets, n_blocks_usize)
            .mut_u32(&mut self.d_kept, 1)
            .mut_u32(&mut self.d_scan_status, 1)
            .u32(&n_blocks)
            .launch_1d(1, DEFAULT_BLOCK_DIM)?;
        rt.dtoh_into(stream, &self.d_scan_status, &mut self.host_scan_st)?;
        check_zero_status(&self.host_scan_st, "compact_queue_scan_blocks")?;

        GpuLaunch::new(stream, &self.fn_compact, desc_cmp)
            .const_u32(d_queue_in, n)
            .const_u8(d_flags, n)
            .const_u32(&self.d_out_indices, n)
            .const_u32(&self.d_block_offsets, n_blocks_usize)
            .const_u32(&self.d_kept, 1)
            .mut_u32(d_queue_out, n)
            .mut_u32(&mut self.d_global_offsets, n + 1)
            .mut_u32(&mut self.d_compact_status, n)
            .u32(&n_u32)
            .launch_1d(n_blocks, DEFAULT_BLOCK_DIM)?;

        rt.dtoh_into(stream, &self.d_kept, &mut self.host_kept)?;
        let kept = self.host_kept[0];
        if kept > n_u32 {
            return Err(McError::Launch(format!(
                "compact_device kept count {kept} exceeds input length {n_u32}"
            )));
        }
        Ok(kept)
    }

    /// Audits per-lane compaction statuses from the most recent
    /// [`Self::compact_device`] call (typically invoked once per batch).
    ///
    /// # Errors
    ///
    /// Returns [`McError::Launch`] on invalid length or any non-zero device
    /// status code.
    pub fn check_last_compact_status(
        &mut self,
        rt: &CudaRuntime,
        stream: &std::sync::Arc<CudaStream>,
        n: usize,
    ) -> Result<(), McError> {
        if n == 0 || n > self.max_n {
            return Err(McError::Launch(
                "check_last_compact_status length outside workspace capacity".into(),
            ));
        }
        let st_slice = self
            .host_status
            .get_mut(..n)
            .ok_or_else(|| McError::Launch("short workspace status buffer".into()))?;
        rt.dtoh_into(stream, &self.d_compact_status, st_slice)?;
        check_zero_status(st_slice, "compact_queue")
    }

    /// Returns the device-resident exclusive prefix-sum offset buffer
    /// (`len >= max_n + 1`) populated by the most recent compaction.
    #[must_use]
    pub const fn offsets_device(&self) -> &CudaSlice<u32> {
        &self.d_global_offsets
    }
}

/// Reusable device/host scratch workspace for canonical two-pass
/// `reduce_tallies.cu` invocations with zero per-call VRAM allocations.
#[cfg(feature = "cuda")]
pub struct GpuReduceWorkspace {
    fn_p1: CudaFunction,
    fn_p2: CudaFunction,
    d_partials: CudaSlice<f64>,
    d_blk_st: CudaSlice<u32>,
    d_out: CudaSlice<f64>,
    d_status: CudaSlice<u32>,
    host_out: Vec<f64>,
    host_status: Vec<u32>,
    max_lanes: usize,
    max_tallies: usize,
    max_partials: usize,
}

#[cfg(feature = "cuda")]
impl GpuReduceWorkspace {
    /// Pre-allocates device and host buffers sized for up to
    /// `max_tallies` reductions of `max_lanes` lanes each.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Launch`] on zero/overflowing capacities, missing
    /// kernel entry points, or device allocation failure.
    pub fn new(
        rt: &CudaRuntime,
        stream: &std::sync::Arc<CudaStream>,
        reduce_mod: &std::sync::Arc<CudaModule>,
        max_lanes: usize,
        max_tallies: usize,
    ) -> Result<Self, McError> {
        if max_lanes == 0 || max_tallies == 0 {
            return Err(McError::Launch(
                "GpuReduceWorkspace capacities must be non-zero".into(),
            ));
        }
        let max_lanes_u32 = u32::try_from(max_lanes)
            .map_err(|_| McError::Launch("max_lanes overflows u32".into()))?;
        let max_tallies_u32 = u32::try_from(max_tallies)
            .map_err(|_| McError::Launch("max_tallies overflows u32".into()))?;
        let max_blocks = max_lanes_u32.div_ceil(DEFAULT_BLOCK_DIM);
        let max_partials_u32 = max_tallies_u32
            .checked_mul(max_blocks)
            .ok_or_else(|| McError::Launch("max_partials overflows u32".into()))?;
        let max_partials = usize::try_from(max_partials_u32)
            .map_err(|_| McError::Launch("max_partials conversion overflow".into()))?;

        let fn_p1 = CudaRuntime::load_function(reduce_mod, "reduce_tallies_pass1")?;
        let fn_p2 = CudaRuntime::load_function(reduce_mod, "reduce_tallies")?;
        Ok(Self {
            fn_p1,
            fn_p2,
            d_partials: rt.alloc_zeros::<f64>(stream, max_partials)?,
            d_blk_st: rt.alloc_zeros::<u32>(stream, max_partials)?,
            d_out: rt.alloc_zeros::<f64>(stream, max_tallies)?,
            d_status: rt.alloc_zeros::<u32>(stream, max_tallies)?,
            host_out: vec![0.0_f64; max_tallies],
            host_status: vec![0_u32; max_tallies],
            max_lanes,
            max_tallies,
            max_partials,
        })
    }

    /// Runs canonical two-pass `reduce_tallies.cu` over `d_scratch` laid out
    /// as `[n_tallies][n_lanes]` using pre-allocated workspace buffers.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Launch`] on invalid/oversized dimensions, short
    /// device scratch, kernel failure, or non-zero device status codes.
    pub fn reduce_device_tallies(
        &mut self,
        rt: &CudaRuntime,
        stream: &std::sync::Arc<CudaStream>,
        d_scratch: &CudaSlice<f64>,
        n_lanes: usize,
        n_tallies: usize,
    ) -> Result<&[f64], McError> {
        let total = n_lanes
            .checked_mul(n_tallies)
            .ok_or_else(|| McError::Launch("reduce dimensions overflow".into()))?;
        if n_lanes == 0
            || n_tallies == 0
            || n_lanes > self.max_lanes
            || n_tallies > self.max_tallies
            || d_scratch.len() < total
        {
            return Err(McError::Launch(
                "reduce dimensions exceed workspace or short scratch".into(),
            ));
        }
        let n_lanes_u32 = u32::try_from(n_lanes)
            .map_err(|_| McError::Launch("n_lanes overflows u32".into()))?;
        let n_tallies_u32 = u32::try_from(n_tallies)
            .map_err(|_| McError::Launch("n_tallies overflows u32".into()))?;
        let n_blocks = n_lanes_u32.div_ceil(DEFAULT_BLOCK_DIM);
        let pass1_grid = n_tallies_u32
            .checked_mul(n_blocks)
            .ok_or_else(|| McError::Launch("pass1 grid overflows u32".into()))?;
        let n_partials = usize::try_from(pass1_grid)
            .map_err(|_| McError::Launch("partials count overflow".into()))?;
        if n_partials > self.max_partials {
            return Err(McError::Launch(
                "reduce partials exceed workspace capacity".into(),
            ));
        }
        let desc_p1 = kernel_descriptor("reduce_tallies_pass1")
            .ok_or_else(|| McError::Launch("missing pass1 descriptor".into()))?;
        let desc_p2 = kernel_descriptor("reduce_tallies")
            .ok_or_else(|| McError::Launch("missing reduce_tallies descriptor".into()))?;

        GpuLaunch::new(stream, &self.fn_p1, desc_p1)
            .const_f64(d_scratch, total)
            .mut_f64(&mut self.d_partials, n_partials)
            .mut_u32(&mut self.d_blk_st, n_partials)
            .u32(&n_lanes_u32)
            .u32(&n_tallies_u32)
            .u32(&n_blocks)
            .launch_1d(pass1_grid, DEFAULT_BLOCK_DIM)?;

        let pass2_grid = n_tallies_u32.min(65_535);
        GpuLaunch::new(stream, &self.fn_p2, desc_p2)
            .const_f64(&self.d_partials, n_partials)
            .const_u32(&self.d_blk_st, n_partials)
            .mut_f64(&mut self.d_out, n_tallies)
            .mut_u32(&mut self.d_status, n_tallies)
            .u32(&n_lanes_u32)
            .u32(&n_tallies_u32)
            .u32(&n_blocks)
            .launch_1d(pass2_grid, DEFAULT_BLOCK_DIM)?;

        let st_slice = self
            .host_status
            .get_mut(..n_tallies)
            .ok_or_else(|| McError::Launch("short workspace status buffer".into()))?;
        rt.dtoh_into(stream, &self.d_status, st_slice)?;
        check_zero_status(st_slice, "reduce_tallies")?;
        let out_slice = self
            .host_out
            .get_mut(..n_tallies)
            .ok_or_else(|| McError::Launch("short workspace output buffer".into()))?;
        rt.dtoh_into(stream, &self.d_out, out_slice)?;
        Ok(out_slice)
    }
}

/// Decodes a CUDA kernel status code defined in `compact_queue.cu` and
/// `reduce_tallies.cu` (`atome_mc::k_ok` / `k_err_*`) to its canonical name.
#[must_use]
pub fn decode_kernel_status(code: u32) -> &'static str {
    match code {
        0 => "ok",
        1 => "k_err_xs_grid",
        2 => "k_err_xs_material",
        3 => "k_err_xs_energy",
        4 => "k_err_xs_values",
        5 => "k_err_rng_exhausted",
        6 => "k_err_majorant",
        7 => "k_err_invalid_zone",
        8 => "k_err_crossing_budget",
        9 => "k_err_invalid_hit",
        10 => "k_err_collision_budget",
        11 => "k_err_invalid_xs",
        12 => "k_err_invalid_nu",
        13 => "k_err_fission_unsupported",
        14 => "k_err_bad_flag",
        15 => "k_err_overflow",
        16 => "k_err_nonfinite_input",
        17 => "k_err_nonfinite_output",
        18 => "k_err_empty_reduction",
        _ => "unknown_status",
    }
}

#[cfg(feature = "cuda")]
fn kernel_status_hint(code: u32) -> &'static str {
    match code {
        1..=4 | 11 | 12 => "validate cross-section grid, material, energy, and nu tables",
        5 => "increase RNG counter stream budget or split the batch",
        6 => "check Woodcock majorant table bounds for the sampled energy",
        7 | 9 => "check geometry zone indexing and ray-surface hit tolerances",
        8 | 10 => "raise crossing/collision budget or check for degenerate geometry",
        13 => "fission reactions are unsupported in this kernel path",
        14 => "ensure compaction keep flags contain only 0 or 1",
        15 => "reduce batch size or split queue to avoid u32 count overflow",
        16 => "filter NaN/Inf values from device inputs before reduction",
        17 => "check input magnitudes for FP64 overflow during reduction",
        18 => "pass non-empty lane and block counts to the reduction kernel",
        _ => "verify kernel ABI matches host status table and check sync errors",
    }
}

#[cfg(feature = "cuda")]
fn format_nvrtc_error(
    kernel_name: &str,
    arch: GpuArch,
    options: &[String],
    err: &cudarc::nvrtc::CompileError,
) -> String {
    let ver = active_nvrtc_version_tag();
    let opts = options.join(" ");
    let detail = match err {
        cudarc::nvrtc::CompileError::CompileError { nvrtc, log, .. } => {
            let log_text = log.to_string_lossy();
            let trimmed = log_text.trim();
            if trimmed.is_empty() {
                format!("{nvrtc} (empty compiler log)")
            } else {
                format!("{nvrtc}\ncompiler log:\n{trimmed}")
            }
        }
        other => format!("{other}"),
    };
    format!(
        "NVRTC compile failed for {kernel_name} ({}, {ver}) \
         options=[{opts}]: {detail}; \
         hint: verify CUDA toolkit headers, target arch support, \
         and hardened NVRTC flags",
        arch.sm_tag()
    )
}

#[cfg(feature = "cuda")]
fn format_driver_mem_error(
    info: &GpuDeviceInfo,
    op: &str,
    bytes: usize,
    query_vram: bool,
    err: cudarc::driver::DriverError,
) -> String {
    let vram = if query_vram {
        match cudarc::driver::result::mem_get_info() {
            Ok((free, total)) => {
                let mib = 1024 * 1024;
                format!(", vram={} MiB free / {} MiB total", free / mib, total / mib)
            }
            Err(_) => ", vram=unavailable".to_owned(),
        }
    } else {
        String::new()
    };
    let hint = if query_vram {
        "reduce batch/workspace size or free device memory"
    } else {
        "verify device pointer lifetime, buffer bounds, and driver state"
    };
    format!(
        "CUDA {op} failed on {} ({}) requesting {bytes} bytes{vram}: {err}; \
         hint: {hint}",
        info.name,
        info.arch.sm_tag()
    )
}

#[cfg(feature = "cuda")]
fn stream_device_label(stream: &CudaStream) -> String {
    let ctx = stream.context();
    let name = ctx.name().unwrap_or_else(|_| "unknown-device".to_owned());
    let sm = ctx.compute_capability().map_or_else(
        |_| "sm_unknown".to_owned(),
        |(maj, min)| {
            GpuArch {
                major: maj,
                minor: min,
            }
            .sm_tag()
        },
    );
    format!("{name} ({sm})")
}

#[cfg(feature = "cuda")]
fn check_zero_status(status: &[u32], kernel: &str) -> Result<(), McError> {
    for (idx, &code) in status.iter().enumerate() {
        if code != 0 {
            let name = decode_kernel_status(code);
            let hint = kernel_status_hint(code);
            return Err(McError::Launch(format!(
                "kernel {kernel} reported error status {name} ({code}) \
                 at lane {idx}; hint: {hint}"
            )));
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn cuda_sync_enabled() -> bool {
    static SYNC_ENABLED: OnceLock<bool> = OnceLock::new();
    *SYNC_ENABLED.get_or_init(|| {
        let on = |name: &str| std::env::var(name).is_ok_and(|v| v.trim() == "1");
        on("ATOME_CUDA_SYNC") || on("ATOME_CUDA_SYNC_CHECK")
    })
}

/// Type- and extent-checked 1D CUDA kernel launch builder (`--features cuda`).
///
/// Mirrors `atome-nuclear/crates/atome-cuda/src/launch.rs::CheckedLaunch`:
/// validates every pushed argument's [`ParamKind`] and required buffer extent
/// inline (zero heap allocation per launch) and refuses to launch on any
/// mismatch, short device slice, grid/block rule violation, or thread-count
/// overflow.
#[cfg(feature = "cuda")]
pub struct GpuLaunch<'a> {
    stream: &'a CudaStream,
    args: cudarc::driver::LaunchArgs<'a>,
    desc: &'a KernelDescriptor,
    arg_idx: usize,
    shared_mem_bytes: u32,
    fault: Option<String>,
}

#[cfg(feature = "cuda")]
impl<'a> GpuLaunch<'a> {
    /// Starts a checked 1D launch of `func` against static descriptor `desc`.
    #[must_use]
    pub fn new(
        stream: &'a CudaStream,
        func: &'a CudaFunction,
        desc: &'a KernelDescriptor,
    ) -> Self {
        Self {
            stream,
            args: stream.launch_builder(func),
            desc,
            arg_idx: 0,
            shared_mem_bytes: 0,
            fault: None,
        }
    }

    /// Sets dynamic shared memory bytes per block for this launch.
    #[must_use]
    pub fn shared_mem(mut self, bytes: u32) -> Self {
        self.shared_mem_bytes = bytes;
        self
    }

    fn record_kind(&mut self, got: ParamKind) {
        if self.fault.is_none() {
            match self.desc.params.get(self.arg_idx) {
                Some(&expected) if expected == got => {}
                Some(&expected) => {
                    self.fault = Some(format!(
                        "kernel {} arg {}: expected {expected:?}, got {got:?}",
                        self.desc.name, self.arg_idx
                    ));
                }
                None => {
                    self.fault = Some(format!(
                        "kernel {} extra arg {}: expected {} params",
                        self.desc.name,
                        self.arg_idx,
                        self.desc.params.len()
                    ));
                }
            }
        }
        self.arg_idx += 1;
    }

    fn cover(&mut self, len: usize, need: usize) {
        if self.fault.is_none() && len < need {
            self.fault = Some(format!(
                "kernel {} arg {}: device slice len {len} < required {need}",
                self.desc.name, self.arg_idx
            ));
        }
    }

    /// Pushes a `uint32_t` scalar argument.
    #[must_use]
    pub fn u32(mut self, v: &'a u32) -> Self {
        cudarc::driver::PushKernelArg::arg(&mut self.args, v);
        self.record_kind(ParamKind::U32);
        self
    }

    /// Pushes a `uint64_t` scalar argument.
    #[must_use]
    pub fn u64(mut self, v: &'a u64) -> Self {
        cudarc::driver::PushKernelArg::arg(&mut self.args, v);
        self.record_kind(ParamKind::U64);
        self
    }

    /// Pushes an `f64` scalar argument.
    #[must_use]
    pub fn f64(mut self, v: &'a f64) -> Self {
        cudarc::driver::PushKernelArg::arg(&mut self.args, v);
        self.record_kind(ParamKind::F64);
        self
    }

    /// Pushes a read-only `uint8_t*` device slice covering `need` elements.
    #[must_use]
    pub fn const_u8(mut self, s: &'a CudaSlice<u8>, need: usize) -> Self {
        self.cover(s.len(), need);
        cudarc::driver::PushKernelArg::arg(&mut self.args, s);
        self.record_kind(ParamKind::ConstU8);
        self
    }

    /// Pushes a read-only `uint32_t*` device slice covering `need` elements.
    #[must_use]
    pub fn const_u32(mut self, s: &'a CudaSlice<u32>, need: usize) -> Self {
        self.cover(s.len(), need);
        cudarc::driver::PushKernelArg::arg(&mut self.args, s);
        self.record_kind(ParamKind::ConstU32);
        self
    }

    /// Pushes a read-only `uint64_t*` device slice covering `need` elements.
    #[must_use]
    pub fn const_u64(mut self, s: &'a CudaSlice<u64>, need: usize) -> Self {
        self.cover(s.len(), need);
        cudarc::driver::PushKernelArg::arg(&mut self.args, s);
        self.record_kind(ParamKind::ConstU64);
        self
    }

    /// Pushes a read-only `f64*` device slice covering `need` elements.
    #[must_use]
    pub fn const_f64(mut self, s: &'a CudaSlice<f64>, need: usize) -> Self {
        self.cover(s.len(), need);
        cudarc::driver::PushKernelArg::arg(&mut self.args, s);
        self.record_kind(ParamKind::ConstF64);
        self
    }

    /// Pushes a mutable `uint8_t*` device slice covering `need` elements.
    #[must_use]
    pub fn mut_u8(mut self, s: &'a mut CudaSlice<u8>, need: usize) -> Self {
        self.cover(s.len(), need);
        cudarc::driver::PushKernelArg::arg(&mut self.args, s);
        self.record_kind(ParamKind::MutU8);
        self
    }

    /// Pushes a mutable `uint32_t*` device slice covering `need` elements.
    #[must_use]
    pub fn mut_u32(mut self, s: &'a mut CudaSlice<u32>, need: usize) -> Self {
        self.cover(s.len(), need);
        cudarc::driver::PushKernelArg::arg(&mut self.args, s);
        self.record_kind(ParamKind::MutU32);
        self
    }

    /// Pushes a mutable `uint64_t*` device slice covering `need` elements.
    #[must_use]
    pub fn mut_u64(mut self, s: &'a mut CudaSlice<u64>, need: usize) -> Self {
        self.cover(s.len(), need);
        cudarc::driver::PushKernelArg::arg(&mut self.args, s);
        self.record_kind(ParamKind::MutU64);
        self
    }

    /// Pushes a mutable `f64*` device slice covering `need` elements.
    #[must_use]
    pub fn mut_f64(mut self, s: &'a mut CudaSlice<f64>, need: usize) -> Self {
        self.cover(s.len(), need);
        cudarc::driver::PushKernelArg::arg(&mut self.args, s);
        self.record_kind(ParamKind::MutF64);
        self
    }

    /// Validates all recorded parameter kinds, buffer extents, grid/block rules,
    /// and thread-count overflow, then dispatches the 1D CUDA kernel launch.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Launch`] on any validation or driver launch failure.
    pub fn launch_1d(mut self, grid: u32, block: u32) -> Result<(), McError> {
        if let Some(msg) = self.fault {
            return Err(McError::Launch(msg));
        }
        if !self.desc.grid_rule.accepts(grid) {
            return Err(McError::Launch(format!(
                "kernel {} rejected grid {grid} (rule {:?})",
                self.desc.name, self.desc.grid_rule
            )));
        }
        if !self.desc.block_rule.accepts(block) {
            return Err(McError::Launch(format!(
                "kernel {} rejected block {block} (rule {:?})",
                self.desc.name, self.desc.block_rule
            )));
        }
        if grid.checked_mul(block).is_none() {
            return Err(McError::Launch(format!(
                "kernel {} launch {grid} * {block} overflows u32",
                self.desc.name
            )));
        }
        if self.arg_idx != self.desc.params.len() {
            return Err(McError::Launch(format!(
                "kernel {} param count mismatch: expected {}, got {}",
                self.desc.name,
                self.desc.params.len(),
                self.arg_idx
            )));
        }
        let cfg = cudarc::driver::LaunchConfig {
            grid_dim: (grid, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: self.shared_mem_bytes,
        };
        // ---------------------------------- UNSAFE ---------------------------------- //
        // SAFETY: all `self.arg_idx` pushed arguments matched `self.desc.params`
        // exactly, every device slice met its required element extent, grid and
        // block dimensions satisfied `self.desc` rules without overflowing `u32`,
        // and all pushed device buffers are owned by the caller for `launch`.
        unsafe { self.args.launch(cfg) }.map_err(|e| {
            let dev = stream_device_label(self.stream);
            let (gx, gy, gz) = cfg.grid_dim;
            let (bx, by, bz) = cfg.block_dim;
            let smem = cfg.shared_mem_bytes;
            McError::Launch(format!(
                "CUDA launch {} failed on {dev} \
                 grid=({gx},{gy},{gz}) block=({bx},{by},{bz}) \
                 shared_mem_bytes={smem}: {e}; \
                 hint: set ATOME_CUDA_SYNC_CHECK=1 for synchronous localization",
                self.desc.name
            ))
        })?;
        // ---------------------------------- UNSAFE ---------------------------------- //
        if cuda_sync_enabled() {
            self.stream.synchronize().map_err(|e| {
                McError::Launch(format!("CUDA sync {} failed: {e:?}", self.desc.name))
            })?;
        }
        Ok(())
    }
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvrtc_options_always_pin_hardened_flags() {
        let opts = PtxDiskCache::nvrtc_options(
            GpuArch::BLACKWELL_RTX,
            &["-DATOME_EXTRA=1".to_owned()],
        );
        assert_eq!(
            opts.first().map(String::as_str),
            Some("--gpu-architecture=compute_120")
        );
        for required in NVRTC_HARDENED_FLAGS {
            assert!(
                opts.iter().any(|o| o == required),
                "missing required hardened NVRTC flag: {required}"
            );
        }
        assert_eq!(opts.last().map(String::as_str), Some("-DATOME_EXTRA=1"));
    }

    #[test]
    fn cache_key_sensitive_to_arch_nvrtc_flags_and_source() {
        let src = embedded_kernel_source("compact_queue").unwrap_or("");
        assert_ne!(src, "");
        let opts_bw = PtxDiskCache::nvrtc_options(GpuArch::BLACKWELL_RTX, &[]);
        let opts_hp = PtxDiskCache::nvrtc_options(GpuArch::HOPPER, &[]);
        let k1 = PtxDiskCache::cache_key_with_nvrtc(
            GpuArch::BLACKWELL_RTX,
            "nvrtc-12.8",
            &opts_bw,
            src,
        );
        let k2 = PtxDiskCache::cache_key_with_nvrtc(
            GpuArch::BLACKWELL_RTX,
            "nvrtc-13.0",
            &opts_bw,
            src,
        );
        let k3 = PtxDiskCache::cache_key_with_nvrtc(
            GpuArch::HOPPER,
            "nvrtc-12.8",
            &opts_hp,
            src,
        );
        let k4 = PtxDiskCache::cache_key_with_nvrtc(
            GpuArch::BLACKWELL_RTX,
            "nvrtc-12.8",
            &opts_bw,
            "extern \"C\" __global__ void other() {}",
        );
        assert_eq!(k1.len(), 64);
        assert_ne!(k1, k2);
        assert_ne!(k1, k3);
        assert_ne!(k1, k4);
    }

    #[test]
    fn ptx_disk_cache_roundtrips_and_rejects_empty() -> Result<(), McError> {
        let dir = std::env::temp_dir()
            .join(format!("atome_mc_ptx_cache_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let cache = PtxDiskCache::new(&dir);
        let arch = GpuArch::BLACKWELL_RTX;
        let opts = PtxDiskCache::nvrtc_options(arch, &[]);
        let src = embedded_kernel_source("reduce_tallies")
            .ok_or_else(|| McError::Launch("missing reduce_tallies".into()))?;
        assert_eq!(cache.load_cached(arch, "reduce_tallies", &opts, src)?, None);
        assert!(
            cache
                .store_cached(arch, "reduce_tallies", &opts, src, "   ")
                .is_err()
        );
        let ptx = ".version 8.7\n.target sm_120\n";
        let _path = cache.store_cached(arch, "reduce_tallies", &opts, src, ptx)?;
        assert_eq!(
            cache.load_cached(arch, "reduce_tallies", &opts, src)?,
            Some(ptx.to_owned())
        );
        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn decode_kernel_status_covers_all_defined_codes() {
        let expected = [
            (0, "ok"),
            (1, "k_err_xs_grid"),
            (2, "k_err_xs_material"),
            (3, "k_err_xs_energy"),
            (4, "k_err_xs_values"),
            (5, "k_err_rng_exhausted"),
            (6, "k_err_majorant"),
            (7, "k_err_invalid_zone"),
            (8, "k_err_crossing_budget"),
            (9, "k_err_invalid_hit"),
            (10, "k_err_collision_budget"),
            (11, "k_err_invalid_xs"),
            (12, "k_err_invalid_nu"),
            (13, "k_err_fission_unsupported"),
            (14, "k_err_bad_flag"),
            (15, "k_err_overflow"),
            (16, "k_err_nonfinite_input"),
            (17, "k_err_nonfinite_output"),
            (18, "k_err_empty_reduction"),
        ];
        for (code, name) in expected {
            assert_eq!(decode_kernel_status(code), name);
        }
        assert_eq!(decode_kernel_status(19), "unknown_status");
        assert_eq!(decode_kernel_status(u32::MAX), "unknown_status");
    }

    #[test]
    fn ecc_warning_only_fires_when_disabled() {
        let mut info = GpuDeviceInfo {
            ordinal: 0,
            name: "RTX PRO 6000 Blackwell".to_owned(),
            arch: GpuArch::BLACKWELL_RTX,
            ecc_enabled: true,
            cuda_version: "12.8".to_owned(),
            total_vram_bytes: 96 * 1024 * 1024 * 1024,
        };
        assert!(info.ecc_warning().is_none());
        info.ecc_enabled = false;
        assert!(info.ecc_warning().is_some());
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_runtime_fails_closed_gracefully_without_driver() {
        if !cuda_libraries_present() {
            assert!(CudaRuntime::try_init(0).is_err());
        }
    }

    #[cfg(feature = "cuda")]
    #[allow(
        clippy::print_stderr,
        reason = "GPU test helper reports graceful skips when no driver is present"
    )]
    fn gpu_or_skip(test_name: &str) -> Option<(CudaRuntime, PtxDiskCache)> {
        let require = std::env::var("ATOME_REQUIRE_GPU").is_ok_and(|v| v.trim() == "1");
        let skip = |why: &str| -> Option<(CudaRuntime, PtxDiskCache)> {
            assert!(
                !require,
                "{test_name}: GPU required (ATOME_REQUIRE_GPU=1) but {why}"
            );
            eprintln!("[gpu-test] {test_name}: skipped ({why})");
            None
        };
        if !cuda_libraries_present() {
            return skip("no CUDA driver or NVRTC library");
        }
        let rt = match CudaRuntime::try_init(0) {
            Ok(rt) => rt,
            Err(e) => return skip(&format!("no usable device: {e}")),
        };
        let cache = PtxDiskCache::from_env_or_temp("atome_mc_gpu_tests");
        Some((rt, cache))
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn gpu_compact_queue_matches_cpu_compactor_bit_exact() -> Result<(), McError> {
        use atome_mc_kernel::compact::{Compact, Compactor};

        let Some((rt, cache)) = gpu_or_skip("gpu_compact_queue_matches_cpu_compactor")
        else {
            return Ok(());
        };
        let n = 1_500_usize;
        let mut queue_in = Vec::with_capacity(n);
        let mut keep_u8 = Vec::with_capacity(n);
        let mut keep_bool = Vec::with_capacity(n);
        for i in 0..n {
            let val = u32::try_from((i * 7 + 13) % 10_000)
                .map_err(|_| McError::Launch("test value overflow".into()))?;
            let flag = (i % 3 == 0) || (i % 7 == 1);
            queue_in.push(val);
            keep_u8.push(u8::from(flag));
            keep_bool.push(flag);
        }
        let plan = Compactor.plan(&keep_bool)?;
        let cpu_q = Compactor.apply(&plan, &queue_in)?;
        let cpu_off: Vec<u32> = plan.offsets;
        let cpu_kept = plan.kept;

        let (gpu_q, gpu_off, gpu_kept) =
            rt.gpu_compact_queue(&cache, &queue_in, &keep_u8)?;
        assert_eq!(gpu_kept, cpu_kept);
        assert_eq!(gpu_off, cpu_off);
        assert_eq!(gpu_q, cpu_q);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn gpu_reduce_tallies_matches_cpu_and_golden_bit_exact() -> Result<(), McError> {
        use crate::reduce::canonical_reduce_f64;

        let Some((rt, cache)) = gpu_or_skip("gpu_reduce_tallies_matches_cpu_and_golden")
        else {
            return Ok(());
        };
        // Fixture 1: 1,000 x 3 non-associative golden test matching reduce.rs.
        let n_lanes = 1_000_usize;
        let n_tallies = 3_usize;
        let mut scratch = Vec::with_capacity(n_lanes * n_tallies);
        for i in 0_u32..1000 {
            let v = if i == 0 {
                1.0e16
            } else if i == 256 {
                -1.0e16
            } else {
                let sign = if i % 3 == 0 { -1.0 } else { 1.0 };
                sign * (0.125 + f64::from((i * 17) % 97) * 1.0e-4)
            };
            scratch.push(v);
        }
        for t in 1..n_tallies {
            let t_f = f64::from(u32::try_from(t + 1).unwrap_or(1));
            for i in 0..n_lanes {
                let i_f = f64::from(u32::try_from(i).unwrap_or(0));
                scratch.push(t_f * (1.0 / (i_f + 1.0)));
            }
        }
        let gpu_out = rt.gpu_reduce_tallies(&cache, &scratch, n_lanes, n_tallies)?;
        assert_eq!(gpu_out.len(), n_tallies);
        for t in 0..n_tallies {
            let slice = &scratch[t * n_lanes..(t + 1) * n_lanes];
            let cpu_val = canonical_reduce_f64(slice)?;
            let gpu_val = gpu_out.get(t).copied().unwrap_or(f64::NAN);
            assert_eq!(gpu_val.to_bits(), cpu_val.to_bits());
        }
        assert_eq!(
            gpu_out.first().copied().unwrap_or(f64::NAN).to_bits(),
            0x4035_07a7_86c2_2683
        );

        // Fixture 2: 66,000 x 2 multi-chunk Pass 2 (258 blocks > 256 chunk stride).
        let big_lanes = 66_000_usize;
        let big_tallies = 2_usize;
        let mut big_scratch = Vec::with_capacity(big_lanes * big_tallies);
        for t in 0..big_tallies {
            let t_f = f64::from(u32::try_from(t + 1).unwrap_or(1));
            for i in 0..big_lanes {
                let i_f = f64::from(u32::try_from(i).unwrap_or(0));
                big_scratch.push((t_f * 0.25) / (i_f + 1.0));
            }
        }
        let big_gpu =
            rt.gpu_reduce_tallies(&cache, &big_scratch, big_lanes, big_tallies)?;
        assert_eq!(big_gpu.len(), big_tallies);
        for t in 0..big_tallies {
            let slice = &big_scratch[t * big_lanes..(t + 1) * big_lanes];
            let cpu_val = canonical_reduce_f64(slice)?;
            let gpu_val = big_gpu.get(t).copied().unwrap_or(f64::NAN);
            assert_eq!(gpu_val.to_bits(), cpu_val.to_bits());
        }
        Ok(())
    }
}
