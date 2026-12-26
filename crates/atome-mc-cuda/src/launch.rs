// SPDX-License-Identifier: MIT

//! # Launch — `CheckedLaunch` and the `KernelSig` registry
//!
//! Host-side kernel signature registry and fail-closed launch validation
//! covering all six event-based CUDA kernels (`xs_lookup`, `advance_track`,
//! `surface_cross`, `collision`, `compact_queue`, `reduce_tallies`).
//!
//! Mirrors `atome-nuclear`'s `CheckedLaunch` discipline:
//!
//! - Zero-work launches (`n == 0`), zero grid/block dimensions, thread-count
//!   overflow, out-of-range devices, and excessive shared memory are rejected
//!   before any driver boundary.
//! - Every `.cu` source is embedded via `include_str!` and audited by unit
//!   tests confirming 1-to-1 entry-point/parameter alignment and balanced
//!   Faial `/*@ ... @*/` DRF annotation blocks.

use atome_mc_kernel::error::McError;

// - constants section                                                                - //

/// Default 1D CUDA thread block size shared across all six MC kernels.
pub const DEFAULT_BLOCK_DIM: u32 = 256;

/// Architectural CUDA limit on threads per block (all compute capabilities).
pub const CUDA_MAX_BLOCK_DIM: u32 = 1024;

/// Canonical names of the six primary event-based CUDA kernels.
pub const KERNEL_NAMES: [&str; 6] = [
    "xs_lookup",
    "advance_track",
    "surface_cross",
    "collision",
    "compact_queue",
    "reduce_tallies",
];

/// Hardened NVRTC compilation flags required for IEEE-754 bitwise parity
/// (see `opgraph/NVRTC_FLAGS.md`).
pub const NVRTC_HARDENED_FLAGS: [&str; 5] = [
    "--std=c++20",
    "--fmad=false",
    "--ftz=false",
    "--prec-div=true",
    "--prec-sqrt=true",
];

/// Embedded production `.cu` kernel sources paired with their module stem.
pub const KERNEL_SOURCES: [(&str, &str); 6] = [
    ("xs_lookup", include_str!("../kernels/xs_lookup.cu")),
    ("advance_track", include_str!("../kernels/advance_track.cu")),
    ("surface_cross", include_str!("../kernels/surface_cross.cu")),
    ("collision", include_str!("../kernels/collision.cu")),
    ("compact_queue", include_str!("../kernels/compact_queue.cu")),
    (
        "reduce_tallies",
        include_str!("../kernels/reduce_tallies.cu"),
    ),
];

// - enumerations section                                                             - //

/// Kind of one parameter in an embedded `.cu` `extern "C" __global__` signature.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParamKind {
    /// `atome_mc::uint32_t` scalar.
    U32,
    /// `atome_mc::uint64_t` scalar.
    U64,
    /// `atome_mc::f64` scalar.
    F64,
    /// `const atome_mc::uint8_t*` pointer.
    ConstU8,
    /// `const atome_mc::uint32_t*` pointer.
    ConstU32,
    /// `const atome_mc::uint64_t*` pointer.
    ConstU64,
    /// `const atome_mc::f64*` pointer.
    ConstF64,
    /// `atome_mc::uint8_t*` mutable pointer.
    MutU8,
    /// `atome_mc::uint32_t*` mutable pointer.
    MutU32,
    /// `atome_mc::uint64_t*` mutable pointer.
    MutU64,
    /// `atome_mc::f64*` mutable pointer.
    MutF64,
}

/// Block-size rule enforced by a kernel's shared-memory layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockRule {
    /// Any valid positive block size up to the device limit.
    Any,
    /// Exact block thread count (fixed 256-lane scan / reduction trees).
    Exact(u32),
}

impl BlockRule {
    /// Returns `true` when `block` satisfies this kernel's block-size rule.
    #[must_use]
    pub const fn accepts(self, block: u32) -> bool {
        if block == 0 || block > CUDA_MAX_BLOCK_DIM {
            return false;
        }
        match self {
            Self::Any => true,
            Self::Exact(required) => block == required,
        }
    }
}

/// Grid X-dimension rule enforced by a kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GridRule {
    /// Any positive grid dimension up to the device limit.
    Any,
    /// Kernel requires a single CTA along X (`grid == 1`).
    SingleBlock,
}

impl GridRule {
    /// Returns `true` when `grid` satisfies this kernel's grid-size rule.
    #[must_use]
    pub const fn accepts(self, grid: u32) -> bool {
        if grid == 0 {
            return false;
        }
        match self {
            Self::Any => true,
            Self::SingleBlock => grid == 1,
        }
    }
}

// - structures section                                                               - //

/// Static metadata for one `extern "C" __global__` entry point in `kernels/*.cu`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelDescriptor {
    /// `.cu` file stem.
    pub module: &'static str,
    /// `extern "C"` kernel function name.
    pub name: &'static str,
    /// Required block-size rule.
    pub block_rule: BlockRule,
    /// Required grid-size rule.
    pub grid_rule: GridRule,
    /// Static `__shared__` memory footprint inside the kernel (bytes).
    pub static_shared_bytes: u32,
    /// Parameter kinds in exact `.cu` declaration order.
    pub params: &'static [ParamKind],
}

use ParamKind::{
    ConstF64, ConstU8, ConstU32, ConstU64, F64, MutF64, MutU8, MutU32, MutU64, U32, U64,
};

/// Complete catalog of every `extern "C" __global__` entry point across all
/// six embedded `.cu` files (verified against `.cu` sources by unit tests).
#[rustfmt::skip]
pub const KERNEL_CATALOG: &[KernelDescriptor] = &[
    KernelDescriptor {
        module: "xs_lookup",
        name: "xs_lookup",
        block_rule: BlockRule::Any,
        grid_rule: GridRule::Any,
        static_shared_bytes: 0,
        params: &[
            ConstU32, ConstF64, ConstU32, ConstF64, ConstF64, ConstF64, ConstF64,
            MutF64, MutF64, MutF64, MutU32, MutF64, MutU32, MutU32,
            U32, U32, U32, U32,
        ],
    },
    KernelDescriptor {
        module: "xs_lookup",
        name: "xs_lookup_hashed",
        block_rule: BlockRule::Any,
        grid_rule: GridRule::Any,
        static_shared_bytes: 0,
        params: &[
            ConstU32, ConstF64, ConstU32, ConstF64, ConstU32,
            ConstF64, ConstF64, ConstF64,
            MutF64, MutF64, MutF64, MutU32, MutF64, MutU32, MutU32,
            F64, F64, U32, U32, U32, U32, U32,
        ],
    },
    KernelDescriptor {
        module: "advance_track",
        name: "advance_track",
        block_rule: BlockRule::Any,
        grid_rule: GridRule::Any,
        static_shared_bytes: 0,
        params: &[
            ConstU32, MutF64, MutF64, MutF64, ConstF64, ConstF64, ConstF64,
            ConstU64, ConstU64, MutU64, ConstU8, ConstF64, ConstF64, ConstF64,
            MutF64, MutU32, MutU32, U64, U32, U32,
        ],
    },
    KernelDescriptor {
        module: "surface_cross",
        name: "surface_cross",
        block_rule: BlockRule::Any,
        grid_rule: GridRule::Any,
        static_shared_bytes: 0,
        params: &[
            ConstU32, MutF64, MutF64, MutF64, ConstF64, ConstF64, ConstF64, ConstF64,
            MutU32, MutU32, MutU32, ConstF64, ConstU8,
            ConstF64, ConstF64, ConstF64, ConstF64, ConstF64, ConstF64, ConstU32,
            MutU32, MutU8, MutF64, MutU32, U32, U32, U32,
        ],
    },
    KernelDescriptor {
        module: "collision",
        name: "collision",
        block_rule: BlockRule::Any,
        grid_rule: GridRule::Any,
        static_shared_bytes: 0,
        params: &[
            ConstU32, MutF64, MutF64, MutF64, ConstF64, ConstU64, ConstU64, MutU64,
            MutU32, ConstF64, ConstF64, ConstF64, ConstF64,
            MutU32, MutU32, MutF64, MutU32, F64, U64, U32, U32,
        ],
    },
    KernelDescriptor {
        module: "compact_queue",
        name: "compact_queue_block_scan",
        block_rule: BlockRule::Exact(256),
        grid_rule: GridRule::Any,
        static_shared_bytes: 1056,
        params: &[ConstU8, MutU32, MutU32, MutU32, U32],
    },
    KernelDescriptor {
        module: "compact_queue",
        name: "compact_queue_scan_blocks",
        block_rule: BlockRule::Exact(256),
        grid_rule: GridRule::SingleBlock,
        static_shared_bytes: 0,
        params: &[ConstU32, MutU32, MutU32, MutU32, U32],
    },
    KernelDescriptor {
        module: "compact_queue",
        name: "compact_queue",
        block_rule: BlockRule::Exact(256),
        grid_rule: GridRule::Any,
        static_shared_bytes: 0,
        params: &[
            ConstU32, ConstU8, ConstU32, ConstU32, ConstU32,
            MutU32, MutU32, MutU32, U32,
        ],
    },
    KernelDescriptor {
        module: "reduce_tallies",
        name: "reduce_tallies_pass1",
        block_rule: BlockRule::Exact(256),
        grid_rule: GridRule::Any,
        static_shared_bytes: 2048,
        params: &[ConstF64, MutF64, MutU32, U32, U32, U32],
    },
    KernelDescriptor {
        module: "reduce_tallies",
        name: "reduce_tallies",
        block_rule: BlockRule::Any,
        grid_rule: GridRule::Any,
        static_shared_bytes: 3072,
        params: &[ConstF64, ConstU32, MutF64, MutU32, U32, U32, U32],
    },
];

/// Static kernel signature descriptor (contracts C30/C36).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelSig {
    /// Kernel name (must match the `.cu` entry point).
    pub name: &'static str,
    /// Grid dimension (blocks).
    pub grid: u32,
    /// Block dimension (threads).
    pub block: u32,
    /// Dynamic shared memory per block (bytes).
    pub shared_bytes: u32,
}

/// A launch configuration checked at construction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckedLaunch {
    /// Kernel signature.
    pub sig: KernelSig,
    /// Device ordinal.
    pub device: u32,
}

/// Explicit device limits used by host-side validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceLimits {
    /// Number of visible device ordinals.
    pub device_count: u32,
    /// Maximum grid dimension along X.
    pub max_grid: u32,
    /// Maximum block dimension along X.
    pub max_block: u32,
    /// Maximum dynamic shared memory per block (bytes).
    pub max_shared_bytes: u32,
}

impl DeviceLimits {
    /// Baseline CUDA SM 7.0+ limits suitable for host-side validation.
    #[must_use]
    pub const fn cuda_baseline() -> Self {
        Self {
            device_count: 1,
            max_grid: 2_147_483_647,
            max_block: CUDA_MAX_BLOCK_DIM,
            max_shared_bytes: 49_152,
        }
    }
}

/// Kernel signature registry and launch validation contract.
pub trait LaunchRegistry {
    /// Registers a kernel signature after validating its dimensions.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Launch`] on empty/duplicate names, zero
    /// dimensions, or thread-count overflow.
    fn register(&mut self, sig: KernelSig) -> Result<(), McError>;

    /// Validates a launch against its signature and explicit limits.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Launch`] when the signature is unregistered
    /// or any device/resource limit is exceeded.
    fn validate(
        &self,
        launch: &CheckedLaunch,
        limits: &DeviceLimits,
    ) -> Result<(), McError>;

    /// Registered signatures in insertion order.
    fn signatures(&self) -> &[KernelSig];
}

/// Host-side signature registry.
///
/// ```
/// use atome_mc_cuda::launch::{
///     CheckedLaunch, DeviceLimits, LaunchRegistry, Registry,
/// };
/// use atome_mc_kernel::error::McError;
///
/// # fn main() -> Result<(), McError> {
/// let registry = Registry::with_standard_kernels(1024, 4)?;
/// assert_eq!(registry.signatures().len(), 6);
/// let limits = DeviceLimits::cuda_baseline();
/// let launch = CheckedLaunch::from_registered(&registry, "xs_lookup", 0, &limits)?;
/// assert_eq!(launch.sig.grid, 4);
/// assert_eq!(launch.sig.block, 256);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Default)]
pub struct Registry {
    sigs: Vec<KernelSig>,
}

// - functions section                                                                - //

/// Returns the hardened NVRTC flag slice assumed by all six `.cu` kernels.
#[must_use]
pub const fn nvrtc_flags() -> &'static [&'static str] {
    &NVRTC_HARDENED_FLAGS
}

/// Looks up the static [`KernelDescriptor`] for an embedded `.cu` entry point.
#[must_use]
pub fn kernel_descriptor(name: &str) -> Option<&'static KernelDescriptor> {
    KERNEL_CATALOG.iter().find(|desc| desc.name == name)
}

/// Computes `ceil(n_items / block)` fail-closed: rejects `n_items == 0`,
/// `block == 0`, `block > CUDA_MAX_BLOCK_DIM`, and `grid * block` overflow.
///
/// # Errors
///
/// Returns [`McError::Launch`] when work size or block size is invalid or
/// total launched threads would overflow `u32`.
pub fn grid_for_work(n_items: u32, block: u32) -> Result<u32, McError> {
    if n_items == 0 {
        return Err(McError::Launch(
            "zero work items: empty kernel launch rejected".into(),
        ));
    }
    if block == 0 || block > CUDA_MAX_BLOCK_DIM {
        #[cfg(kani)]
        return Err(McError::Launch("invalid block dimension".into()));
        #[cfg(not(kani))]
        return Err(McError::Launch(format!(
            "invalid block dimension {block} (must be in 1..={CUDA_MAX_BLOCK_DIM})"
        )));
    }
    let grid = n_items.div_ceil(block);
    if grid.checked_mul(block).is_none() {
        #[cfg(kani)]
        return Err(McError::Launch("launch grid * block overflows u32".into()));
        #[cfg(not(kani))]
        return Err(McError::Launch(format!(
            "launch grid {grid} * block {block} overflows u32"
        )));
    }
    Ok(grid)
}

impl CheckedLaunch {
    /// Constructs and validates a [`CheckedLaunch`] against `registry` and
    /// `limits` in one step.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Launch`] if validation fails.
    pub fn new(
        registry: &Registry,
        sig: KernelSig,
        device: u32,
        limits: &DeviceLimits,
    ) -> Result<Self, McError> {
        let launch = Self { sig, device };
        registry.validate(&launch, limits)?;
        Ok(launch)
    }

    /// Constructs a validated launch from an already-registered kernel name.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Launch`] if `name` is unregistered or fails device
    /// limit validation.
    pub fn from_registered(
        registry: &Registry,
        name: &str,
        device: u32,
        limits: &DeviceLimits,
    ) -> Result<Self, McError> {
        let sig = registry
            .find(name)
            .ok_or_else(|| McError::Launch(format!("unregistered kernel: {name}")))?
            .clone();
        Self::new(registry, sig, device, limits)
    }

    /// Constructs a validated launch for `n_items` work elements using
    /// fail-closed [`grid_for_work`] sizing.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Launch`] on zero `n_items`, invalid dimensions, or
    /// mismatch against the registered signature.
    pub fn for_work(
        registry: &Registry,
        name: &'static str,
        n_items: u32,
        block: u32,
        shared_bytes: u32,
        device: u32,
        limits: &DeviceLimits,
    ) -> Result<Self, McError> {
        let grid = grid_for_work(n_items, block)?;
        Self::new(
            registry,
            KernelSig {
                name,
                grid,
                block,
                shared_bytes,
            },
            device,
            limits,
        )
    }
}

impl Registry {
    /// Creates an empty kernel signature registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a registry populated with all six standard event-based MC
    /// kernels sized for `n_lanes` active neutrons and `n_tallies` tallies.
    ///
    /// Rejects `n_lanes == 0` or `n_tallies == 0` fail-closed.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Launch`] on zero work counts or dimension overflow.
    pub fn with_standard_kernels(n_lanes: u32, n_tallies: u32) -> Result<Self, McError> {
        let lane_grid = grid_for_work(n_lanes, DEFAULT_BLOCK_DIM)?;
        let tally_grid = grid_for_work(n_tallies, DEFAULT_BLOCK_DIM)?;
        let mut reg = Self::new();
        for name in [
            "xs_lookup",
            "advance_track",
            "surface_cross",
            "collision",
            "compact_queue",
        ] {
            reg.register(KernelSig {
                name,
                grid: lane_grid,
                block: DEFAULT_BLOCK_DIM,
                shared_bytes: 0,
            })?;
        }
        reg.register(KernelSig {
            name: "reduce_tallies",
            grid: tally_grid,
            block: DEFAULT_BLOCK_DIM,
            shared_bytes: 0,
        })?;
        Ok(reg)
    }

    /// Creates a registry populated with all ten `.cu` entry points
    /// (including `xs_lookup_hashed` and multi-phase scan/reduction helper
    /// entry points) sized for `n_lanes` lanes and `n_tallies` tallies.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Launch`] on zero work counts or dimension overflow.
    pub fn with_all_entry_points(n_lanes: u32, n_tallies: u32) -> Result<Self, McError> {
        let lane_grid = grid_for_work(n_lanes, DEFAULT_BLOCK_DIM)?;
        let pass1_grid = lane_grid.checked_mul(n_tallies).ok_or_else(|| {
            McError::Launch("reduce_tallies_pass1 grid overflows u32".into())
        })?;
        let mut reg = Self::with_standard_kernels(n_lanes, n_tallies)?;
        reg.register(KernelSig {
            name: "xs_lookup_hashed",
            grid: lane_grid,
            block: DEFAULT_BLOCK_DIM,
            shared_bytes: 0,
        })?;
        reg.register(KernelSig {
            name: "compact_queue_block_scan",
            grid: lane_grid,
            block: DEFAULT_BLOCK_DIM,
            shared_bytes: 0,
        })?;
        reg.register(KernelSig {
            name: "compact_queue_scan_blocks",
            grid: 1,
            block: DEFAULT_BLOCK_DIM,
            shared_bytes: 0,
        })?;
        reg.register(KernelSig {
            name: "reduce_tallies_pass1",
            grid: pass1_grid,
            block: DEFAULT_BLOCK_DIM,
            shared_bytes: 0,
        })?;
        Ok(reg)
    }

    /// Finds a registered signature by kernel name.
    #[must_use]
    pub fn find(&self, name: &str) -> Option<&KernelSig> {
        self.sigs.iter().find(|sig| sig.name == name)
    }
}

impl LaunchRegistry for Registry {
    fn register(&mut self, sig: KernelSig) -> Result<(), McError> {
        if sig.name.trim().is_empty() {
            return Err(McError::Launch("kernel name must not be empty".into()));
        }
        if self.sigs.iter().any(|existing| existing.name == sig.name) {
            #[cfg(kani)]
            return Err(McError::Launch("duplicate kernel registration".into()));
            #[cfg(not(kani))]
            return Err(McError::Launch(format!(
                "duplicate kernel registration: {}",
                sig.name
            )));
        }
        if sig.grid == 0 || sig.block == 0 {
            #[cfg(kani)]
            return Err(McError::Launch("zero grid or block dimension".into()));
            #[cfg(not(kani))]
            return Err(McError::Launch(format!(
                "kernel {} has zero grid ({}) or block ({})",
                sig.name, sig.grid, sig.block
            )));
        }
        if sig.grid.checked_mul(sig.block).is_none() {
            #[cfg(kani)]
            return Err(McError::Launch("kernel total threads overflows u32".into()));
            #[cfg(not(kani))]
            return Err(McError::Launch(format!(
                "kernel {} total threads {} * {} overflows u32",
                sig.name, sig.grid, sig.block
            )));
        }
        if let Some(desc) = kernel_descriptor(sig.name) {
            if !desc.block_rule.accepts(sig.block) {
                #[cfg(kani)]
                return Err(McError::Launch("kernel violates block rule".into()));
                #[cfg(not(kani))]
                return Err(McError::Launch(format!(
                    "kernel {} violates block rule {:?} with block {}",
                    sig.name, desc.block_rule, sig.block
                )));
            }
            if !desc.grid_rule.accepts(sig.grid) {
                #[cfg(kani)]
                return Err(McError::Launch("kernel violates grid rule".into()));
                #[cfg(not(kani))]
                return Err(McError::Launch(format!(
                    "kernel {} violates grid rule {:?} with grid {}",
                    sig.name, desc.grid_rule, sig.grid
                )));
            }
        }
        self.sigs.push(sig);
        Ok(())
    }

    fn validate(
        &self,
        launch: &CheckedLaunch,
        limits: &DeviceLimits,
    ) -> Result<(), McError> {
        let Some(registered) = self.find(launch.sig.name) else {
            #[cfg(kani)]
            return Err(McError::Launch("unregistered kernel".into()));
            #[cfg(not(kani))]
            return Err(McError::Launch(format!(
                "unregistered kernel: {}",
                launch.sig.name
            )));
        };
        if registered != &launch.sig {
            #[cfg(kani)]
            return Err(McError::Launch("launch signature mismatch".into()));
            #[cfg(not(kani))]
            return Err(McError::Launch(format!(
                "launch signature mismatch for {}: expected {:?}, got {:?}",
                launch.sig.name, registered, launch.sig
            )));
        }
        if limits.device_count == 0 || launch.device >= limits.device_count {
            #[cfg(kani)]
            return Err(McError::Launch(
                "device ordinal outside device_count".into(),
            ));
            #[cfg(not(kani))]
            return Err(McError::Launch(format!(
                "device ordinal {} outside device_count {}",
                launch.device, limits.device_count
            )));
        }
        if launch.sig.grid == 0 || launch.sig.grid > limits.max_grid {
            #[cfg(kani)]
            return Err(McError::Launch("grid outside device limits".into()));
            #[cfg(not(kani))]
            return Err(McError::Launch(format!(
                "grid {} outside 1..={}",
                launch.sig.grid, limits.max_grid
            )));
        }
        if launch.sig.block == 0 || launch.sig.block > limits.max_block {
            #[cfg(kani)]
            return Err(McError::Launch("block outside device limits".into()));
            #[cfg(not(kani))]
            return Err(McError::Launch(format!(
                "block {} outside 1..={}",
                launch.sig.block, limits.max_block
            )));
        }
        if launch.sig.shared_bytes > limits.max_shared_bytes {
            #[cfg(kani)]
            return Err(McError::Launch("shared_bytes exceeds device limit".into()));
            #[cfg(not(kani))]
            return Err(McError::Launch(format!(
                "shared_bytes {} exceeds limit {}",
                launch.sig.shared_bytes, limits.max_shared_bytes
            )));
        }
        if launch.sig.grid.checked_mul(launch.sig.block).is_none() {
            return Err(McError::Launch("launch grid * block overflows u32".into()));
        }
        if let Some(desc) = kernel_descriptor(launch.sig.name) {
            let total_shared = launch
                .sig
                .shared_bytes
                .checked_add(desc.static_shared_bytes)
                .ok_or_else(|| McError::Launch("shared memory bytes overflow".into()))?;
            if total_shared > limits.max_shared_bytes {
                #[cfg(kani)]
                return Err(McError::Launch("total shared bytes exceeds limit".into()));
                #[cfg(not(kani))]
                return Err(McError::Launch(format!(
                    "static + dynamic shared bytes {total_shared} exceeds limit {}",
                    limits.max_shared_bytes
                )));
            }
        }
        Ok(())
    }

    fn signatures(&self) -> &[KernelSig] {
        &self.sigs
    }
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;

    fn kind_of_cuda_type(ty: &str) -> Option<ParamKind> {
        Some(match ty {
            "atome_mc::uint32_t" => ParamKind::U32,
            "atome_mc::uint64_t" => ParamKind::U64,
            "atome_mc::f64" => ParamKind::F64,
            "const atome_mc::uint8_t*" => ParamKind::ConstU8,
            "const atome_mc::uint32_t*" => ParamKind::ConstU32,
            "const atome_mc::uint64_t*" => ParamKind::ConstU64,
            "const atome_mc::f64*" => ParamKind::ConstF64,
            "atome_mc::uint8_t*" => ParamKind::MutU8,
            "atome_mc::uint32_t*" => ParamKind::MutU32,
            "atome_mc::uint64_t*" => ParamKind::MutU64,
            "atome_mc::f64*" => ParamKind::MutF64,
            _ => return None,
        })
    }

    fn normalize_param_type(decl: &str) -> String {
        let cleaned = decl.replace("__restrict__", " ").replace('*', " * ");
        let mut words: Vec<&str> = cleaned.split_whitespace().collect();
        words.pop();
        let mut ty = String::new();
        for w in words {
            if w == "*" {
                ty.push('*');
            } else {
                if !ty.is_empty() {
                    ty.push(' ');
                }
                ty.push_str(w);
            }
        }
        if !ty.ends_with('*')
            && let Some(stripped) = ty.strip_prefix("const ")
        {
            return stripped.to_owned();
        }
        ty
    }

    fn strip_comments(src: &str) -> String {
        let bytes = src.as_bytes();
        let mut out = String::with_capacity(src.len());
        let mut i = 0_usize;
        while i < bytes.len() {
            let b0 = bytes.get(i).copied().unwrap_or(0);
            let b1 = bytes.get(i + 1).copied().unwrap_or(0);
            if b0 == b'/' && b1 == b'/' {
                i += 2;
                while i < bytes.len() && bytes.get(i).copied() != Some(b'\n') {
                    i += 1;
                }
            } else if b0 == b'/' && b1 == b'*' {
                i += 2;
                while i + 1 < bytes.len()
                    && !(bytes.get(i).copied() == Some(b'*')
                        && bytes.get(i + 1).copied() == Some(b'/'))
                {
                    if bytes.get(i).copied() == Some(b'\n') {
                        out.push('\n');
                    }
                    i += 1;
                }
                i = (i + 2).min(bytes.len());
            } else {
                out.push(char::from(b0));
                i += 1;
            }
        }
        out
    }

    /// Parses every `extern "C" __global__ ... void <name>(<params>)` entry point
    /// from one `.cu` source.
    fn parse_cu_entry_points(
        src: &str,
    ) -> Result<Vec<(String, Vec<ParamKind>)>, McError> {
        let stripped = strip_comments(src);
        let mut out = Vec::new();
        let mut rest = stripped.as_str();
        while let Some(pos) = rest.find("extern \"C\"") {
            let after = &rest[pos + "extern \"C\"".len()..];
            let Some(void_pos) = after.find(" void ") else {
                return Err(McError::Launch("missing void after extern C".into()));
            };
            let after_void = &after[void_pos + " void ".len()..];
            let Some(open_paren) = after_void.find('(') else {
                return Err(McError::Launch("missing ( in kernel signature".into()));
            };
            let name = after_void[..open_paren].trim().to_owned();
            let after_open = &after_void[open_paren + 1..];
            let Some(close_paren) = after_open.find(')') else {
                return Err(McError::Launch("missing ) in kernel signature".into()));
            };
            let param_str = &after_open[..close_paren];
            let mut kinds = Vec::new();
            for part in param_str.split(',') {
                let norm = normalize_param_type(part);
                let kind = kind_of_cuda_type(&norm).ok_or_else(|| {
                    McError::Launch(format!("unknown CUDA param type {norm:?} in {name}"))
                })?;
                kinds.push(kind);
            }
            out.push((name, kinds));
            rest = &after_open[close_paren + 1..];
        }
        Ok(out)
    }

    #[test]
    fn embedded_cu_kernels_match_catalog_and_faial_contracts() -> Result<(), McError> {
        let mut total_parsed = 0_usize;
        for (module, src) in KERNEL_SOURCES {
            // Header-free invariant: zero #include directives in any .cu file.
            assert!(
                !src.lines().any(|l| l.trim_start().starts_with("#include")),
                "{module}.cu must be header-free"
            );
            // Zero atomicAdd in executable code on parity paths.
            let stripped = strip_comments(src);
            assert!(
                !stripped.contains("atomicAdd"),
                "{module}.cu must not use atomicAdd"
            );
            // Balanced Faial /*@ ... @*/ contracts covering every __global__ kernel.
            let faial_open = src.matches("/*@").count();
            let faial_close = src.matches("@*/").count();
            assert_eq!(faial_open, faial_close, "{module}.cu unbalanced Faial");

            let parsed = parse_cu_entry_points(src)?;
            assert!(
                faial_open >= parsed.len(),
                "{module}.cu has {} kernels but only {faial_open} Faial blocks",
                parsed.len()
            );
            for (name, params) in &parsed {
                let desc = kernel_descriptor(name).ok_or_else(|| {
                    McError::Launch(format!("kernel {name} missing from KERNEL_CATALOG"))
                })?;
                assert_eq!(desc.module, module);
                assert_eq!(desc.params, params.as_slice(), "param mismatch for {name}");
                total_parsed += 1;
            }
        }
        assert_eq!(total_parsed, KERNEL_CATALOG.len());
        Ok(())
    }

    #[test]
    fn standard_registry_covers_all_six_kernels_and_validates() -> Result<(), McError> {
        let reg = Registry::with_standard_kernels(1000, 3)?;
        let names: Vec<&str> = reg.signatures().iter().map(|s| s.name).collect();
        assert_eq!(names, KERNEL_NAMES);
        assert_eq!(reg.find("xs_lookup").map(|s| s.grid), Some(4));
        assert_eq!(reg.find("reduce_tallies").map(|s| s.grid), Some(1));

        let limits = DeviceLimits::cuda_baseline();
        for name in KERNEL_NAMES {
            let launch = CheckedLaunch::from_registered(&reg, name, 0, &limits)?;
            assert_eq!(launch.sig.block, DEFAULT_BLOCK_DIM);
        }

        // All 10 entry points register and validate cleanly too.
        let full = Registry::with_all_entry_points(1000, 3)?;
        assert_eq!(full.signatures().len(), 10);
        for desc in KERNEL_CATALOG {
            let launch = CheckedLaunch::from_registered(&full, desc.name, 0, &limits)?;
            assert_eq!(launch.sig.name, desc.name);
        }
        Ok(())
    }

    #[test]
    fn rejects_zero_n_and_invalid_registrations() -> Result<(), McError> {
        // Zero work items fail closed.
        assert!(Registry::with_standard_kernels(0, 1).is_err());
        assert!(Registry::with_standard_kernels(1, 0).is_err());
        assert!(grid_for_work(0, 256).is_err());
        assert!(grid_for_work(10, 0).is_err());
        assert!(grid_for_work(10, 2048).is_err());

        let mut reg = Registry::new();
        // Empty name, zero grid/block, thread overflow fail closed.
        assert!(
            reg.register(KernelSig {
                name: "",
                grid: 1,
                block: 256,
                shared_bytes: 0,
            })
            .is_err()
        );
        assert!(
            reg.register(KernelSig {
                name: "custom_zero_grid",
                grid: 0,
                block: 256,
                shared_bytes: 0,
            })
            .is_err()
        );
        assert!(
            reg.register(KernelSig {
                name: "custom_zero_block",
                grid: 1,
                block: 0,
                shared_bytes: 0,
            })
            .is_err()
        );
        assert!(
            reg.register(KernelSig {
                name: "custom_overflow",
                grid: u32::MAX,
                block: 2,
                shared_bytes: 0,
            })
            .is_err()
        );

        let sig = KernelSig {
            name: "xs_lookup",
            grid: 4,
            block: 256,
            shared_bytes: 1024,
        };
        reg.register(sig.clone())?;
        // Duplicate registration rejected.
        assert!(reg.register(sig).is_err());
        Ok(())
    }

    #[test]
    fn rejects_mismatched_and_over_limit_launches() -> Result<(), McError> {
        let mut reg = Registry::new();
        let sig = KernelSig {
            name: "xs_lookup",
            grid: 4,
            block: 256,
            shared_bytes: 1024,
        };
        reg.register(sig.clone())?;

        let limits = DeviceLimits {
            device_count: 2,
            max_grid: 8,
            max_block: 512,
            max_shared_bytes: 2048,
        };
        assert!(CheckedLaunch::new(&reg, sig.clone(), 0, &limits).is_ok());

        // Unregistered name fails.
        assert!(
            CheckedLaunch::new(
                &reg,
                KernelSig {
                    name: "collision",
                    grid: 4,
                    block: 256,
                    shared_bytes: 1024,
                },
                0,
                &limits,
            )
            .is_err()
        );

        // Partial signature mismatch (grid or shared_bytes) fails.
        let mut wrong_grid = sig.clone();
        wrong_grid.grid = 5;
        assert!(CheckedLaunch::new(&reg, wrong_grid, 0, &limits).is_err());

        let mut wrong_shared = sig.clone();
        wrong_shared.shared_bytes = 512;
        assert!(CheckedLaunch::new(&reg, wrong_shared, 0, &limits).is_err());

        // Out-of-range device, grid, block, and shared memory fail closed.
        assert!(CheckedLaunch::new(&reg, sig.clone(), 2, &limits).is_err());
        let tight_grid = DeviceLimits {
            max_grid: 2,
            ..limits
        };
        assert!(CheckedLaunch::new(&reg, sig.clone(), 0, &tight_grid).is_err());
        let tight_block = DeviceLimits {
            max_block: 128,
            ..limits
        };
        assert!(CheckedLaunch::new(&reg, sig.clone(), 0, &tight_block).is_err());
        let tight_shared = DeviceLimits {
            max_shared_bytes: 512,
            ..limits
        };
        assert!(CheckedLaunch::new(&reg, sig, 0, &tight_shared).is_err());

        // Helper for_work rejects zero n.
        assert!(
            CheckedLaunch::for_work(&reg, "xs_lookup", 0, 256, 1024, 0, &limits).is_err()
        );
        assert!(
            CheckedLaunch::for_work(&reg, "xs_lookup", 1000, 256, 1024, 0, &limits)
                .is_ok()
        );
        Ok(())
    }

    #[test]
    fn nvrtc_flags_pin_strict_ieee754() {
        let flags = nvrtc_flags();
        assert!(flags.contains(&"--std=c++20"));
        assert!(flags.contains(&"--fmad=false"));
        assert!(flags.contains(&"--ftz=false"));
        assert!(flags.contains(&"--prec-div=true"));
        assert!(flags.contains(&"--prec-sqrt=true"));
    }
}
