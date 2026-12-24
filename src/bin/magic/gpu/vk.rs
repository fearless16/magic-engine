//! Minimal Vulkan compute layer, written by hand so the engine needs no GPU
//! crate, no SDK and no runtime besides the graphics driver.
//!
//! Every buffer is addressed by its 64-bit device address, passed in push
//! constants.  There are no descriptor sets anywhere.

use std::ffi::{CStr, c_char, c_void};
use std::io;
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use rayon::prelude::*;

type H = u64; // non-dispatchable handle
type P = *mut c_void; // dispatchable handle
type R = i32;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryA(name: *const c_char) -> *mut c_void;
    fn GetProcAddress(m: *mut c_void, name: *const c_char) -> *mut c_void;
}

fn err(m: impl Into<String>) -> io::Error {
    io::Error::other(m.into())
}

macro_rules! structs {
    ($($(#[$m:meta])* $n:ident { $($f:ident : $t:ty),* $(,)? })*) => {
        $( $(#[$m])* #[repr(C)] #[derive(Clone, Copy)] struct $n { $($f: $t),* } )*
    };
}

structs! {
    AppInfo { s: u32, next: *const c_void, name: *const c_char, ver: u32, ename: *const c_char, ever: u32, api: u32 }
    InstanceInfo { s: u32, next: *const c_void, flags: u32, app: *const AppInfo, nl: u32, layers: *const *const c_char, ne: u32, exts: *const *const c_char }
    QueueInfo { s: u32, next: *const c_void, flags: u32, family: u32, count: u32, prio: *const f32 }
    DeviceInfo { s: u32, next: *const c_void, flags: u32, nq: u32, q: *const QueueInfo, nl: u32, layers: *const *const c_char, ne: u32, exts: *const *const c_char, feats: *const c_void }
    Features2 { s: u32, next: *mut c_void, f: [u32; 55] }
    F11 { s: u32, next: *mut c_void, f: [u32; 12] }
    F12 { s: u32, next: *mut c_void, f: [u32; 47] }
    F13 { s: u32, next: *mut c_void, f: [u32; 15] }
    QueueFamily { flags: u32, count: u32, ts_bits: u32, gran: [u32; 3] }
    MemType { flags: u32, heap: u32 }
    MemHeap { size: u64, flags: u32 }
    MemProps { nt: u32, types: [MemType; 32], nh: u32, heaps: [MemHeap; 16] }
    MemProps2 { s: u32, next: *mut c_void, p: MemProps }
    MemBudget { s: u32, next: *mut c_void, budget: [u64; 16], usage: [u64; 16] }
    BufferInfo { s: u32, next: *const c_void, flags: u32, size: u64, usage: u32, sharing: u32, nq: u32, q: *const u32 }
    MemReq { size: u64, align: u64, bits: u32 }
    AllocFlags { s: u32, next: *const c_void, flags: u32, mask: u32 }
    AllocInfo { s: u32, next: *const c_void, size: u64, ty: u32 }
    AddrInfo { s: u32, next: *const c_void, buffer: H }
    ShaderInfo { s: u32, next: *const c_void, flags: u32, size: usize, code: *const u32 }
    PushRange { stage: u32, offset: u32, size: u32 }
    LayoutInfo { s: u32, next: *const c_void, flags: u32, ns: u32, sets: *const H, np: u32, push: *const PushRange }
    SpecEntry { id: u32, offset: u32, size: usize }
    SpecInfo { n: u32, map: *const SpecEntry, size: usize, data: *const c_void }
    SubgroupInfo { s: u32, next: *const c_void, size: u32 }
    StageInfo { s: u32, next: *const c_void, flags: u32, stage: u32, module: H, name: *const c_char, spec: *const SpecInfo }
    ComputeInfo { s: u32, next: *const c_void, flags: u32, stage: StageInfo, layout: H, base: H, base_ix: i32 }
    PoolInfo { s: u32, next: *const c_void, flags: u32, family: u32 }
    CmdAlloc { s: u32, next: *const c_void, pool: H, level: u32, count: u32 }
    CmdBegin { s: u32, next: *const c_void, flags: u32, inherit: *const c_void }
    MemBarrier { s: u32, next: *const c_void, src: u32, dst: u32 }
    CopyRegion { src: u64, dst: u64, size: u64 }
    Submit { s: u32, next: *const c_void, nw: u32, w: *const H, stages: *const u32, nc: u32, c: *const P, ns: u32, sig: *const H }
    FenceInfo { s: u32, next: *const c_void, flags: u32 }
    CoopFeature { s: u32, next: *mut c_void, on: u32, robust: u32 }
    CoopShape { s: u32, next: *mut c_void, m: u32, n: u32, k: u32, a: u32, b: u32, c: u32, r: u32, sat: u32, scope: u32 }
    QueryInfo { s: u32, next: *const c_void, flags: u32, ty: u32, count: u32, stats: u32 }
}

macro_rules! fns {
    ($($f:ident = $vk:literal ( $($a:ty),* ) $(-> $r:ty)?;)*) => {
        #[allow(clippy::type_complexity)]
        struct Fns { $($f: unsafe extern "system" fn($($a),*) $(-> $r)?),* }
        impl Fns {
            unsafe fn load(get: unsafe extern "system" fn(P, *const c_char) -> *const c_void, inst: P) -> io::Result<Fns> {
                Ok(Fns { $($f: {
                    let p = unsafe { get(inst, concat!($vk, "\0").as_ptr() as *const c_char) };
                    if p.is_null() { return Err(err(concat!("GPU driver lacks ", $vk))); }
                    unsafe { std::mem::transmute::<*const c_void, unsafe extern "system" fn($($a),*) $(-> $r)?>(p) }
                }),* })
            }
        }
    };
}

fns! {
    enum_phys = "vkEnumeratePhysicalDevices"(P, *mut u32, *mut P) -> R;
    phys_props = "vkGetPhysicalDeviceProperties"(P, *mut u8);
    queue_fams = "vkGetPhysicalDeviceQueueFamilyProperties"(P, *mut u32, *mut QueueFamily);
    mem_props2 = "vkGetPhysicalDeviceMemoryProperties2"(P, *mut MemProps2);
    features2 = "vkGetPhysicalDeviceFeatures2"(P, *mut Features2);
    create_device = "vkCreateDevice"(P, *const DeviceInfo, *const c_void, *mut P) -> R;
    get_queue = "vkGetDeviceQueue"(P, u32, u32, *mut P);
    create_buffer = "vkCreateBuffer"(P, *const BufferInfo, *const c_void, *mut H) -> R;
    destroy_buffer = "vkDestroyBuffer"(P, H, *const c_void);
    buf_req = "vkGetBufferMemoryRequirements"(P, H, *mut MemReq);
    alloc = "vkAllocateMemory"(P, *const AllocInfo, *const c_void, *mut H) -> R;
    free = "vkFreeMemory"(P, H, *const c_void);
    bind = "vkBindBufferMemory"(P, H, H, u64) -> R;
    map = "vkMapMemory"(P, H, u64, u64, u32, *mut *mut c_void) -> R;
    addr = "vkGetBufferDeviceAddress"(P, *const AddrInfo) -> u64;
    create_shader = "vkCreateShaderModule"(P, *const ShaderInfo, *const c_void, *mut H) -> R;
    destroy_shader = "vkDestroyShaderModule"(P, H, *const c_void);
    create_layout = "vkCreatePipelineLayout"(P, *const LayoutInfo, *const c_void, *mut H) -> R;
    create_pipe = "vkCreateComputePipelines"(P, H, u32, *const ComputeInfo, *const c_void, *mut H) -> R;
    create_pool = "vkCreateCommandPool"(P, *const PoolInfo, *const c_void, *mut H) -> R;
    alloc_cmd = "vkAllocateCommandBuffers"(P, *const CmdAlloc, *mut P) -> R;
    begin = "vkBeginCommandBuffer"(P, *const CmdBegin) -> R;
    end = "vkEndCommandBuffer"(P) -> R;
    c_bind = "vkCmdBindPipeline"(P, u32, H);
    c_push = "vkCmdPushConstants"(P, H, u32, u32, u32, *const c_void);
    c_dispatch = "vkCmdDispatch"(P, u32, u32, u32);
    c_indirect = "vkCmdDispatchIndirect"(P, H, u64);
    c_fill = "vkCmdFillBuffer"(P, H, u64, u64, u32);
    c_barrier = "vkCmdPipelineBarrier"(P, u32, u32, u32, u32, *const MemBarrier, u32, *const c_void, u32, *const c_void);
    c_copy = "vkCmdCopyBuffer"(P, H, H, u32, *const CopyRegion);
    c_reset_q = "vkCmdResetQueryPool"(P, H, u32, u32);
    c_ts = "vkCmdWriteTimestamp"(P, u32, H, u32);
    submit = "vkQueueSubmit"(P, u32, *const Submit, H) -> R;
    create_fence = "vkCreateFence"(P, *const FenceInfo, *const c_void, *mut H) -> R;
    fence_status = "vkGetFenceStatus"(P, H) -> R;
    wait_fences = "vkWaitForFences"(P, u32, *const H, u32, u64) -> R;
    reset_fences = "vkResetFences"(P, u32, *const H) -> R;
    create_query = "vkCreateQueryPool"(P, *const QueryInfo, *const c_void, *mut H) -> R;
    get_query = "vkGetQueryPoolResults"(P, H, u32, u32, usize, *mut c_void, u64, u32) -> R;
}

/// Matrix shapes the GPU's matrix cores multiply in one instruction:
/// ([M, N, K], component types of A, B, C and the result).
type Shapes = Vec<([u32; 3], [u32; 4])>;
type ShapesFn = unsafe extern "system" fn(P, *mut u32, *mut CoopShape) -> R;

fn ck(r: R, what: &str) -> io::Result<()> {
    match r {
        0 => Ok(()),
        -2 => Err(err(format!("{what}: out of GPU memory"))),
        -4 => Err(err(format!("{what}: GPU device lost"))),
        r => Err(err(format!("{what}: Vulkan error {r}"))),
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Place {
    /// GPU memory, not visible to the CPU.
    Vram,
    /// GPU memory the CPU writes directly (small per-pass inputs).
    VramMapped,
    /// System memory the GPU reads over PCIe.
    Ram,
    /// System memory with CPU caching: results the CPU reads back.
    Readback,
}

pub struct Buf {
    buf: H,
    mem: H,
    place: Place,
    pub size: u64,
    pub addr: u64,
    ptr: *mut u8,
}
unsafe impl Send for Buf {}
unsafe impl Sync for Buf {}

impl Buf {
    /// Mapped contents.  Panics for `Place::Vram` buffers.
    #[allow(clippy::mut_from_ref)]
    pub fn slice<T: Copy>(&self) -> &mut [T] {
        assert!(!self.ptr.is_null(), "buffer is not CPU-visible");
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut T, self.size as usize / size_of::<T>()) }
    }
}

#[derive(Clone, Copy)]
pub struct Pipe(H);

pub struct Cmd {
    cb: P,
    fence: H,
}
unsafe impl Send for Cmd {}

pub struct Gpu {
    f: Fns,
    phys: P,
    dev: P,
    queue: P,
    layout: H,
    pool: H,
    queries: H,
    mem: MemProps,
    pub name: String,
    ns_per_tick: f64,
    pub matrix_shapes: Shapes,
    /// Can run the shaders that need cooperative matrices.
    pub matrix_cores: bool,
    /// Bytes of GPU memory taken so far.
    used: AtomicU64,
}
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

const PUSH_BYTES: u32 = 128;
const N_QUERIES: u32 = 4096;
const INDIRECT: u32 = 0x2;
const COMPUTE: u32 = 0x800;
const TRANSFER: u32 = 0x1000;
const HOST: u32 = 0x4000;

impl Gpu {
    /// Opens the discrete GPU if there is one, else the first GPU found.
    pub fn open() -> io::Result<Gpu> {
        unsafe {
            let lib = LoadLibraryA(c"vulkan-1.dll".as_ptr());
            if lib.is_null() {
                return Err(err("no Vulkan driver found (vulkan-1.dll)"));
            }
            let gipa = GetProcAddress(lib, c"vkGetInstanceProcAddr".as_ptr());
            if gipa.is_null() {
                return Err(err("broken Vulkan loader"));
            }
            let gipa: unsafe extern "system" fn(P, *const c_char) -> *const c_void = std::mem::transmute(gipa);
            let ci = gipa(null_mut(), c"vkCreateInstance".as_ptr());
            let create_instance: unsafe extern "system" fn(*const InstanceInfo, *const c_void, *mut P) -> R =
                std::mem::transmute(ci);
            let app = AppInfo { s: 0, next: null(), name: c"magic".as_ptr(), ver: 1, ename: c"magic".as_ptr(), ever: 1, api: (1 << 22) | (3 << 12) };
            let ii = InstanceInfo { s: 1, next: null(), flags: 0, app: &app, nl: 0, layers: null(), ne: 0, exts: null() };
            let mut inst = null_mut();
            ck(create_instance(&ii, null(), &mut inst), "create instance")?;
            let f = Fns::load(gipa, inst)?;

            let mut n = 0;
            ck((f.enum_phys)(inst, &mut n, null_mut()), "list GPUs")?;
            let mut devs = vec![null_mut(); n as usize];
            ck((f.enum_phys)(inst, &mut n, devs.as_mut_ptr()), "list GPUs")?;
            // VkPhysicalDeviceProperties: api, driver, vendor, device, type, name[256], uuid[16], limits
            let mut best: Option<(u32, P, String, f32)> = None;
            for &d in &devs {
                let mut p = vec![0u64; 256];
                let b = p.as_mut_ptr() as *mut u8;
                (f.phys_props)(d, b);
                let u = |o: usize| *(b.add(o) as *const u32);
                let name = CStr::from_ptr(b.add(20) as *const c_char).to_string_lossy().into_owned();
                let score = match u(16) {
                    2 => 3,
                    1 => 2,
                    _ => 1,
                };
                // limits start at 296; timestampPeriod sits 424 bytes in
                let period = *(b.add(296 + 424) as *const f32);
                if best.as_ref().is_none_or(|b| score > b.0) {
                    best = Some((score, d, name, period));
                }
            }
            let (_, phys, name, period) = best.ok_or_else(|| err("no Vulkan GPU found"))?;

            let mut nq = 0;
            (f.queue_fams)(phys, &mut nq, null_mut());
            let mut fams = vec![QueueFamily { flags: 0, count: 0, ts_bits: 0, gran: [0; 3] }; nq as usize];
            (f.queue_fams)(phys, &mut nq, fams.as_mut_ptr());
            // a compute-only queue does not fight the desktop for the graphics queue
            let family = fams
                .iter()
                .position(|q| q.flags & 2 != 0 && q.flags & 1 == 0)
                .or_else(|| fams.iter().position(|q| q.flags & 2 != 0))
                .ok_or_else(|| err("GPU has no compute queue"))? as u32;

            // feature indices follow the field order of the Vulkan structs
            let mut h13 = F13 { s: 53, next: null_mut(), f: [0; 15] };
            let mut h12 = F12 { s: 51, next: &mut h13 as *mut _ as *mut c_void, f: [0; 47] };
            let mut h11 = F11 { s: 49, next: &mut h12 as *mut _ as *mut c_void, f: [0; 12] };
            let mut have = Features2 { s: 1000059000, next: &mut h11 as *mut _ as *mut c_void, f: [0; 55] };
            (f.features2)(phys, &mut have);
            const W12: [(usize, &str); 5] = [(2, "8-bit storage"), (7, "float16"), (8, "int8"), (31, "scalar layout"), (38, "buffer addresses")];
            const W13: [(usize, &str); 4] = [(7, "subgroup size control"), (8, "full subgroups"), (13, "integer dot product"), (14, "maintenance4")];
            let mut f13 = F13 { s: 53, next: null_mut(), f: [0; 15] };
            let mut f12 = F12 { s: 51, next: null_mut(), f: [0; 47] };
            let mut f11 = F11 { s: 49, next: null_mut(), f: [0; 12] };
            for (i, what) in W12 {
                if h12.f[i] == 0 {
                    return Err(err(format!("{name}: GPU lacks {what}")));
                }
                f12.f[i] = 1;
            }
            for (i, what) in W13 {
                if h13.f[i] == 0 {
                    return Err(err(format!("{name}: GPU lacks {what}")));
                }
                f13.f[i] = 1;
            }
            if h11.f[0] == 0 {
                return Err(err(format!("{name}: GPU lacks 16-bit storage")));
            }
            f11.f[0] = 1;
            let mut feats = Features2 { s: 1000059000, next: null_mut(), f: [0; 55] };
            // shaderInt64 (needed for 64-bit addresses), shaderInt16
            for i in [40usize, 41] {
                feats.f[i] = have.f[i];
            }
            // drivers without matrix cores do not have this function
            let get = gipa(inst, c"vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR".as_ptr());
            let mut shapes = vec![CoopShape { s: 1000506001, next: null_mut(), m: 0, n: 0, k: 0, a: 0, b: 0, c: 0, r: 0, sat: 0, scope: 0 }; 256];
            let mut n = shapes.len() as u32;
            if get.is_null() || std::mem::transmute::<*const c_void, ShapesFn>(get)(phys, &mut n, shapes.as_mut_ptr()) < 0 {
                n = 0;
            }
            let matrix_shapes: Shapes = shapes[..n as usize].iter().filter(|c| c.scope == 3 && c.sat == 0).map(|c| ([c.m, c.n, c.k], [c.a, c.b, c.c, c.r])).collect();
            // f16 x f16 added up as f32 in 16x16 blocks: what matmul_f16.comp does
            let cores = h12.f[41] != 0 && matrix_shapes.contains(&([16; 3], [0, 0, 1, 1]));
            let mut coop = CoopFeature { s: 1000506000, next: null_mut(), on: 1, robust: 0 };
            if cores {
                f12.f[41] = 1; // the memory model its shaders need
                f13.next = &mut coop as *mut _ as *mut c_void;
            }
            f12.next = &mut f13 as *mut _ as *mut c_void;
            f11.next = &mut f12 as *mut _ as *mut c_void;
            feats.next = &mut f11 as *mut _ as *mut c_void;

            let prio = 1.0f32;
            let q = QueueInfo { s: 2, next: null(), flags: 0, family, count: 1, prio: &prio };
            let exts = [c"VK_EXT_memory_budget".as_ptr(), c"VK_KHR_cooperative_matrix".as_ptr()];
            let di = DeviceInfo { s: 3, next: &feats as *const _ as *const c_void, flags: 0, nq: 1, q: &q, nl: 0, layers: null(), ne: 1 + cores as u32, exts: exts.as_ptr(), feats: null() };
            let mut dev = null_mut();
            ck((f.create_device)(phys, &di, null(), &mut dev), "open GPU")?;
            let mut queue = null_mut();
            (f.get_queue)(dev, family, 0, &mut queue);

            let pr = PushRange { stage: 0x20, offset: 0, size: PUSH_BYTES };
            let li = LayoutInfo { s: 30, next: null(), flags: 0, ns: 0, sets: null(), np: 1, push: &pr };
            let mut layout = 0;
            ck((f.create_layout)(dev, &li, null(), &mut layout), "pipeline layout")?;
            let pi = PoolInfo { s: 39, next: null(), flags: 2, family };
            let mut pool = 0;
            ck((f.create_pool)(dev, &pi, null(), &mut pool), "command pool")?;
            let qi = QueryInfo { s: 11, next: null(), flags: 0, ty: 2, count: N_QUERIES, stats: 0 };
            let mut queries = 0;
            ck((f.create_query)(dev, &qi, null(), &mut queries), "query pool")?;
            let mut mp: MemProps2 = std::mem::zeroed();
            mp.s = 1000059006;
            (f.mem_props2)(phys, &mut mp);
            Ok(Gpu { f, phys, dev, queue, layout, pool, queries, mem: mp.p, name, ns_per_tick: period as f64, matrix_shapes, matrix_cores: cores, used: AtomicU64::new(0) })
        }
    }

    /// (bytes this process may still use, total) of GPU memory, live from the driver.
    pub fn vram_free(&self) -> (u64, u64) {
        self.heap_free(true)
    }

    /// Bytes of system memory the driver still lets the GPU use.
    pub fn ram_free(&self) -> u64 {
        self.heap_free(false).0
    }

    /// (free, total) of the largest heap on the GPU, or in system memory.
    fn heap_free(&self, local: bool) -> (u64, u64) {
        unsafe {
            let mut b: MemBudget = std::mem::zeroed();
            b.s = 1000237000;
            let mut mp: MemProps2 = std::mem::zeroed();
            mp.s = 1000059006;
            mp.next = &mut b as *mut _ as *mut c_void;
            (self.f.mem_props2)(self.phys, &mut mp);
            let h = (0..mp.p.nh as usize).filter(|&i| (mp.p.heaps[i].flags & 1 != 0) == local).max_by_key(|&i| mp.p.heaps[i].size).unwrap_or(0);
            (b.budget[h].saturating_sub(b.usage[h]), mp.p.heaps[h].size)
        }
    }

    /// Bytes of GPU memory this process holds.
    pub fn vram_used(&self) -> u64 {
        self.used.load(Relaxed)
    }

    pub fn buffer(&self, size: u64, place: Place) -> io::Result<Buf> {
        // memory property bits: 1 device-local, 2 host-visible, 4 coherent, 8 cached
        let (want, avoid) = match place {
            Place::Vram => (1, 2),
            Place::VramMapped => (1 | 2 | 4, 0),
            Place::Ram => (2 | 4, 1 | 8),
            Place::Readback => (2 | 4 | 8, 1),
        };
        let size = size.max(16).next_multiple_of(16);
        unsafe {
            // storage | transfer src/dst | device address | indirect
            let bi = BufferInfo { s: 12, next: null(), flags: 0, size, usage: 0x20 | 3 | 0x20000 | 0x100, sharing: 0, nq: 0, q: null() };
            let mut buf = 0;
            ck((self.f.create_buffer)(self.dev, &bi, null(), &mut buf), "create buffer")?;
            let mut rq = MemReq { size: 0, align: 0, bits: 0 };
            (self.f.buf_req)(self.dev, buf, &mut rq);
            let ok = |i: &usize| rq.bits & (1 << i) != 0;
            let fl = |i: usize| self.mem.types[i].flags;
            let ty = (0..self.mem.nt as usize)
                .filter(ok)
                .find(|&i| fl(i) & want == want && fl(i) & avoid == 0 && fl(i) & 0xc0 == 0)
                .or_else(|| (0..self.mem.nt as usize).filter(ok).find(|&i| fl(i) & want == want))
                .ok_or_else(|| err(format!("no GPU memory type for {place:?}")))?;
            let af = AllocFlags { s: 1000060000, next: null(), flags: 2, mask: 0 };
            let ai = AllocInfo { s: 5, next: &af as *const _ as *const c_void, size: rq.size, ty: ty as u32 };
            let mut mem = 0;
            if let Err(e) = ck((self.f.alloc)(self.dev, &ai, null(), &mut mem), "allocate") {
                (self.f.destroy_buffer)(self.dev, buf, null());
                return Err(err(format!("{e} ({:.2} GB, {place:?})", size as f64 / 1e9)));
            }
            ck((self.f.bind)(self.dev, buf, mem, 0), "bind buffer")?;
            let a = AddrInfo { s: 1000244001, next: null(), buffer: buf };
            let addr = (self.f.addr)(self.dev, &a);
            let mut ptr = null_mut();
            if place != Place::Vram {
                ck((self.f.map)(self.dev, mem, 0, u64::MAX, 0, &mut ptr), "map buffer")?;
            }
            if matches!(place, Place::Vram | Place::VramMapped) {
                self.used.fetch_add(size, Relaxed);
            }
            Ok(Buf { buf, mem, place, size, addr, ptr: ptr as *mut u8 })
        }
    }

    pub fn free(&self, b: Buf) {
        if matches!(b.place, Place::Vram | Place::VramMapped) {
            self.used.fetch_sub(b.size, Relaxed);
        }
        unsafe {
            (self.f.destroy_buffer)(self.dev, b.buf, null());
            (self.f.free)(self.dev, b.mem, null());
        }
    }

    /// Compute pipeline from SPIR-V with u32 specialization constants 0, 1, 2...
    pub fn pipeline(&self, spv: &[u8], subgroup: u32, spec: &[u32]) -> io::Result<Pipe> {
        let code: Vec<u32> = spv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        unsafe {
            let si = ShaderInfo { s: 16, next: null(), flags: 0, size: code.len() * 4, code: code.as_ptr() };
            let mut module = 0;
            ck((self.f.create_shader)(self.dev, &si, null(), &mut module), "shader")?;
            let map: Vec<SpecEntry> = (0..spec.len()).map(|i| SpecEntry { id: i as u32, offset: i as u32 * 4, size: 4 }).collect();
            let sp = SpecInfo { n: map.len() as u32, map: map.as_ptr(), size: spec.len() * 4, data: spec.as_ptr() as *const c_void };
            let sg = SubgroupInfo { s: 1000225001, next: null(), size: subgroup };
            let stage = StageInfo { s: 18, next: &sg as *const _ as *const c_void, flags: 2, stage: 0x20, module, name: c"main".as_ptr(), spec: &sp };
            let ci = ComputeInfo { s: 29, next: null(), flags: 0, stage, layout: self.layout, base: 0, base_ix: -1 };
            let mut p = 0;
            let made = (self.f.create_pipe)(self.dev, 0, 1, &ci, null(), &mut p);
            (self.f.destroy_shader)(self.dev, module, null());
            ck(made, "pipeline")?;
            Ok(Pipe(p))
        }
    }

    pub fn cmd(&self) -> io::Result<Cmd> {
        unsafe {
            let ai = CmdAlloc { s: 40, next: null(), pool: self.pool, level: 0, count: 1 };
            let mut cb = null_mut();
            ck((self.f.alloc_cmd)(self.dev, &ai, &mut cb), "command buffer")?;
            let fi = FenceInfo { s: 8, next: null(), flags: 0 };
            let mut fence = 0;
            ck((self.f.create_fence)(self.dev, &fi, null(), &mut fence), "fence")?;
            Ok(Cmd { cb, fence })
        }
    }

    pub fn begin(&self, c: &Cmd) -> io::Result<()> {
        let b = CmdBegin { s: 42, next: null(), flags: 0, inherit: null() };
        unsafe { ck((self.f.begin)(c.cb, &b), "begin") }
    }

    /// Runs `n` workgroups.  Every shader here takes its arguments the same
    /// way: addresses of buffers first, then numbers.
    pub fn dispatch<const A: usize, const N: usize>(&self, c: &Cmd, p: Pipe, addrs: [u64; A], nums: [u32; N], n: [u32; 3]) {
        self.bind(c, p, addrs, nums);
        unsafe { (self.f.c_dispatch)(c.cb, n[0], n[1], n[2]) }
    }

    /// Like `dispatch`, with the three counts read from `args` at byte `at`
    /// when the GPU gets there.  Needs `barrier_args` after they are written.
    pub fn dispatch_from<const A: usize, const N: usize>(&self, c: &Cmd, p: Pipe, addrs: [u64; A], nums: [u32; N], args: &Buf, at: u64) {
        assert!(at.is_multiple_of(4) && at + 12 <= args.size);
        self.bind(c, p, addrs, nums);
        unsafe { (self.f.c_indirect)(c.cb, args.buf, at) }
    }

    fn bind<const A: usize, const N: usize>(&self, c: &Cmd, p: Pipe, addrs: [u64; A], nums: [u32; N]) {
        #[repr(C)]
        struct Push<const A: usize, const N: usize>([u64; A], [u32; N]);
        const { assert!(size_of::<Push<A, N>>() <= PUSH_BYTES as usize) };
        let push = Push(addrs, nums);
        unsafe {
            (self.f.c_bind)(c.cb, 1, p.0);
            (self.f.c_push)(c.cb, self.layout, 0x20, 0, size_of::<Push<A, N>>() as u32, &push as *const _ as *const c_void);
        }
    }

    pub fn zero(&self, c: &Cmd, b: &Buf) {
        unsafe { (self.f.c_fill)(c.cb, b.buf, 0, u64::MAX, 0) }
    }

    /// `barrier` that also covers the counts of `dispatch_from`.
    pub fn barrier_args(&self, c: &Cmd) {
        let b = MemBarrier { s: 46, next: null(), src: 0x40 | 0x1000, dst: 0x1 | 0x20 | 0x40 | 0x800 | 0x1000 };
        unsafe { (self.f.c_barrier)(c.cb, COMPUTE | TRANSFER, INDIRECT | COMPUTE | TRANSFER, 0, 1, &b, 0, null(), 0, null()) }
    }

    /// Everything written before is visible to every dispatch and copy after.
    pub fn barrier(&self, c: &Cmd) {
        let b = MemBarrier { s: 46, next: null(), src: 0x40 | 0x1000, dst: 0x20 | 0x40 | 0x800 | 0x1000 };
        unsafe { (self.f.c_barrier)(c.cb, COMPUTE | TRANSFER, COMPUTE | TRANSFER, 0, 1, &b, 0, null(), 0, null()) }
    }

    pub fn copy(&self, c: &Cmd, src: &Buf, so: u64, dst: &Buf, d_o: u64, size: u64) {
        let r = CopyRegion { src: so, dst: d_o, size };
        unsafe { (self.f.c_copy)(c.cb, src.buf, dst.buf, 1, &r) }
    }

    pub fn reset_stamps(&self, c: &Cmd) {
        unsafe { (self.f.c_reset_q)(c.cb, self.queries, 0, N_QUERIES) }
    }

    pub fn stamp(&self, c: &Cmd, i: u32) {
        unsafe { (self.f.c_ts)(c.cb, COMPUTE, self.queries, i) }
    }

    /// Times of stamps 0..n in nanoseconds.
    pub fn stamps(&self, n: u32) -> io::Result<Vec<f64>> {
        let mut v = vec![0u64; n as usize];
        unsafe {
            ck((self.f.get_query)(self.dev, self.queries, 0, n, v.len() * 8, v.as_mut_ptr() as *mut c_void, 8, 1 | 2), "timestamps")?;
        }
        Ok(v.iter().map(|&t| t as f64 * self.ns_per_tick).collect())
    }

    pub fn end(&self, c: &Cmd) -> io::Result<()> {
        let b = MemBarrier { s: 46, next: null(), src: 0x40 | 0x1000, dst: 0x2000 };
        unsafe {
            (self.f.c_barrier)(c.cb, COMPUTE | TRANSFER, HOST, 0, 1, &b, 0, null(), 0, null());
            ck((self.f.end)(c.cb), "end")
        }
    }

    pub fn submit(&self, c: &Cmd) -> io::Result<()> {
        let s = Submit { s: 4, next: null(), nw: 0, w: null(), stages: null(), nc: 1, c: &c.cb, ns: 0, sig: null() };
        unsafe {
            ck((self.f.reset_fences)(self.dev, 1, &c.fence), "reset fence")?;
            ck((self.f.submit)(self.queue, 1, &s, c.fence), "submit")
        }
    }

    /// Spin briefly (a pass is 1-40 ms and a sleep costs up to 1 ms on
    /// Windows), then block.
    pub fn wait(&self, c: &Cmd) -> io::Result<()> {
        let t = std::time::Instant::now();
        unsafe {
            loop {
                match (self.f.fence_status)(self.dev, c.fence) {
                    0 => return Ok(()),
                    1 => {}
                    r => return ck(r, "wait"),
                }
                if t.elapsed().as_millis() > 100 {
                    return ck((self.f.wait_fences)(self.dev, 1, &c.fence, 1, 60_000_000_000), "wait");
                }
                std::hint::spin_loop();
            }
        }
    }

    pub fn run(&self, c: &Cmd) -> io::Result<()> {
        self.submit(c)?;
        self.wait(c)
    }

    /// Upload into GPU memory through a staging buffer.
    pub fn upload(&self, c: &Cmd, stage: &Buf, dst: &Buf, at: u64, data: &[u8]) -> io::Result<()> {
        for (i, ch) in data.chunks(stage.size as usize).enumerate() {
            stage.slice::<u8>()[..ch.len()].par_chunks_mut(1 << 20).zip(ch.par_chunks(1 << 20)).for_each(|(to, from)| to.copy_from_slice(from));
            self.begin(c)?;
            self.copy(c, stage, 0, dst, at + i as u64 * stage.size, ch.len() as u64);
            self.end(c)?;
            self.run(c)?;
        }
        Ok(())
    }
}
