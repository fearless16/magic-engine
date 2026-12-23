//! Picture files through the decoders of Windows (Windows Imaging Component).
//! They are kept safe by its updates, and the engine needs no crate for them.
//!
//! COM by hand: an object starts with the address of its table of functions.
//! The numbers of the functions are their places in `wincodec.h`.

use std::ffi::{c_void, CStr};
use std::io;
use std::ptr::{null, null_mut};

use crate::weights::invalid;

type P = *mut c_void;
type Hr = i32;

#[repr(C)]
struct Guid(u32, u16, u16, [u8; 8]);

const FACTORY: Guid = Guid(0xcacaf262, 0x9370, 0x4615, [0xa1, 0x3b, 0x9f, 0x55, 0x39, 0xda, 0x4c, 0x0a]);
const I_FACTORY: Guid = Guid(0xec5ec8a9, 0xc395, 0x4314, [0x9c, 0x77, 0x54, 0xd7, 0xa9, 0x35, 0xff, 0x70]);
const BGRA: Guid = Guid(0x6fddc324, 0x4e03, 0x4bfe, [0xb1, 0x85, 0x3d, 0x77, 0x76, 0x8d, 0xc9, 0x0f]);

/// `PROPVARIANT`
#[repr(C)]
struct Value {
    kind: u16,
    rest: [u16; 3],
    data: [u64; 2],
}
const U16: u16 = 18;

#[link(name = "ole32")]
unsafe extern "system" {
    fn CoInitializeEx(_: P, how: u32) -> Hr;
    fn CoUninitialize();
    fn CoCreateInstance(class: *const Guid, outer: P, context: u32, id: *const Guid, out: *mut P) -> Hr;
    fn PropVariantClear(v: *mut Value) -> Hr;
}

/// COM on this thread, for as long as this lives.
struct Com(bool);

impl Com {
    fn start() -> Com {
        // fails if the thread runs COM in the other way already, which is fine too
        Com(unsafe { CoInitializeEx(null_mut(), 0) } >= 0)
    }
}

impl Drop for Com {
    fn drop(&mut self) {
        if self.0 {
            unsafe { CoUninitialize() }
        }
    }
}

struct Object(P);

impl Object {
    /// Takes what a function put into its last argument.
    fn from(make: impl FnOnce(*mut P) -> Hr) -> Result<Object, Hr> {
        let mut p = null_mut();
        let hr = make(&mut p);
        if hr < 0 || p.is_null() { Err(hr) } else { Ok(Object(p)) }
    }

    /// Function `n` of the table.
    ///
    /// # Safety
    /// `F` is the type of that function.
    unsafe fn call<F: Copy>(&self, n: usize) -> F {
        const { assert!(size_of::<F>() == size_of::<P>()) };
        unsafe { std::mem::transmute_copy(&*(*self.0.cast::<*const P>()).add(n)) }
    }
}

impl Drop for Object {
    fn drop(&mut self) {
        unsafe { self.call::<unsafe extern "system" fn(P) -> u32>(2)(self.0) };
    }
}

pub struct Raw {
    pub w: usize,
    pub h: usize,
    pub bgra: Vec<u8>,
    /// How the camera was held, 1 if nobody says.
    pub held: u16,
}

/// The first picture in `file`.  `fits` sees its size before memory is taken.
pub fn decode(file: &[u8], fits: impl FnOnce(usize, usize) -> io::Result<()>) -> io::Result<Raw> {
    let broken = |hr: Hr| invalid(format!("the picture cannot be read, the file is damaged or of a rare kind (Windows error {hr:#010x})"));
    let ok = |hr: Hr| if hr < 0 { Err(broken(hr)) } else { Ok(()) };
    let len = u32::try_from(file.len()).map_err(|_| invalid("the picture file is too large"))?;

    let _com = Com::start();
    unsafe {
        let factory = Object::from(|out| CoCreateInstance(&FACTORY, null_mut(), 1, &I_FACTORY, out)).map_err(|hr| io::Error::other(format!("Windows cannot open pictures ({hr:#010x})")))?;
        let stream = Object::from(|out| factory.call::<unsafe extern "system" fn(P, *mut P) -> Hr>(14)(factory.0, out)).map_err(broken)?;
        // it only reads, though its type does not say so
        ok(stream.call::<unsafe extern "system" fn(P, *const u8, u32) -> Hr>(16)(stream.0, file.as_ptr(), len))?;
        let decoder = Object::from(|out| factory.call::<unsafe extern "system" fn(P, P, *const Guid, u32, *mut P) -> Hr>(4)(factory.0, stream.0, null(), 0, out)).map_err(broken)?;
        let frame = Object::from(|out| decoder.call::<unsafe extern "system" fn(P, u32, *mut P) -> Hr>(13)(decoder.0, 0, out)).map_err(broken)?;
        let (mut w, mut h) = (0u32, 0u32);
        ok(frame.call::<unsafe extern "system" fn(P, *mut u32, *mut u32) -> Hr>(3)(frame.0, &mut w, &mut h))?;
        let (wide, high) = (w as usize, h as usize);
        fits(wide, high)?;

        let plain = Object::from(|out| factory.call::<unsafe extern "system" fn(P, *mut P) -> Hr>(10)(factory.0, out)).map_err(broken)?;
        type Start = unsafe extern "system" fn(P, P, *const Guid, i32, P, f64, i32) -> Hr;
        ok(plain.call::<Start>(8)(plain.0, frame.0, &BGRA, 0, null_mut(), 0.0, 0))?;
        let size = u32::try_from(wide * high * 4).map_err(|_| invalid("the picture is too large"))?;
        let mut bgra = vec![0u8; size as usize];
        ok(plain.call::<unsafe extern "system" fn(P, *const c_void, u32, u32, *mut u8) -> Hr>(7)(plain.0, null(), w * 4, size, bgra.as_mut_ptr()))?;
        Ok(Raw { w: wide, h: high, bgra, held: held(&frame).unwrap_or(1) })
    }
}

fn held(frame: &Object) -> Option<u16> {
    const NAME: &CStr = c"System.Photo.Orientation";
    let name: Vec<u16> = NAME.to_bytes_with_nul().iter().map(|&b| b as u16).collect();
    unsafe {
        let notes = Object::from(|out| frame.call::<unsafe extern "system" fn(P, *mut P) -> Hr>(8)(frame.0, out)).ok()?;
        let mut v = Value { kind: 0, rest: [0; 3], data: [0; 2] };
        let hr = notes.call::<unsafe extern "system" fn(P, *const u16, *mut Value) -> Hr>(5)(notes.0, name.as_ptr(), &mut v);
        let held = (hr >= 0 && v.kind == U16).then_some(v.data[0] as u16);
        PropVariantClear(&mut v);
        held
    }
}
