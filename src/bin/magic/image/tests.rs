use super::*;

/// 3 x 2: red, green, blue / dark, brown, white.
const SIX: [u8; 18] = [255, 0, 0, 0, 255, 0, 0, 0, 255, 10, 20, 30, 200, 100, 50, 255, 255, 255];
const PNG: &str = "iVBORw0KGgoAAAANSUhEUgAAAAMAAAACCAIAAAASFvFNAAAAGElEQVR4nGP4z8DAAMFcInInUoz+//8PADwZB5XvwsbYAAAAAElFTkSuQmCC";
/// The same, held as in `TURNED`: notes in either order of bytes.
const PNG_TURNED: [&str; 2] = [
    "iVBORw0KGgoAAAANSUhEUgAAAAMAAAACCAIAAAASFvFNAAAAJmVYSWZJSSoACAAAAAIAAAEEAAEAAAADAAAAEgEDAAEAAAAGAAAAAAAAAGZW0+AAAAAYSURBVHicY/jPwMAAwVwicidSjP7//w8APBkHle/CxtgAAAAASUVORK5CYII=",
    "iVBORw0KGgoAAAANSUhEUgAAAAMAAAACCAIAAAASFvFNAAAAJmVYSWZNTQAqAAAACAACAQAABAAAAAEAAAADARIAAwAAAAEABgAAAAAAAML+gZsAAAAYSURBVHicY/jPwMAAwVwicidSjP7//w8APBkHle/CxtgAAAAASUVORK5CYII=",
];
const BMP: &str = "Qk1OAAAAAAAAADYAAAAoAAAAAwAAAAIAAAABABgAAAAAABgAAADEDgAAxA4AAAAAAAAAAAAAHhQKMmTI////AAAAAAD/AP8A/wAAAAAA";
const GIF: &str = "R0lGODdhAwACAIIAAP///wD/AMhkMgoUHv8AAAAA/wAAAAAAACwAAAAAAwACAAAICQAJBCgwQACAgAA7";
const WEBP: &str = "UklGRkIAAABXRUJQVlA4TDYAAAAvAkAAAC9AkG2zQdzr/jLTIJO2yV//dmZtZNI2rYf986+y8x9o5JGs+wYEApSx4oFtIvof4wU=";
/// 2 x 1: red that cannot be seen, blue that half can.
const CLEAR: &str = "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAYAAAD0In+KAAAADklEQVR4nGP4zwACJxoAChECSO+rWugAAAAASUVORK5CYII=";
const GRAY: &str = "iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAAAAABX3VL4AAAADklEQVR4nGNgCGBY8B8AA4UB8Nm1qigAAAAASUVORK5CYII=";
/// 16 x 8 in the file, red on the left; the camera was held upright.
const TURNED: &str = "/9j/4AAQSkZJRgABAQAAAQABAAD/4QAiRXhpZgAATU0AKgAAAAgAAQESAAMAAAABAAYAAAAAAAD/2wBDAAIBAQEBAQIBAQECAgICAgQDAgICAgUEBAMEBgUGBgYFBgYGBwkIBgcJBwYGCAsICQoKCgoKBggLDAsKDAkKCgr/2wBDAQICAgICAgUDAwUKBwYHCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgr/wAARCAAIABADAREAAhEBAxEB/8QAFAABAAAAAAAAAAAAAAAAAAAACP/EABQQAQAAAAAAAAAAAAAAAAAAAAD/xAAVAQEBAAAAAAAAAAAAAAAAAAAJB//EABQRAQAAAAAAAAAAAAAAAAAAAAD/2gAMAwEAAhEDEQA/ACGhZVBfO4G9/9k=";

const FROM: &str = "f8c2becf931aed15f5d3ef2d059d9f3c36ec6d2ec75220cd240786de399208950e0f160a90d0181807290b553b68e16ee2c9089f1a1ba37a2129c94346a6e42832b300b1893f0dbcff405e08089c191d9d92be73db872764ed7f48e3a815498410998c6b50a33d6e2fe594aa616e38964ac13e2ceeefe2bc0ecdb9c149eecdf4a06e44c94f68c14858c5ea51943007a695287ea628363bb20d9987de3bbfef4ac19a52f073a76100b9d2b0134cb134f96d5ea2f1c505644c32f7a623fa62615067c1080b3d2d47e41d5aa4a9093dcd95e712a33e0ec0a7787351ba306b7bf5c5347b777986c1c4";
const TO_5X4: &str = "a1794f707e6370797d6646784b69834c5d715f3a768c84787bc27e4385ad75699a7d5597804c827097c464b28c689e75519b7a975a887e63916c9654";
const TO_11X3: &str = "62766499933694167e56814730a38a9394749c345f7770702d856d7567b315686e416899455381e16786303376733da97b548cb5b55e57bfb17399d56dba9447849e75923081adb23548b95ac755866685be44625257b5784dc89397646ba94e499372";

fn hex(s: &str) -> Vec<u8> {
    s.as_bytes().chunks(2).map(|c| u8::from_str_radix(std::str::from_utf8(c).expect("ascii"), 16).expect("hex")).collect()
}

fn file(code: &str) -> Vec<u8> {
    base64(code).expect("base64")
}

fn close(a: &[u8], b: &[u8], by: u8) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.abs_diff(*b) <= by)
}

/// The models learned from pictures that Pillow had resized.
#[test]
fn resize_gives_the_pixels_of_pillow() {
    let from = Image { w: 11, h: 7, rgb: hex(FROM) };
    for (w, h, want) in [(5, 4, TO_5X4), (11, 3, TO_11X3)] {
        let got = resize(&from, w, h, Filter::Cubic);
        assert_eq!((got.w, got.h, got.rgb), (w, h, hex(want)), "{w} x {h}");
    }
}

#[test]
fn resize_keeps_one_colour() {
    let from = Image { w: 3, h: 50, rgb: [7, 130, 255].repeat(150) };
    for (w, h) in [(1, 1), (90, 2), (3, 50), (2, 200)] {
        assert_eq!(resize(&from, w, h, Filter::Cubic).rgb, [7, 130, 255].repeat(w * h), "{w} x {h}");
    }
}

#[test]
fn the_usual_files_open() {
    for (name, code) in [("png", PNG), ("bmp", BMP), ("gif", GIF), ("webp", WEBP)] {
        let got = open(&file(code)).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!((got.w, got.h, &got.rgb[..]), (3, 2, &SIX[..]), "{name}");
    }
    assert_eq!(open(&file(GRAY)).expect("gray").rgb, [[0; 3], [80; 3], [160; 3], [255; 3]].concat());
}

#[test]
fn what_is_clear_becomes_white() {
    let got = open(&file(CLEAR)).expect("clear");
    assert!(close(&got.rgb, &[255, 255, 255, 127, 127, 227], 1), "{:?}", got.rgb);
}

#[test]
fn a_turned_photo_stands_upright() {
    let got = open(&file(TURNED)).expect("photo");
    assert_eq!((got.w, got.h), (8, 16));
    let at = |r: usize, c: usize| &got.rgb[(r * 8 + c) * 3..][..3];
    assert!(close(at(2, 4), &[200, 30, 30], 3) && close(at(13, 4), &[20, 20, 200], 3), "{:?} {:?}", at(2, 4), at(13, 4));
}

#[test]
fn a_turned_png_stands_upright() {
    let want = turn(open(&file(PNG)).expect("png"), 6);
    for code in PNG_TURNED {
        let got = open(&file(code)).expect("png");
        assert_eq!((got.w, got.h, &got.rgb), (2, 3, &want.rgb));
    }
}

#[test]
fn every_way_to_hold_a_camera() {
    let six = || Image { w: 3, h: 2, rgb: SIX.to_vec() };
    let letters = |i: &Image| -> String { i.rgb.chunks(3).map(|p| char::from(b'a' + SIX.chunks(3).position(|q| p == q).expect("one of six") as u8)).collect() };
    // abc / def
    for (how, w, want) in [(1, 3, "abcdef"), (2, 3, "cbafed"), (3, 3, "fedcba"), (4, 3, "defabc"), (5, 2, "adbecf"), (6, 2, "daebfc"), (7, 2, "fcebda"), (8, 2, "cfbead"), (0, 3, "abcdef"), (77, 3, "abcdef")] {
        let got = turn(six(), how);
        assert_eq!((got.w, letters(&got).as_str()), (w, want), "way {how}");
    }
}

#[test]
fn bad_files_are_errors() {
    let png = file(PNG);
    let jpeg = file(TURNED);
    for bad in [&b""[..], b"hello", &png[..8], &png[..30], &jpeg[..100], b"GIF89a", b"BM", b"II*\0abcdefgh"] {
        assert!(open(bad).is_err(), "{} bytes", bad.len());
    }
    // a few bytes must not be able to ask for gigabytes
    let mut huge = png.clone();
    huge[16..20].copy_from_slice(&60000u32.to_be_bytes());
    huge[20..24].copy_from_slice(&60000u32.to_be_bytes());
    huge[29..33].copy_from_slice(&0x0fb0e215u32.to_be_bytes());
    let why = open(&huge).err().expect("too large").to_string();
    assert!(why.contains("60000 x 60000"), "{why}");
}

/// Windows opens the first half of a file and leaves the rest black.
#[test]
fn a_file_that_was_cut_off_is_not_shown() {
    for (name, code) in [("png", PNG), ("bmp", BMP), ("gif", GIF), ("webp", WEBP), ("jpeg", TURNED)] {
        let all = file(code);
        // the mark for the end of a GIF adds nothing, nor does the check sum of an empty part
        let needed = all.len() - match name { "gif" => 1, "png" => 4, _ => 0 };
        let opened: Vec<usize> = (0..needed).filter(|&n| open(&all[..n]).is_ok()).collect();
        assert!(opened.is_empty(), "{name} of {needed} bytes opened with {opened:?}");
        // some programs leave a few bytes behind the end
        assert!(open(&[&all[..], b"\0\0\r\n"].concat()).is_ok(), "{name}");
    }
}

/// Whatever arrives, the answer is a picture or an error.
#[test]
fn damaged_files_do_no_harm() {
    for code in [PNG, PNG_TURNED[0], BMP, GIF, WEBP, TURNED, CLEAR] {
        let whole = file(code);
        for i in 0..whole.len() {
            let mut bad = whole.clone();
            bad[i] ^= 0xa5;
            if let Ok(got) = open(&bad) {
                assert_eq!(got.rgb.len(), got.w * got.h * 3);
            }
        }
    }
}

#[test]
fn base64_as_clients_write_it() {
    assert_eq!(base64("").expect("nothing"), b"");
    for (code, want) in [("TWFu", "Man"), ("TWE=", "Ma"), ("TWE", "Ma"), ("TQ==", "M"), ("TW\r\nFu", "Man")] {
        assert_eq!(base64(code).expect(code), want.as_bytes(), "{code}");
    }
    assert_eq!(base64("-_-_").expect("the form for addresses"), base64("+/+/").expect("plain"));
    for bad in ["T", "TWFuT", "TW!u", "TQ==TQ==", "=", "T==="] {
        assert!(base64(bad).is_err(), "{bad}");
    }
}

#[test]
fn addresses() {
    assert_eq!(from_address(&format!("data:image/png;base64,{PNG}")).expect("png"), file(PNG));
    assert_eq!(from_address("DATA:;BASE64,TWFu").expect("short"), b"Man");
    for bad in ["https://example.com/a.png", "file:///c:/a.png", "data:image/png,abc", "data:", ""] {
        assert!(from_address(bad).is_err(), "{bad}");
    }
}
