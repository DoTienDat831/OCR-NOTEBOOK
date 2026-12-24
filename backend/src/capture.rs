use image::RgbImage;

/// Capture a screen region `(x, y, width, height)` in physical screen pixels
/// and return an `RgbImage` matching `mss` coordinates on Windows.
#[cfg(target_os = "windows")]
pub fn grab_screen_region(x: i32, y: i32, width: u32, height: u32) -> Result<RgbImage, String> {
    if width == 0 || height == 0 {
        return Err("Kích thước vùng chụp không hợp lệ.".to_string());
    }

    const SRCCOPY: u32 = 0x00CC0020;
    const CAPTUREBLT: u32 = 0x40000000;
    const DIB_RGB_COLORS: u32 = 0;
    const BI_RGB: u32 = 0;

    #[repr(C)]
    struct BitmapInfoHeader {
        bi_size: u32,
        bi_width: i32,
        bi_height: i32,
        bi_planes: u16,
        bi_bit_count: u16,
        bi_compression: u32,
        bi_size_image: u32,
        bi_x_pels_per_meter: i32,
        bi_y_pels_per_meter: i32,
        bi_clr_used: u32,
        bi_clr_important: u32,
    }

    #[repr(C)]
    struct BitmapInfo {
        bmi_header: BitmapInfoHeader,
        bmi_colors: [u32; 1],
    }

    #[link(name = "user32")]
    unsafe extern "system" {
        fn GetDC(hwnd: isize) -> isize;
        fn ReleaseDC(hwnd: isize, hdc: isize) -> i32;
    }

    #[link(name = "gdi32")]
    unsafe extern "system" {
        fn CreateCompatibleDC(hdc: isize) -> isize;
        fn DeleteDC(hdc: isize) -> i32;
        fn CreateCompatibleBitmap(hdc: isize, cx: i32, cy: i32) -> isize;
        fn SelectObject(hdc: isize, h: isize) -> isize;
        fn DeleteObject(ho: isize) -> i32;
        fn BitBlt(
            hdc: isize,
            x: i32,
            y: i32,
            cx: i32,
            cy: i32,
            hdc_src: isize,
            x1: i32,
            y1: i32,
            rop: u32,
        ) -> i32;
        fn GetDIBits(
            hdc: isize,
            hbm: isize,
            start: u32,
            c_lines: u32,
            lpv_bits: *mut u8,
            lpbmi: *mut BitmapInfo,
            usage: u32,
        ) -> i32;
    }

    unsafe {
        let hdc_screen = GetDC(0);
        if hdc_screen == 0 {
            return Err("Không lấy được DC màn hình Windows.".to_string());
        }
        let hdc_mem = CreateCompatibleDC(hdc_screen);
        if hdc_mem == 0 {
            ReleaseDC(0, hdc_screen);
            return Err("Không tạo được CompatibleDC.".to_string());
        }
        let hbm = CreateCompatibleBitmap(hdc_screen, width as i32, height as i32);
        if hbm == 0 {
            DeleteDC(hdc_mem);
            ReleaseDC(0, hdc_screen);
            return Err("Không tạo được bitmap chụp màn hình.".to_string());
        }
        let old_obj = SelectObject(hdc_mem, hbm);
        let ok = BitBlt(
            hdc_mem,
            0,
            0,
            width as i32,
            height as i32,
            hdc_screen,
            x,
            y,
            SRCCOPY | CAPTUREBLT,
        );
        if ok == 0 {
            SelectObject(hdc_mem, old_obj);
            DeleteObject(hbm);
            DeleteDC(hdc_mem);
            ReleaseDC(0, hdc_screen);
            return Err("BitBlt chụp màn hình thất bại.".to_string());
        }

        let mut bmi = BitmapInfo {
            bmi_header: BitmapInfoHeader {
                bi_size: std::mem::size_of::<BitmapInfoHeader>() as u32,
                bi_width: width as i32,
                bi_height: -(height as i32), // top-down DIB
                bi_planes: 1,
                bi_bit_count: 32,
                bi_compression: BI_RGB,
                bi_size_image: 0,
                bi_x_pels_per_meter: 0,
                bi_y_pels_per_meter: 0,
                bi_clr_used: 0,
                bi_clr_important: 0,
            },
            bmi_colors: [0],
        };

        let mut bgra = vec![0u8; (width as usize) * (height as usize) * 4];
        let lines = GetDIBits(
            hdc_mem,
            hbm,
            0,
            height,
            bgra.as_mut_ptr(),
            &mut bmi as *mut BitmapInfo,
            DIB_RGB_COLORS,
        );

        SelectObject(hdc_mem, old_obj);
        DeleteObject(hbm);
        DeleteDC(hdc_mem);
        ReleaseDC(0, hdc_screen);

        if lines == 0 {
            return Err("GetDIBits đọc pixel màn hình thất bại.".to_string());
        }

        let mut rgb = Vec::with_capacity((width as usize) * (height as usize) * 3);
        for chunk in bgra.chunks_exact(4) {
            rgb.push(chunk[2]); // R
            rgb.push(chunk[1]); // G
            rgb.push(chunk[0]); // B
        }
        RgbImage::from_raw(width, height, rgb)
            .ok_or_else(|| "Không tạo được RgbImage từ dữ liệu màn hình.".to_string())
    }
}

#[cfg(not(target_os = "windows"))]
pub fn grab_screen_region(_x: i32, _y: i32, _width: u32, _height: u32) -> Result<RgbImage, String> {
    Err("Chụp vùng màn hình hiện chỉ hỗ trợ Windows.".to_string())
}

fn encode_thumbnail_jpeg_data_url(img: &RgbImage, max_w: u32) -> Option<String> {
    use base64::Engine as _;
    use image::codecs::jpeg::JpegEncoder;
    use image::imageops::{resize, FilterType};

    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return None;
    }
    let resized = if w > max_w {
        let new_h = ((h as f64) * (max_w as f64) / (w as f64)).round().max(1.0) as u32;
        resize(img, max_w, new_h, FilterType::Triangle)
    } else {
        img.clone()
    };

    let mut buf: Vec<u8> = Vec::new();
    let mut enc = JpegEncoder::new_with_quality(&mut buf, 72);
    enc.encode_image(&resized).ok()?;
    let b64 = base64::engine::general_purpose::STANDARD.encode(&buf);
    Some(format!("data:image/jpeg;base64,{b64}"))
}

/// Chụp ảnh thu nhỏ (thumbnail) của 1 cửa sổ Windows (kể cả cửa sổ đang nằm phía sau)
/// giống preview Alt+Tab bằng `PrintWindow(..., PW_RENDERFULLCONTENT)`.
#[cfg(target_os = "windows")]
pub fn capture_window_thumbnail_data_url(
    hwnd: isize,
    width: u32,
    height: u32,
    max_w: u32,
) -> Option<String> {
    if hwnd == 0 || width < 32 || height < 32 {
        return None;
    }

    const PW_RENDERFULLCONTENT: u32 = 0x00000002;
    const DIB_RGB_COLORS: u32 = 0;
    const BI_RGB: u32 = 0;

    #[repr(C)]
    struct BitmapInfoHeader {
        bi_size: u32,
        bi_width: i32,
        bi_height: i32,
        bi_planes: u16,
        bi_bit_count: u16,
        bi_compression: u32,
        bi_size_image: u32,
        bi_x_pels_per_meter: i32,
        bi_y_pels_per_meter: i32,
        bi_clr_used: u32,
        bi_clr_important: u32,
    }

    #[repr(C)]
    struct BitmapInfo {
        bmi_header: BitmapInfoHeader,
        bmi_colors: [u32; 1],
    }

    #[link(name = "user32")]
    unsafe extern "system" {
        fn GetDC(hwnd: isize) -> isize;
        fn ReleaseDC(hwnd: isize, hdc: isize) -> i32;
        fn PrintWindow(hwnd: isize, hdc_blt: isize, n_flags: u32) -> i32;
    }

    #[link(name = "gdi32")]
    unsafe extern "system" {
        fn CreateCompatibleDC(hdc: isize) -> isize;
        fn DeleteDC(hdc: isize) -> i32;
        fn CreateCompatibleBitmap(hdc: isize, cx: i32, cy: i32) -> isize;
        fn SelectObject(hdc: isize, h: isize) -> isize;
        fn DeleteObject(ho: isize) -> i32;
        fn GetDIBits(
            hdc: isize,
            hbm: isize,
            start: u32,
            c_lines: u32,
            lpv_bits: *mut u8,
            lpbmi: *mut BitmapInfo,
            usage: u32,
        ) -> i32;
    }

    let cw = width.min(3840);
    let ch = height.min(2160);

    unsafe {
        let hdc_screen = GetDC(0);
        if hdc_screen == 0 {
            return None;
        }
        let hdc_mem = CreateCompatibleDC(hdc_screen);
        if hdc_mem == 0 {
            ReleaseDC(0, hdc_screen);
            return None;
        }
        let hbm = CreateCompatibleBitmap(hdc_screen, cw as i32, ch as i32);
        if hbm == 0 {
            DeleteDC(hdc_mem);
            ReleaseDC(0, hdc_screen);
            return None;
        }
        let old_obj = SelectObject(hdc_mem, hbm);

        let mut ok = PrintWindow(hwnd, hdc_mem, PW_RENDERFULLCONTENT);
        if ok == 0 {
            ok = PrintWindow(hwnd, hdc_mem, 0);
        }

        let result = if ok != 0 {
            let mut bmi = BitmapInfo {
                bmi_header: BitmapInfoHeader {
                    bi_size: std::mem::size_of::<BitmapInfoHeader>() as u32,
                    bi_width: cw as i32,
                    bi_height: -(ch as i32),
                    bi_planes: 1,
                    bi_bit_count: 32,
                    bi_compression: BI_RGB,
                    bi_size_image: 0,
                    bi_x_pels_per_meter: 0,
                    bi_y_pels_per_meter: 0,
                    bi_clr_used: 0,
                    bi_clr_important: 0,
                },
                bmi_colors: [0],
            };
            let mut bgra = vec![0u8; (cw as usize) * (ch as usize) * 4];
            let lines = GetDIBits(
                hdc_mem,
                hbm,
                0,
                ch,
                bgra.as_mut_ptr(),
                &mut bmi as *mut BitmapInfo,
                DIB_RGB_COLORS,
            );
            if lines > 0 {
                let mut rgb = Vec::with_capacity((cw as usize) * (ch as usize) * 3);
                for chunk in bgra.chunks_exact(4) {
                    rgb.push(chunk[2]);
                    rgb.push(chunk[1]);
                    rgb.push(chunk[0]);
                }
                RgbImage::from_raw(cw, ch, rgb)
                    .and_then(|img| encode_thumbnail_jpeg_data_url(&img, max_w))
            } else {
                None
            }
        } else {
            None
        };

        SelectObject(hdc_mem, old_obj);
        DeleteObject(hbm);
        DeleteDC(hdc_mem);
        ReleaseDC(0, hdc_screen);
        result
    }
}

#[cfg(not(target_os = "windows"))]
pub fn capture_window_thumbnail_data_url(
    _hwnd: isize,
    _width: u32,
    _height: u32,
    _max_w: u32,
) -> Option<String> {
    None
}

pub fn capture_screen_thumbnail_data_url(
    x: i32,
    y: i32,
    width: u32,
    height: u32,
    max_w: u32,
) -> Option<String> {
    let img = grab_screen_region(x, y, width, height).ok()?;
    encode_thumbnail_jpeg_data_url(&img, max_w)
}
