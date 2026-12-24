use serde::{Deserialize, Serialize};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
use tauri::{AppHandle, Emitter, Manager, WebviewUrl, WebviewWindowBuilder};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ScreenRegion {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    pub scale_factor: f64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MonitorMetrics {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    pub scale_factor: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DesktopWindowInfo {
    pub hwnd: isize,
    pub title: String,
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    pub thumbnail: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LiveOverlayBox {
    pub id: String,
    pub x1: f64,
    pub y1: f64,
    pub x2: f64,
    pub y2: f64,
    pub text: String,
    pub translated_text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LiveOverlayPayload {
    pub image_width: f64,
    pub image_height: f64,
    pub boxes: Vec<LiveOverlayBox>,
    pub status_text: String,
}

struct HotkeyState {
    hotkey: Arc<Mutex<Option<String>>>,
}

struct LiveOverlayLockState {
    locked: Arc<AtomicBool>,
}

fn start_embedded_rust_backend(app: &AppHandle) {
    let resource_dir = app.path().resource_dir().ok();
    let app_data_dir = app.path().app_local_data_dir().ok();
    let cfg = ocr_notebook_backend::BackendConfig::discover(
        resource_dir.as_deref(),
        app_data_dir.as_deref(),
    );
    ocr_notebook_backend::spawn_embedded_server(cfg);
}

#[cfg(target_os = "windows")]
mod win_native {
    use super::DesktopWindowInfo;

    const WDA_EXCLUDEFROMCAPTURE: u32 = 0x00000011;
    const GWL_EXSTYLE: i32 = -20;
    const WS_EX_TOOLWINDOW: i32 = 0x00000080;
    const SW_RESTORE: i32 = 9;

    #[repr(C)]
    struct Rect {
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    }

    #[repr(C)]
    struct Point {
        x: i32,
        y: i32,
    }

    type EnumWindowsProc = unsafe extern "system" fn(isize, isize) -> i32;

    unsafe extern "system" {
        fn SetWindowDisplayAffinity(hwnd: isize, dw_affinity: u32) -> i32;
        fn GetAsyncKeyState(v_key: i32) -> i16;
        fn GetCursorPos(lp_point: *mut Point) -> i32;
        fn EnumWindows(lp_enum_func: EnumWindowsProc, l_param: isize) -> i32;
        fn IsWindowVisible(hwnd: isize) -> i32;
        fn IsIconic(hwnd: isize) -> i32;
        fn GetWindowTextLengthW(hwnd: isize) -> i32;
        fn GetWindowTextW(hwnd: isize, lp_string: *mut u16, n_max_count: i32) -> i32;
        fn GetWindowRect(hwnd: isize, lp_rect: *mut Rect) -> i32;
        fn GetWindowLongW(hwnd: isize, n_index: i32) -> i32;
        fn ShowWindow(hwnd: isize, n_cmd_show: i32) -> i32;
        fn SetForegroundWindow(hwnd: isize) -> i32;
    }

    unsafe extern "system" fn enum_cb(hwnd: isize, l_param: isize) -> i32 {
        unsafe {
            if IsWindowVisible(hwnd) == 0 {
                return 1;
            }
            let ex_style = GetWindowLongW(hwnd, GWL_EXSTYLE);
            if (ex_style & WS_EX_TOOLWINDOW) != 0 {
                return 1;
            }
            let len = GetWindowTextLengthW(hwnd);
            if len <= 0 {
                return 1;
            }
            let mut buf = vec![0u16; (len as usize) + 1];
            let copied = GetWindowTextW(hwnd, buf.as_mut_ptr(), buf.len() as i32);
            if copied <= 0 {
                return 1;
            }
            let title = String::from_utf16_lossy(&buf[..copied as usize]).trim().to_string();
            if title.is_empty()
                || title == "Program Manager"
                || title == "Windows Input Experience"
                || title == "Microsoft Text Input Application"
                || title == "OCR Notebook"
                || title == "OCR Screen Overlay"
                || title == "Realtime Translation Overlay"
                || title == "Realtime Floating Toolbar"
            {
                return 1;
            }

            let mut rect = Rect {
                left: 0,
                top: 0,
                right: 0,
                bottom: 0,
            };
            if GetWindowRect(hwnd, &mut rect) == 0 {
                return 1;
            }
            let w = (rect.right - rect.left).max(0) as u32;
            let h = (rect.bottom - rect.top).max(0) as u32;
            if w < 160 || h < 100 {
                return 1;
            }

            let out = &mut *(l_param as *mut Vec<DesktopWindowInfo>);
            out.push(DesktopWindowInfo {
                hwnd,
                title,
                x: rect.left,
                y: rect.top,
                width: w,
                height: h,
                thumbnail: None,
            });
            1
        }
    }

    pub fn enumerate_windows() -> Vec<DesktopWindowInfo> {
        let mut list: Vec<DesktopWindowInfo> = Vec::new();
        unsafe {
            let _ = EnumWindows(enum_cb, (&mut list as *mut Vec<DesktopWindowInfo>) as isize);
        }
        list
    }

    pub fn focus_window(hwnd: isize) {
        if hwnd == 0 {
            return;
        }
        unsafe {
            if IsIconic(hwnd) != 0 {
                let _ = ShowWindow(hwnd, SW_RESTORE);
            }
            let _ = SetForegroundWindow(hwnd);
        }
    }

    pub fn exclude_from_capture(hwnd: isize) {
        unsafe {
            let _ = SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE);
        }
    }

    fn is_vk_down(vk: i32) -> bool {
        unsafe { (GetAsyncKeyState(vk) as u16 & 0x8000) != 0 }
    }

    pub fn is_escape_pressed() -> bool {
        is_vk_down(0x1B)
    }

    pub fn cursor_pos() -> Option<(i32, i32)> {
        let mut pt = Point { x: 0, y: 0 };
        let ok = unsafe { GetCursorPos(&mut pt) };
        if ok != 0 {
            Some((pt.x, pt.y))
        } else {
            None
        }
    }

    pub fn is_hotkey_pressed(combo: &str) -> bool {
        let lower = combo.trim().to_ascii_lowercase();
        let need_alt = lower.contains("alt+");
        let need_ctrl = lower.contains("ctrl+");
        let need_shift = lower.contains("shift+");

        if need_alt && !is_vk_down(0x12) {
            return false;
        }
        if need_ctrl && !is_vk_down(0x11) {
            return false;
        }
        if need_shift && !is_vk_down(0x10) {
            return false;
        }

        let key_part = lower.rsplit('+').next().unwrap_or("");
        let vk = match key_part {
            "f6" => 0x75,
            "f7" => 0x76,
            "f8" => 0x77,
            "f9" => 0x78,
            "f10" => 0x79,
            "f11" => 0x7A,
            "t" => 0x54,
            "q" => 0x51,
            "r" => 0x52,
            "d" => 0x44,
            "space" => 0x20,
            _ => return false,
        };
        is_vk_down(vk)
    }
}

#[tauri::command]
fn get_primary_monitor_metrics(app: AppHandle) -> Result<MonitorMetrics, String> {
    let monitor = app
        .primary_monitor()
        .map_err(|e| e.to_string())?
        .ok_or_else(|| "Không tìm thấy màn hình chính".to_string())?;

    let pos = monitor.position();
    let size = monitor.size();
    Ok(MonitorMetrics {
        x: pos.x,
        y: pos.y,
        width: size.width,
        height: size.height,
        scale_factor: monitor.scale_factor(),
    })
}

#[tauri::command]
async fn open_overlay(app: AppHandle, hide_main: bool) -> Result<(), String> {
    if hide_main {
        if let Some(main_win) = app.get_webview_window("main") {
            let _ = main_win.hide();
        }
    }

    if let Some(existing) = app.get_webview_window("overlay") {
        let _ = existing.destroy();
    }

    let (lx, ly, lw, lh) = if let Ok(Some(monitor)) = app.primary_monitor() {
        let pos = monitor.position();
        let size = monitor.size();
        let scale = monitor.scale_factor();
        (
            pos.x as f64 / scale,
            pos.y as f64 / scale,
            size.width as f64 / scale,
            size.height as f64 / scale,
        )
    } else {
        (0.0, 0.0, 1920.0, 1080.0)
    };

    let win = WebviewWindowBuilder::new(
        &app,
        "overlay",
        WebviewUrl::App("index.html?mode=overlay".into()),
    )
    .title("OCR Screen Overlay")
    .inner_size(lw, lh)
    .position(lx, ly)
    .transparent(true)
    .decorations(false)
    .always_on_top(true)
    .skip_taskbar(true)
    .shadow(false)
    .resizable(false)
    .focused(true)
    .build()
    .map_err(|e| {
        if let Some(main_win) = app.get_webview_window("main") {
            let _ = main_win.show();
            let _ = main_win.set_focus();
        }
        e.to_string()
    })?;

    let _ = win.set_focus();
    Ok(())
}

#[tauri::command]
async fn close_overlay(app: AppHandle) -> Result<(), String> {
    if let Some(overlay) = app.get_webview_window("overlay") {
        let _ = overlay.destroy();
    }
    // Nếu đang ở chế độ Floating Realtime thì không bật lại cửa sổ chính
    if app.get_webview_window("realtime-toolbar").is_some() {
        return Ok(());
    }
    if let Some(main_win) = app.get_webview_window("main") {
        let _ = main_win.show();
        let _ = main_win.unminimize();
        let _ = main_win.set_focus();
    }
    Ok(())
}

#[tauri::command]
async fn show_main_window(app: AppHandle) -> Result<(), String> {
    if let Some(main_win) = app.get_webview_window("main") {
        let _ = main_win.show();
        let _ = main_win.unminimize();
        let _ = main_win.set_focus();
    }
    Ok(())
}

#[tauri::command]
async fn submit_region(app: AppHandle, region: ScreenRegion) -> Result<(), String> {
    if let Some(overlay) = app.get_webview_window("overlay") {
        let _ = overlay.destroy();
    }
    // Chờ DWM gỡ hẳn cửa sổ overlay khỏi màn hình trước khi backend chụp ảnh
    std::thread::sleep(std::time::Duration::from_millis(90));

    // Nếu đang mở Floating Realtime Toolbar (bấm nút PICK trên thanh nổi), cập nhật thẳng khung live-overlay
    if let Some(tb_win) = app.get_webview_window("realtime-toolbar") {
        let scale = if region.scale_factor > 0.0 {
            region.scale_factor
        } else {
            1.0
        };
        let lx = region.x as f64 / scale;
        let ly = region.y as f64 / scale;
        let lw = (region.width as f64 / scale).max(160.0);
        let lh = (region.height as f64 / scale).max(70.0);

        if let Some(live_win) = app.get_webview_window("live-overlay") {
            let _ = live_win.set_position(tauri::LogicalPosition::new(lx, ly));
            let _ = live_win.set_size(tauri::LogicalSize::new(lw, lh));
            let _ = live_win.show();
        }
        let _ = tb_win.emit("realtime-region-picked", region);
        return Ok(());
    }

    if let Some(main_win) = app.get_webview_window("main") {
        main_win
            .emit("region-selected", region)
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[tauri::command]
async fn open_live_overlay(app: AppHandle, region: ScreenRegion) -> Result<(), String> {
    let scale = if region.scale_factor > 0.0 {
        region.scale_factor
    } else {
        1.0
    };
    let lx = region.x as f64 / scale;
    let ly = region.y as f64 / scale;
    let lw = (region.width as f64 / scale).max(60.0);
    let lh = (region.height as f64 / scale).max(32.0);

    if let Some(existing) = app.get_webview_window("live-overlay") {
        let _ = existing.set_position(tauri::LogicalPosition::new(lx, ly));
        let _ = existing.set_size(tauri::LogicalSize::new(lw, lh));
        let _ = existing.set_ignore_cursor_events(true);
        let _ = existing.show();
        #[cfg(target_os = "windows")]
        if let Ok(hwnd) = existing.hwnd() {
            win_native::exclude_from_capture(hwnd.0 as isize);
        }
        return Ok(());
    }

    let win = WebviewWindowBuilder::new(
        &app,
        "live-overlay",
        WebviewUrl::App("index.html?mode=live-overlay".into()),
    )
    .title("Realtime Translation Overlay")
    .inner_size(lw, lh)
    .position(lx, ly)
    .transparent(true)
    .decorations(false)
    .always_on_top(true)
    .skip_taskbar(true)
    .shadow(false)
    .resizable(false)
    .focused(false)
    .build()
    .map_err(|e| e.to_string())?;

    let _ = win.set_ignore_cursor_events(true);
    #[cfg(target_os = "windows")]
    if let Ok(hwnd) = win.hwnd() {
        win_native::exclude_from_capture(hwnd.0 as isize);
    }

    Ok(())
}

#[tauri::command]
fn update_live_overlay(app: AppHandle, payload: LiveOverlayPayload) -> Result<(), String> {
    if let Some(win) = app.get_webview_window("live-overlay") {
        win.emit("live-overlay-update", payload)
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[tauri::command]
async fn list_desktop_windows(app: AppHandle) -> Vec<DesktopWindowInfo> {
    let mut windows: Vec<DesktopWindowInfo> = Vec::new();

    // Thêm card Toàn màn hình (Desktop) đầu tiên kèm thumbnail màn hình chính
    if let Ok(Some(monitor)) = app.primary_monitor() {
        let pos = monitor.position();
        let size = monitor.size();
        let thumb = ocr_notebook_backend::capture::capture_screen_thumbnail_data_url(
            pos.x,
            pos.y,
            size.width,
            size.height,
            320,
        );
        windows.push(DesktopWindowInfo {
            hwnd: 0,
            title: "__FULL_DESKTOP__".to_string(),
            x: pos.x,
            y: pos.y,
            width: size.width,
            height: size.height,
            thumbnail: thumb,
        });
    }

    #[cfg(target_os = "windows")]
    {
        let mut enumerated = win_native::enumerate_windows();
        // Giới hạn tối đa 16 cửa sổ để chụp thumbnail siêu nhanh
        enumerated.truncate(16);
        for w in &mut enumerated {
            w.thumbnail = ocr_notebook_backend::capture::capture_window_thumbnail_data_url(
                w.hwnd, w.width, w.height, 320,
            );
        }
        windows.extend(enumerated);
    }

    windows
}

#[tauri::command]
async fn start_floating_realtime(
    app: AppHandle,
    lock_state: tauri::State<'_, LiveOverlayLockState>,
    target_hwnd: Option<isize>,
    region: ScreenRegion,
) -> Result<(), String> {
    lock_state.locked.store(false, Ordering::Relaxed);
    if let Some(main_win) = app.get_webview_window("main") {
        let _ = main_win.hide();
    }

    #[cfg(target_os = "windows")]
    if let Some(hwnd) = target_hwnd {
        if hwnd != 0 {
            win_native::focus_window(hwnd);
        }
    }

    let scale = if region.scale_factor > 0.0 {
        region.scale_factor
    } else if let Ok(Some(m)) = app.primary_monitor() {
        m.scale_factor()
    } else {
        1.0
    };

    let lx = region.x as f64 / scale;
    let ly = region.y as f64 / scale;
    let lw = (region.width as f64 / scale).max(260.0);
    let lh = (region.height as f64 / scale).max(110.0);

    // 1. Tạo hoặc cập nhật khung vùng quét nổi (Component #2: resizable capture box)
    if let Some(existing) = app.get_webview_window("live-overlay") {
        let _ = existing.destroy();
    }

    let overlay_win = WebviewWindowBuilder::new(
        &app,
        "live-overlay",
        WebviewUrl::App("index.html?mode=live-overlay".into()),
    )
    .title("Realtime Translation Overlay")
    .inner_size(lw, lh)
    .position(lx, ly)
    .transparent(true)
    .decorations(false)
    .always_on_top(true)
    .skip_taskbar(true)
    .shadow(false)
    .resizable(true)
    .focused(false)
    .build()
    .map_err(|e| e.to_string())?;

    let _ = overlay_win.set_ignore_cursor_events(false);
    let _ = overlay_win.show();
    #[cfg(target_os = "windows")]
    if let Ok(hwnd) = overlay_win.hwnd() {
        win_native::exclude_from_capture(hwnd.0 as isize);
    }

    // 2. Tạo thanh công cụ nổi luôn xuất hiện ở góc trên-trái màn hình (Component #1: floating HUD bar)
    if let Some(existing_tb) = app.get_webview_window("realtime-toolbar") {
        let _ = existing_tb.destroy();
    }

    let (mon_x, mon_y, mon_w) = if let Ok(Some(m)) = app.primary_monitor() {
        let sf = m.scale_factor();
        let pos = m.position();
        (pos.x as f64 / sf, pos.y as f64 / sf, m.size().width as f64 / sf)
    } else {
        (0.0, 0.0, 1920.0)
    };
    let tb_w = 780.0_f64.min((mon_w - 32.0).max(580.0));
    let tb_h = 46.0_f64;
    let tb_x = mon_x + 16.0;
    let tb_y = mon_y + 16.0;

    let tb_win = WebviewWindowBuilder::new(
        &app,
        "realtime-toolbar",
        WebviewUrl::App("index.html?mode=realtime-toolbar".into()),
    )
    .title("Realtime Floating Toolbar")
    .inner_size(tb_w, tb_h)
    .position(tb_x, tb_y)
    .transparent(true)
    .decorations(false)
    .always_on_top(true)
    .skip_taskbar(true)
    .shadow(false)
    .resizable(false)
    .focused(true)
    .build()
    .map_err(|e| e.to_string())?;

    let _ = tb_win.show();
    let _ = tb_win.set_focus();
    #[cfg(target_os = "windows")]
    if let Ok(hwnd) = tb_win.hwnd() {
        win_native::exclude_from_capture(hwnd.0 as isize);
    }

    Ok(())
}

#[tauri::command]
async fn stop_floating_realtime(
    app: AppHandle,
    state: tauri::State<'_, HotkeyState>,
    lock_state: tauri::State<'_, LiveOverlayLockState>,
) -> Result<(), String> {
    lock_state.locked.store(false, Ordering::Relaxed);
    if let Ok(mut guard) = state.hotkey.lock() {
        *guard = None;
    }
    if let Some(tb) = app.get_webview_window("realtime-toolbar") {
        let _ = tb.destroy();
    }
    if let Some(ov) = app.get_webview_window("live-overlay") {
        let _ = ov.destroy();
    }
    if let Some(main_win) = app.get_webview_window("main") {
        let _ = main_win.show();
        let _ = main_win.unminimize();
        let _ = main_win.set_focus();
    }
    Ok(())
}

#[tauri::command]
fn get_live_overlay_region(app: AppHandle) -> Result<ScreenRegion, String> {
    let win = app
        .get_webview_window("live-overlay")
        .ok_or_else(|| "Không tìm thấy khung Realtime Overlay".to_string())?;
    let pos = win.outer_position().map_err(|e| e.to_string())?;
    let size = win.outer_size().map_err(|e| e.to_string())?;
    let scale = win.scale_factor().unwrap_or(1.0);
    Ok(ScreenRegion {
        x: pos.x,
        y: pos.y,
        width: size.width,
        height: size.height,
        scale_factor: scale,
    })
}

#[tauri::command]
async fn set_live_overlay_clickthrough(
    app: AppHandle,
    lock_state: tauri::State<'_, LiveOverlayLockState>,
    clickthrough: bool,
) -> Result<(), String> {
    lock_state.locked.store(clickthrough, Ordering::Relaxed);
    if let Some(win) = app.get_webview_window("live-overlay") {
        let _ = win.set_resizable(!clickthrough);
        win.set_ignore_cursor_events(clickthrough)
            .map_err(|e| e.to_string())?;
    }
    let _ = app.emit("live-overlay-mode", clickthrough);
    Ok(())
}

#[tauri::command]
async fn set_live_overlay_visible(app: AppHandle, visible: bool) -> Result<(), String> {
    if let Some(win) = app.get_webview_window("live-overlay") {
        if visible {
            let _ = win.show();
        } else {
            let _ = win.hide();
        }
    }
    Ok(())
}

#[tauri::command]
async fn close_live_overlay(app: AppHandle) -> Result<(), String> {
    if let Some(win) = app.get_webview_window("live-overlay") {
        let _ = win.destroy();
    }
    Ok(())
}

#[tauri::command]
fn set_realtime_hotkey(
    state: tauri::State<'_, HotkeyState>,
    hotkey: Option<String>,
) -> Result<(), String> {
    let mut guard = state.hotkey.lock().map_err(|e| e.to_string())?;
    *guard = hotkey.and_then(|s| {
        let trimmed = s.trim().to_string();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed)
        }
    });
    Ok(())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let hotkey_arc: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    let hotkey_for_thread = Arc::clone(&hotkey_arc);
    let locked_arc: Arc<AtomicBool> = Arc::new(AtomicBool::new(false));
    let locked_for_thread = Arc::clone(&locked_arc);

    let app = tauri::Builder::default()
        .manage(HotkeyState { hotkey: hotkey_arc })
        .manage(LiveOverlayLockState { locked: locked_arc })
        .setup(move |app| {
            start_embedded_rust_backend(app.handle());
            #[cfg(target_os = "windows")]
            {
                let app_handle = app.handle().clone();
                std::thread::spawn(move || {
                    let mut was_pressed = false;
                    let mut esc_was_pressed = false;
                    let mut last_over_lock_btn = false;
                    loop {
                        std::thread::sleep(std::time::Duration::from_millis(45));

                        // Khi khung live-overlay đang ĐÓNG KHÓA: giữ vùng giữa xuyên chuột,
                        // nhưng nếu con trỏ rê đúng vào nút icon Khóa ở góc trên-phải thì cho bấm để mở khóa lại
                        if locked_for_thread.load(Ordering::Relaxed) {
                            if let Some(ov) = app_handle.get_webview_window("live-overlay") {
                                if let (Ok(pos), Ok(size), Some((cx, cy))) = (
                                    ov.outer_position(),
                                    ov.outer_size(),
                                    win_native::cursor_pos(),
                                ) {
                                    let scale = ov.scale_factor().unwrap_or(1.0);
                                    let zone = (42.0 * scale) as i32;
                                    let right = pos.x + size.width as i32;
                                    let in_lock_zone = cx >= right - zone
                                        && cx <= right
                                        && cy >= pos.y
                                        && cy <= pos.y + zone;
                                    if in_lock_zone != last_over_lock_btn {
                                        let _ = ov.set_ignore_cursor_events(!in_lock_zone);
                                        last_over_lock_btn = in_lock_zone;
                                    }
                                }
                            } else {
                                last_over_lock_btn = false;
                            }
                        } else {
                            last_over_lock_btn = false;
                        }

                        // Failsafe toàn cục: bấm Esc khi cửa sổ overlay đang mở sẽ đóng ngay overlay & khôi phục cửa sổ chính
                        let esc_down = win_native::is_escape_pressed();
                        if esc_down && !esc_was_pressed {
                            if let Some(overlay) = app_handle.get_webview_window("overlay") {
                                let _ = overlay.destroy();
                                if let Some(main_win) = app_handle.get_webview_window("main") {
                                    let _ = main_win.show();
                                    let _ = main_win.unminimize();
                                    let _ = main_win.set_focus();
                                }
                            }
                        }
                        esc_was_pressed = esc_down;

                        let combo = {
                            hotkey_for_thread
                                .lock()
                                .ok()
                                .and_then(|g| g.clone())
                        };
                        if let Some(ref c) = combo {
                            let down = win_native::is_hotkey_pressed(c);
                            if down && !was_pressed {
                                if let Some(tb_win) = app_handle.get_webview_window("realtime-toolbar") {
                                    let _ = tb_win.emit("realtime-hotkey", c.clone());
                                }
                                if let Some(main_win) = app_handle.get_webview_window("main") {
                                    let _ = main_win.emit("realtime-hotkey", c.clone());
                                }
                            }
                            was_pressed = down;
                        } else {
                            was_pressed = false;
                        }
                    }
                });
            }
            Ok(())
        })
        .plugin(tauri_plugin_opener::init())
        .invoke_handler(tauri::generate_handler![
            get_primary_monitor_metrics,
            list_desktop_windows,
            open_overlay,
            close_overlay,
            show_main_window,
            submit_region,
            open_live_overlay,
            update_live_overlay,
            close_live_overlay,
            start_floating_realtime,
            stop_floating_realtime,
            get_live_overlay_region,
            set_live_overlay_clickthrough,
            set_live_overlay_visible,
            set_realtime_hotkey
        ])
        .build(tauri::generate_context!())
        .expect("error while building tauri application");

    app.run(|_app_handle, _event| {});
}
