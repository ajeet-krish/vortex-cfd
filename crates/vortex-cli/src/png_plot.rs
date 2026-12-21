//! Zero-dependency RGB PNG encoder and 2D line plotter for simulation reports.

pub fn encode_png_rgb(width: u32, height: u32, rgb: &[u8]) -> Vec<u8> {
    assert_eq!(rgb.len(), (width as usize) * (height as usize) * 3);
    let mut out = Vec::with_capacity(rgb.len() + 128);
    // PNG signature
    out.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);

    // IHDR
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.push(8); // bit depth
    ihdr.push(2); // color type: RGB
    ihdr.push(0); // compression
    ihdr.push(0); // filter
    ihdr.push(0); // interlace
    write_chunk(&mut out, b"IHDR", &ihdr);

    // Raw scanlines with filter byte 0 per row
    let row_stride = (width as usize) * 3;
    let mut raw = Vec::with_capacity((row_stride + 1) * (height as usize));
    for y in 0..(height as usize) {
        raw.push(0);
        raw.extend_from_slice(&rgb[y * row_stride..(y + 1) * row_stride]);
    }
    let zlib = zlib_stored(&raw);
    write_chunk(&mut out, b"IDAT", &zlib);
    write_chunk(&mut out, b"IEND", &[]);
    out
}

fn write_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let mut crc_input = Vec::with_capacity(4 + data.len());
    crc_input.extend_from_slice(kind);
    crc_input.extend_from_slice(data);
    out.extend_from_slice(&crc32(&crc_input).to_be_bytes());
}

fn zlib_stored(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len() + 64);
    out.push(0x78);
    out.push(0x01);
    let mut offset = 0usize;
    while offset < raw.len() {
        let chunk_len = (raw.len() - offset).min(65535);
        let is_last = offset + chunk_len == raw.len();
        out.push(if is_last { 0x01 } else { 0x00 });
        let len_u16 = chunk_len as u16;
        let nlen_u16 = !len_u16;
        out.extend_from_slice(&len_u16.to_le_bytes());
        out.extend_from_slice(&nlen_u16.to_le_bytes());
        out.extend_from_slice(&raw[offset..offset + chunk_len]);
        offset += chunk_len;
    }
    if raw.is_empty() {
        out.push(0x01);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0xFFFFu16.to_le_bytes());
    }
    out.extend_from_slice(&adler32(raw).to_be_bytes());
    out
}

fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let mut a = 1u32;
    let mut b = 0u32;
    for &byte in data {
        a = (a + byte as u32) % MOD;
        b = (b + a) % MOD;
    }
    (b << 16) | a
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= byte as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

pub fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

pub type LineSeries<'a> = (&'a str, Vec<(f64, f64)>, [u8; 3]);

pub fn render_line_plot_png(series: &[LineSeries<'_>], log_y: bool) -> Vec<u8> {
    let w = 640u32;
    let h = 280u32;
    let pad = 36i32;
    let mut buf = vec![255u8; (w as usize) * (h as usize) * 3];

    let set_px = |buf: &mut [u8], x: i32, y: i32, color: [u8; 3]| {
        if x >= 0 && y >= 0 && x < w as i32 && y < h as i32 {
            let idx = ((y as usize) * (w as usize) + (x as usize)) * 3;
            buf[idx] = color[0];
            buf[idx + 1] = color[1];
            buf[idx + 2] = color[2];
        }
    };

    let draw_line =
        |buf: &mut [u8], x0: i32, y0: i32, x1: i32, y1: i32, color: [u8; 3], thick: i32| {
            let dx = (x1 - x0).abs();
            let dy = -(y1 - y0).abs();
            let sx = if x0 < x1 { 1 } else { -1 };
            let sy = if y0 < y1 { 1 } else { -1 };
            let mut err = dx + dy;
            let mut cx = x0;
            let mut cy = y0;
            loop {
                for ox in -thick..=thick {
                    for oy in -thick..=thick {
                        set_px(buf, cx + ox, cy + oy, color);
                    }
                }
                if cx == x1 && cy == y1 {
                    break;
                }
                let e2 = 2 * err;
                if e2 >= dy {
                    err += dy;
                    cx += sx;
                }
                if e2 <= dx {
                    err += dx;
                    cy += sy;
                }
            }
        };

    // Subtle grid and border
    let grid_col = [235, 238, 242];
    let axis_col = [100, 110, 120];
    for step in 1..5 {
        let gx = pad + ((w as i32 - 2 * pad) * step) / 5;
        let gy = pad + ((h as i32 - 2 * pad) * step) / 5;
        draw_line(&mut buf, gx, pad, gx, h as i32 - pad, grid_col, 0);
        draw_line(&mut buf, pad, gy, w as i32 - pad, gy, grid_col, 0);
    }
    draw_line(&mut buf, pad, pad, pad, h as i32 - pad, axis_col, 0);
    draw_line(
        &mut buf,
        pad,
        h as i32 - pad,
        w as i32 - pad,
        h as i32 - pad,
        axis_col,
        0,
    );

    let mut xmin = f64::INFINITY;
    let mut xmax = f64::NEG_INFINITY;
    let mut ymin = f64::INFINITY;
    let mut ymax = f64::NEG_INFINITY;
    for (_, pts, _) in series {
        for &(x, y) in pts {
            let yv = if log_y { y.max(1e-12).log10() } else { y };
            if x.is_finite() && yv.is_finite() {
                xmin = xmin.min(x);
                xmax = xmax.max(x);
                ymin = ymin.min(yv);
                ymax = ymax.max(yv);
            }
        }
    }
    if !xmin.is_finite() {
        return encode_png_rgb(w, h, &buf);
    }
    if (xmax - xmin).abs() < 1e-12 {
        xmax = xmin + 1.0;
    }
    if (ymax - ymin).abs() < 1e-12 {
        ymax = ymin + 1.0;
    }

    let plot_w = (w as i32 - 2 * pad) as f64;
    let plot_h = (h as i32 - 2 * pad) as f64;
    for (_, pts, color) in series {
        let mut prev: Option<(i32, i32)> = None;
        for &(x, y) in pts {
            let yv = if log_y { y.max(1e-12).log10() } else { y };
            if !x.is_finite() || !yv.is_finite() {
                continue;
            }
            let px = pad + (((x - xmin) / (xmax - xmin)) * plot_w).round() as i32;
            let py = (h as i32 - pad) - (((yv - ymin) / (ymax - ymin)) * plot_h).round() as i32;
            if let Some((x0, y0)) = prev {
                draw_line(&mut buf, x0, y0, px, py, *color, 1);
            }
            prev = Some((px, py));
        }
    }

    encode_png_rgb(w, h, &buf)
}
