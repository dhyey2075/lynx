use reverse_geocoder::ReverseGeocoder;
use std::io::Cursor;
use std::path::Path;
use std::sync::OnceLock;

static GEOCODER: OnceLock<ReverseGeocoder> = OnceLock::new();

fn geocoder() -> &'static ReverseGeocoder {
    GEOCODER.get_or_init(ReverseGeocoder::new)
}

#[derive(Debug, Clone, Default)]
pub struct ImageMetadata {
    /// ISO-like local timestamp string: "YYYY-MM-DD HH:MM:SS"
    pub taken_at: Option<String>,
    /// Unix timestamp (seconds, naive calendar) for fast indexed range filtering.
    pub taken_ts: Option<i64>,
    pub lat: Option<f64>,
    pub lon: Option<f64>,
    /// Offline reverse-geocoded place string, e.g. "Jaipur, Rajasthan, India"
    pub location_name: Option<String>,
    pub camera_make: Option<String>,
    pub camera_model: Option<String>,
    pub width: Option<u32>,
    pub height: Option<u32>,
}

pub fn extract_metadata_from_path(path: &Path) -> ImageMetadata {
    let Ok(file) = std::fs::File::open(path) else {
        return ImageMetadata::default();
    };
    let mut reader = std::io::BufReader::new(file);
    let mut meta = match exif::Reader::new().read_from_container(&mut reader) {
        Ok(exif_data) => parse_exif(&exif_data),
        Err(_) => ImageMetadata::default(),
    };
    if (meta.width.is_none() || meta.height.is_none())
        && let Ok((w, h)) = image::image_dimensions(path)
    {
        meta.width = Some(w);
        meta.height = Some(h);
    }
    meta
}

pub fn extract_metadata_from_bytes(
    bytes: &[u8],
    width: Option<u32>,
    height: Option<u32>,
) -> ImageMetadata {
    let mut cursor = Cursor::new(bytes);
    let mut meta = match exif::Reader::new().read_from_container(&mut cursor) {
        Ok(exif_data) => parse_exif(&exif_data),
        Err(_) => ImageMetadata::default(),
    };
    if meta.width.is_none() {
        meta.width = width;
    }
    if meta.height.is_none() {
        meta.height = height;
    }
    meta
}

fn parse_exif(exif_data: &exif::Exif) -> ImageMetadata {
    let mut meta = ImageMetadata::default();

    // Date taken: prefer DateTimeOriginal, then DateTimeDigitized, then DateTime.
    for tag in [
        exif::Tag::DateTimeOriginal,
        exif::Tag::DateTimeDigitized,
        exif::Tag::DateTime,
    ] {
        if let Some(field) = exif_data.get_field(tag, exif::In::PRIMARY) {
            let raw = field.display_value().to_string();
            if let Some((iso, ts)) = normalize_exif_datetime(&raw) {
                meta.taken_at = Some(iso);
                meta.taken_ts = Some(ts);
                break;
            }
        }
    }

    // GPS coordinates + offline reverse geocoding.
    let lat = parse_gps_coord(exif_data, exif::Tag::GPSLatitude, exif::Tag::GPSLatitudeRef);
    let lon = parse_gps_coord(
        exif_data,
        exif::Tag::GPSLongitude,
        exif::Tag::GPSLongitudeRef,
    );
    if let (Some(lat_v), Some(lon_v)) = (lat, lon)
        && lat_v.is_finite()
        && lon_v.is_finite()
        && (-90.0..=90.0).contains(&lat_v)
        && (-180.0..=180.0).contains(&lon_v)
        && !(lat_v.abs() < 1e-6 && lon_v.abs() < 1e-6)
    {
        meta.lat = Some(lat_v);
        meta.lon = Some(lon_v);
        meta.location_name = Some(reverse_geocode(lat_v, lon_v));
    }

    // Camera make / model (read first non-empty ASCII element to avoid trailing `", ""` padding).
    if let Some(field) = exif_data.get_field(exif::Tag::Make, exif::In::PRIMARY) {
        let s = read_exif_text(field);
        if !s.is_empty() {
            meta.camera_make = Some(s);
        }
    }
    if let Some(field) = exif_data.get_field(exif::Tag::Model, exif::In::PRIMARY) {
        let s = read_exif_text(field);
        if !s.is_empty() {
            meta.camera_model = Some(s);
        }
    }

    // Dimensions from EXIF (when available).
    if let Some(w) = exif_data
        .get_field(exif::Tag::PixelXDimension, exif::In::PRIMARY)
        .and_then(|f| f.value.get_uint(0))
    {
        meta.width = Some(w);
    }
    if let Some(h) = exif_data
        .get_field(exif::Tag::PixelYDimension, exif::In::PRIMARY)
        .and_then(|f| f.value.get_uint(0))
    {
        meta.height = Some(h);
    }

    meta
}

fn read_exif_text(field: &exif::Field) -> String {
    if let exif::Value::Ascii(ref vec) = field.value {
        for bytes in vec {
            let s = String::from_utf8_lossy(bytes);
            let cleaned = clean_exif_str(&s);
            if !cleaned.is_empty() {
                return cleaned;
            }
        }
        return String::new();
    }
    clean_exif_str(&field.display_value().to_string())
}

fn clean_exif_str(raw: &str) -> String {
    raw.trim()
        .trim_matches('"')
        .trim_matches('\0')
        .trim()
        .to_string()
}

fn parse_gps_coord(
    exif_data: &exif::Exif,
    coord_tag: exif::Tag,
    ref_tag: exif::Tag,
) -> Option<f64> {
    let field = exif_data.get_field(coord_tag, exif::In::PRIMARY)?;
    let rationals = match &field.value {
        exif::Value::Rational(v) if v.len() >= 3 => v,
        _ => return None,
    };
    let deg = rationals[0].to_f64();
    let min = rationals[1].to_f64();
    let sec = rationals[2].to_f64();
    if !(deg.is_finite() && min.is_finite() && sec.is_finite()) {
        return None;
    }
    let mut val = deg + min / 60.0 + sec / 3600.0;
    if let Some(ref_field) = exif_data.get_field(ref_tag, exif::In::PRIMARY) {
        let ref_str = clean_exif_str(&ref_field.display_value().to_string()).to_ascii_uppercase();
        if ref_str.starts_with('S') || ref_str.starts_with('W') {
            val = -val;
        }
    }
    Some(val)
}

fn reverse_geocode(lat: f64, lon: f64) -> String {
    let res = geocoder().search((lat, lon));
    let r = res.record;
    let mut parts: Vec<String> = Vec::new();
    if !r.name.is_empty() {
        parts.push(r.name.clone());
    }
    if !r.admin1.is_empty() && !r.admin1.eq_ignore_ascii_case(&r.name) {
        parts.push(r.admin1.clone());
    }
    if !r.cc.is_empty() {
        parts.push(country_name(&r.cc).to_string());
    }
    parts.join(", ")
}

fn country_name(cc: &str) -> &str {
    match cc {
        "IN" => "India",
        "US" => "United States",
        "GB" => "United Kingdom",
        "CA" => "Canada",
        "AU" => "Australia",
        "NZ" => "New Zealand",
        "FR" => "France",
        "DE" => "Germany",
        "IT" => "Italy",
        "ES" => "Spain",
        "PT" => "Portugal",
        "NL" => "Netherlands",
        "BE" => "Belgium",
        "CH" => "Switzerland",
        "AT" => "Austria",
        "SE" => "Sweden",
        "NO" => "Norway",
        "DK" => "Denmark",
        "FI" => "Finland",
        "IE" => "Ireland",
        "GR" => "Greece",
        "PL" => "Poland",
        "CZ" => "Czechia",
        "TR" => "Turkey",
        "RU" => "Russia",
        "AE" => "United Arab Emirates",
        "SG" => "Singapore",
        "MY" => "Malaysia",
        "TH" => "Thailand",
        "VN" => "Vietnam",
        "ID" => "Indonesia",
        "PH" => "Philippines",
        "JP" => "Japan",
        "KR" => "South Korea",
        "CN" => "China",
        "HK" => "Hong Kong",
        "TW" => "Taiwan",
        "NP" => "Nepal",
        "LK" => "Sri Lanka",
        "BT" => "Bhutan",
        "MV" => "Maldives",
        "MX" => "Mexico",
        "BR" => "Brazil",
        "AR" => "Argentina",
        "ZA" => "South Africa",
        "EG" => "Egypt",
        "IS" => "Iceland",
        other => other,
    }
}

/// Parse EXIF datetime like `"2023-02-18 10:26:30"` or `"2023:02:18 10:26:30"`.
fn normalize_exif_datetime(raw: &str) -> Option<(String, i64)> {
    let s = clean_exif_str(raw);
    let mut split = s.split_whitespace();
    let date_part = split.next()?;
    let time_part = split.next().unwrap_or("00:00:00");

    let date_norm = date_part.replace(':', "-");
    let mut d_iter = date_norm.split('-');
    let year: i64 = d_iter.next()?.parse().ok()?;
    let month: u32 = d_iter.next()?.parse().ok()?;
    let day: u32 = d_iter.next()?.parse().ok()?;
    if !(1900..=2100).contains(&year) || !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }

    let mut t_iter = time_part.split(':');
    let hour: i64 = t_iter.next().and_then(|v| v.parse().ok()).unwrap_or(0).clamp(0, 23);
    let min: i64 = t_iter.next().and_then(|v| v.parse().ok()).unwrap_or(0).clamp(0, 59);
    let sec: i64 = t_iter.next().and_then(|v| v.parse().ok()).unwrap_or(0).clamp(0, 59);

    let iso = format!("{year:04}-{month:02}-{day:02} {hour:02}:{min:02}:{sec:02}");
    let days = days_from_civil(year, month, day);
    let ts = days * 86_400 + hour * 3_600 + min * 60 + sec;
    Some((iso, ts))
}

/// Parse ISO date string `"YYYY-MM-DD"` (or `"YYYY-MM"` / `"YYYY"`) to Unix seconds.
pub fn parse_date_filter_to_ts(date_str: &str, end_of_range: bool) -> Option<i64> {
    let trimmed = date_str.trim();
    if trimmed.is_empty() {
        return None;
    }
    let parts: Vec<&str> = trimmed.split('-').collect();
    let year: i64 = parts.first()?.parse().ok()?;
    if !(1900..=2100).contains(&year) {
        return None;
    }
    let month: u32 = parts
        .get(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(if end_of_range { 12 } else { 1 })
        .clamp(1, 12);
    let max_day = days_in_month(year, month);
    let day: u32 = parts
        .get(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(if end_of_range { max_day } else { 1 })
        .clamp(1, max_day);

    let days = days_from_civil(year, month, day);
    let secs_of_day = if end_of_range { 86_399 } else { 0 };
    Some(days * 86_400 + secs_of_day)
}

fn is_leap(y: i64) -> bool {
    (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0)
}

fn days_in_month(y: i64, m: u32) -> u32 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap(y) {
                29
            } else {
                28
            }
        }
        _ => 30,
    }
}

/// Howard Hinnant's civil-to-days algorithm (days since 1970-01-01).
fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let m = month as u64;
    let d = day as u64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe as i64 - 719_468
}

/// Format today's UTC date as `YYYY-MM-DD` (for grounding relative LLM date filters).
pub fn today_iso_date() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let z = secs.div_euclid(86_400) + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    format!("{year:04}-{m:02}-{d:02}")
}
