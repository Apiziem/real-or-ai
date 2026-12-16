use anyhow::{Context, Result, bail, ensure};
use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader, Limits, Rgb, RgbImage};
use std::fs::File;
use std::io::{Cursor, Read};
use std::path::Path;

const MAX_BYTES: u64 = 20 * 1024 * 1024;
const MAX_PIXELS: u64 = 40_000_000;

pub struct LoadedImage {
    pub rgb: RgbImage,
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub bytes: u64,
    pub format: &'static str,
}

fn is_animated(bytes: &[u8], format: ImageFormat) -> bool {
    // Parse only container chunk headers (not compressed image bytes).
    if format == ImageFormat::Png {
        let mut i = 8usize;
        while i + 12 <= bytes.len() {
            let len = u32::from_be_bytes(bytes[i..i + 4].try_into().unwrap()) as usize;
            if &bytes[i + 4..i + 8] == b"acTL" {
                return true;
            }
            let Some(next) = i.checked_add(12).and_then(|v| v.checked_add(len)) else {
                break;
            };
            i = next;
        }
    } else if format == ImageFormat::WebP {
        let mut i = 12usize;
        while i + 8 <= bytes.len() {
            let len = u32::from_le_bytes(bytes[i + 4..i + 8].try_into().unwrap()) as usize;
            if &bytes[i..i + 4] == b"ANIM" {
                return true;
            }
            let Some(next) = i
                .checked_add(8)
                .and_then(|v| v.checked_add(len))
                .and_then(|v| v.checked_add(len % 2))
            else {
                break;
            };
            i = next;
        }
    }
    false
}

pub fn load(path: &Path) -> Result<LoadedImage> {
    let mut bytes = Vec::new();
    File::open(path)
        .context("Не удалось открыть файл")?
        .take(MAX_BYTES + 1)
        .read_to_end(&mut bytes)?;
    ensure!(!bytes.is_empty(), "Файл пуст");
    ensure!(bytes.len() as u64 <= MAX_BYTES, "Файл больше 20 МиБ");
    let reader = ImageReader::new(Cursor::new(&bytes)).with_guessed_format()?;
    let format = reader
        .format()
        .context("Не удалось распознать формат изображения")?;
    let format_name = match format {
        ImageFormat::Jpeg => "JPEG",
        ImageFormat::Png => "PNG",
        ImageFormat::WebP => "WEBP",
        _ => bail!("Поддерживаются только JPEG, PNG и WebP"),
    };
    ensure!(
        !is_animated(&bytes, format),
        "Анимированные изображения не поддерживаются"
    );
    let mut decoder = reader
        .into_decoder()
        .context("Не удалось декодировать изображение")?;
    let (w, h) = decoder.dimensions();
    ensure!(
        w > 0 && h > 0 && u64::from(w) * u64::from(h) <= MAX_PIXELS,
        "Разрешение больше 40 Мп"
    );
    let mut limits = Limits::default();
    limits.max_image_width = Some(40_000_000);
    limits.max_image_height = Some(40_000_000);
    limits.max_alloc = Some(256 * 1024 * 1024);
    decoder.set_limits(limits)?;
    let orientation = decoder
        .orientation()
        .unwrap_or(image::metadata::Orientation::NoTransforms);
    let mut decoded = DynamicImage::from_decoder(decoder)?;
    decoded.apply_orientation(orientation);
    let rgb = if decoded.color().has_alpha() {
        let rgba = decoded.into_rgba8();
        RgbImage::from_fn(rgba.width(), rgba.height(), |x, y| {
            let p = rgba.get_pixel(x, y);
            let a = u32::from(p[3]);
            Rgb(std::array::from_fn(|c| {
                ((u32::from(p[c]) * a + 128 * (255 - a) + 127) / 255) as u8
            }))
        })
    } else {
        decoded.into_rgb8()
    };
    Ok(LoadedImage {
        width: rgb.width(),
        height: rgb.height(),
        rgb,
        name: path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .chars()
            .take(200)
            .collect(),
        bytes: bytes.len() as u64,
        format: format_name,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn png_decode_and_invalid_file() {
        let path = std::env::temp_dir().join(format!("realai-test-{}.png", std::process::id()));
        image::RgbaImage::from_pixel(8, 6, image::Rgba([255, 0, 0, 0]))
            .save(&path)
            .unwrap();
        let image = load(&path).unwrap();
        assert_eq!((image.width, image.height), (8, 6));
        assert_eq!(image.rgb.get_pixel(0, 0).0, [128, 128, 128]);
        std::fs::write(&path, b"not an image").unwrap();
        assert!(load(&path).is_err());
        std::fs::remove_file(path).unwrap();
    }
}
