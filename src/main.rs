#![cfg_attr(
    all(target_os = "windows", not(debug_assertions)),
    windows_subsystem = "windows"
)]

use anyhow::{Result, ensure};
use eframe::egui::{self, Color32, RichText, Vec2};
use image::{Rgb, RgbImage};
use real_or_ai::{
    imaging,
    model::{Detector, Scores},
    package,
};
use std::{
    path::PathBuf,
    sync::mpsc::{self, Receiver, Sender},
    time::Instant,
};

const BG: Color32 = Color32::from_rgb(15, 20, 29);
const PANEL: Color32 = Color32::from_rgb(23, 30, 43);
const MUTED: Color32 = Color32::from_rgb(156, 170, 192);
const ACCENT: Color32 = Color32::from_rgb(100, 177, 251);
const GREEN: Color32 = Color32::from_rgb(76, 205, 159);
const ORANGE: Color32 = Color32::from_rgb(255, 164, 104);

struct Preview {
    name: String,
    meta: String,
    image: egui::ColorImage,
}
enum Event {
    Preview(Preview),
    Status(&'static str),
    Done(Scores, f64),
    Error(String),
}

struct Analyzer {
    tx: Sender<PathBuf>,
    rx: Receiver<Event>,
    busy: bool,
    status: String,
    picture: Option<egui::TextureHandle>,
    name: String,
    meta: String,
    scores: Option<(Scores, f64)>,
    error: Option<String>,
    license: bool,
}
impl Analyzer {
    fn new(cc: &eframe::CreationContext<'_>, model_path: Option<PathBuf>) -> Self {
        let ctx = cc.egui_ctx.clone();
        let mut visuals = egui::Visuals::dark();
        visuals.panel_fill = BG;
        visuals.window_fill = PANEL;
        visuals.widgets.inactive.bg_fill = Color32::from_rgb(35, 46, 65);
        visuals.widgets.hovered.bg_fill = Color32::from_rgb(43, 62, 85);
        visuals.selection.bg_fill = Color32::from_rgb(40, 89, 143);
        ctx.set_visuals(visuals);
        let mut style = (*ctx.style()).clone();
        style.spacing.item_spacing = Vec2::new(12.0, 10.0);
        style.spacing.button_padding = Vec2::new(18.0, 10.0);
        ctx.set_style(style);
        let (tx, requests) = mpsc::channel::<PathBuf>();
        let (events, rx) = mpsc::channel::<Event>();
        std::thread::spawn(move || {
            let _ = rayon::ThreadPoolBuilder::new()
                .num_threads(
                    std::thread::available_parallelism()
                        .map(|n| n.get())
                        .unwrap_or(4)
                        .min(8),
                )
                .build_global();
            let send = |event| {
                let _ = events.send(event);
                ctx.request_repaint();
            };
            let mut detector = None;
            while let Ok(path) = requests.recv() {
                let analysis = (|| -> Result<(Scores, f64)> {
                    send(Event::Status("Чтение изображения…"));
                    let loaded = imaging::load(&path)?;
                    let thumb = image::DynamicImage::ImageRgb8(loaded.rgb.clone())
                        .thumbnail(800, 600)
                        .into_rgb8();
                    send(Event::Preview(Preview {
                        name: loaded.name,
                        meta: format!(
                            "{} · {} × {} · {:.2} МиБ",
                            loaded.format,
                            loaded.width,
                            loaded.height,
                            loaded.bytes as f64 / 1048576.
                        ),
                        image: egui::ColorImage::from_rgb(
                            [thumb.width() as usize, thumb.height() as usize],
                            thumb.as_raw(),
                        ),
                    }));
                    if detector.is_none() {
                        send(Event::Status("Загрузка модели…"));
                        detector = Some(Detector::load(model_path.as_deref())?);
                    }
                    send(Event::Status("Анализ изображения…"));
                    let start = Instant::now();
                    let scores = detector.as_ref().unwrap().predict(&loaded.rgb)?;
                    Ok((scores, start.elapsed().as_secs_f64()))
                })();
                match analysis {
                    Ok((scores, seconds)) => send(Event::Done(scores, seconds)),
                    Err(err) => send(Event::Error(format!("{err:#}"))),
                }
            }
        });
        Self {
            tx,
            rx,
            busy: false,
            status: String::new(),
            picture: None,
            name: String::new(),
            meta: String::new(),
            scores: None,
            error: None,
            license: false,
        }
    }
    fn start(&mut self, path: PathBuf) {
        if self.busy {
            return;
        }
        self.picture = None;
        self.name.clear();
        self.meta.clear();
        self.scores = None;
        self.error = None;
        self.status = "Подготовка…".into();
        self.busy = true;
        if self.tx.send(path).is_err() {
            self.busy = false;
            self.error = Some("Рабочий поток остановился. Перезапустите программу.".into());
        }
    }
}
fn panel(ui: &mut egui::Ui, content: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::new()
        .fill(PANEL)
        .corner_radius(14)
        .inner_margin(20)
        .show(ui, content);
}
fn meter(ui: &mut egui::Ui, label: &str, value: f32, color: Color32) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(label).size(15.0));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(
                RichText::new(format!("{:.1}%", value * 100.0))
                    .strong()
                    .color(color)
                    .size(16.0),
            );
        });
    });
    let (rect, _) =
        ui.allocate_exact_size(Vec2::new(ui.available_width(), 9.0), egui::Sense::hover());
    ui.painter()
        .rect_filled(rect, 5, Color32::from_rgb(38, 48, 65));
    if value > 0.0 {
        let mut filled = rect;
        filled.max.x = rect.min.x + rect.width() * value.clamp(0.0, 1.0);
        ui.painter().rect_filled(filled, 5, color);
    }
}
impl eframe::App for Analyzer {
    fn update(&mut self, ctx: &egui::Context, _: &mut eframe::Frame) {
        while let Ok(event) = self.rx.try_recv() {
            match event {
                Event::Preview(p) => {
                    self.picture = Some(ctx.load_texture(
                        "image-preview",
                        p.image,
                        egui::TextureOptions::LINEAR,
                    ));
                    self.name = p.name;
                    self.meta = p.meta;
                }
                Event::Status(s) => self.status = s.into(),
                Event::Done(score, seconds) => {
                    self.scores = Some((score, seconds));
                    self.busy = false;
                    self.status.clear();
                }
                Event::Error(err) => {
                    self.error = Some(err);
                    self.busy = false;
                    self.status.clear();
                }
            }
        }
        let dropped = ctx.input(|i| i.raw.dropped_files.iter().find_map(|f| f.path.clone()));
        if let Some(path) = dropped {
            self.start(path);
        }

        egui::CentralPanel::default().show(ctx, |ui| {
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                ui.add_space(12.);
                ui.horizontal(|ui| {
                    ui.vertical(|ui| {
                        ui.label(RichText::new("REAL / AI").color(ACCENT).size(30.).strong());
                        ui.label(RichText::new("Анализ происхождения изображения").color(MUTED).size(15.));
                    });
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(RichText::new("●  Офлайн").color(GREEN).size(14.));
                    });
                });
                ui.add_space(10.);
                ui.horizontal(|ui| {
                    let button = egui::Button::new(RichText::new("Выбрать изображение").strong().color(BG).size(16.)).fill(ACCENT);
                    if ui.add_enabled(!self.busy, button).clicked() {
                        if let Some(path) = rfd::FileDialog::new()
                            .add_filter("Изображения", &["png", "jpg", "jpeg", "webp"])
                            .pick_file() { self.start(path); }
                    }
                    ui.label(RichText::new("или перетащите файл в окно").color(MUTED));
                });
                ui.label(RichText::new("JPEG, PNG, WebP · до 20 МиБ · до 40 Мп").size(12.).color(MUTED));
                ui.add_space(6.);
                let preview = |ui: &mut egui::Ui| {
                    panel(ui, |ui| {
                        ui.set_min_width(ui.available_width());
                        ui.label(RichText::new("Изображение").strong().size(17.));
                        ui.add_space(5.);
                        if let Some(tex) = &self.picture {
                            let available = Vec2::new(ui.available_width(), 320.);
                            let scale = (available.x / tex.size_vec2().x).min(available.y / tex.size_vec2().y).min(1.0);
                            ui.vertical_centered(|ui| { ui.add(egui::Image::new(tex).fit_to_exact_size(tex.size_vec2() * scale)); });
                            ui.label(RichText::new(&self.name).strong());
                            ui.label(RichText::new(&self.meta).color(MUTED).size(12.));
                        } else {
                            let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 245.), egui::Sense::hover());
                            ui.painter().rect_filled(rect, 8, Color32::from_rgb(18, 24, 35));
                            ui.painter().text(rect.center(), egui::Align2::CENTER_CENTER,
                                "Перетащите изображение\nили выберите файл выше", egui::FontId::proportional(15.), MUTED);
                        }
                    });
                };
                let result = |ui: &mut egui::Ui| {
                    panel(ui, |ui| {
                        ui.set_min_width(ui.available_width());
                        ui.label(RichText::new("Результат анализа").strong().size(17.));
                        ui.add_space(10.);
                        if self.busy {
                            ui.horizontal(|ui| { ui.spinner(); ui.label(&self.status); });
                        } else if let Some(error) = &self.error {
                            ui.label(RichText::new("Не удалось выполнить анализ").color(ORANGE).strong());
                            ui.label(error);
                        } else if let Some((score, seconds)) = self.scores {
                            let (verdict, kind) = score.verdict();
                            let color = match kind {"ai" => ORANGE, "real" => GREEN, _ => MUTED};
                            ui.label(RichText::new(verdict).strong().color(color).size(24.));
                            ui.add_space(12.);
                            meter(ui, "ИИ / синтетическое", score.ai, ORANGE);
                            ui.add_space(8.);
                            meter(ui, "Реальное фото", score.real, GREEN);
                            ui.add_space(12.);
                            ui.label(RichText::new(format!("Время вычисления: {:.2} с", seconds)).color(MUTED).size(12.));
                        } else {
                            ui.label(RichText::new("Выберите изображение, чтобы получить оценку модели.").color(MUTED));
                        }
                        ui.add_space(12.);
                        ui.separator();
                        ui.label(RichText::new("Оценка модели, а не доказательство происхождения. Возможны ошибки; проценты не являются подтверждёнными вероятностями.").color(MUTED).size(12.));
                    });
                };
                if ui.available_width() >= 710. {
                    ui.columns(2, |cols| { preview(&mut cols[0]); result(&mut cols[1]); });
                } else {
                    preview(ui); result(ui);
                }
                ui.add_space(12.);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("ViT-Base/16 · обработка на вашем компьютере").color(MUTED).size(12.));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.link("Лицензия модели").clicked() { self.license = true; }
                        ui.label(RichText::new("v0.3.0").color(MUTED).size(12.));
                    });
                });
            });
        });
        if self.license {
            egui::Window::new("Лицензия модели")
                .open(&mut self.license)
                .default_size([560., 440.])
                .show(ctx, |ui| {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        ui.label(include_str!("../MODEL_NOTICE.md"));
                        ui.separator();
                        ui.label(include_str!("../LICENSE-MODEL.txt"));
                    });
                });
        }
    }
}

fn self_test(model_path: Option<&std::path::Path>) -> Result<String> {
    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .min(8),
        )
        .build_global();
    if model_path.is_none() {
        let bytes = package::map_file(&std::env::current_exe()?)?;
        ensure!(
            package::sha256(package::embedded_model(&bytes)?) == package::SHA256,
            "Embedded weights digest mismatch"
        );
    }
    let start = Instant::now();
    let detector = Detector::load(model_path)?;
    let mut report = format!("Loaded model in {:.3}s\n", start.elapsed().as_secs_f64());
    let fixtures = [
        (
            "gray",
            RgbImage::from_pixel(224, 224, Rgb([128, 128, 128])),
            0.9544622f32,
        ),
        (
            "pattern",
            RgbImage::from_fn(224, 224, |x, y| {
                Rgb([
                    ((x * 3 + y * 5) % 256) as u8,
                    ((x * 7 + y * 2) % 256) as u8,
                    ((x + y * 11) % 256) as u8,
                ])
            }),
            0.9779861f32,
        ),
    ];
    for (name, image, expected) in fixtures {
        let start = Instant::now();
        let scores = detector.predict(&image)?;
        report.push_str(&format!(
            "{name}: AI={:.8}, real={:.8}, reference={expected:.8}, elapsed={:.3}s\n",
            scores.ai,
            scores.real,
            start.elapsed().as_secs_f64()
        ));
        ensure!(
            (scores.ai - expected).abs() < 0.002,
            "Reference mismatch: {report}"
        );
    }
    report.push_str("PASS: numerical parity with pinned PyTorch reference fixtures\n");
    Ok(report)
}

fn main() -> eframe::Result<()> {
    let mut args = std::env::args_os().skip(1);
    let mut model_path = std::env::var_os("REALAI_MODEL").map(PathBuf::from);
    let mut report_path = None;
    while let Some(arg) = args.next() {
        if arg == "--model" {
            model_path = args.next().map(PathBuf::from);
        } else if arg == "--self-test" {
            report_path = args.next().map(PathBuf::from);
        }
    }
    if let Some(path) = report_path {
        let (status, report) = match self_test(model_path.as_deref()) {
            Ok(report) => (0, report),
            Err(err) => (1, format!("FAIL: {err:#}\n")),
        };
        println!("{report}");
        if std::fs::write(path, report).is_err() {
            std::process::exit(2);
        }
        std::process::exit(status);
    }
    eframe::run_native(
        "Real or AI",
        eframe::NativeOptions {
            viewport: egui::ViewportBuilder::default()
                .with_inner_size([950., 680.])
                .with_min_inner_size([430., 460.]),
            ..Default::default()
        },
        Box::new(move |cc| Ok(Box::new(Analyzer::new(cc, model_path)))),
    )
}
