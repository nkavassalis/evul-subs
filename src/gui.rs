use crate::pipeline::{Event, Settings, Worker, pick_device};
use crate::translate::list_models;
use eframe::egui;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};

const VIDEO_EXTS: &[&str] = &[
    "mp4", "mkv", "avi", "mov", "webm", "m4v", "ts", "m2ts", "flv", "wmv", "mpg", "mpeg", "mp3",
    "m4a", "aac", "wav", "flac", "ogg", "opus",
];

enum Status {
    Queued,
    Running,
    Done(PathBuf),
    Failed(String),
    Cancelled,
}

struct Item {
    path: PathBuf,
    status: Status,
}

struct Job {
    index: usize,
    path: PathBuf,
    generation: u64,
}

enum Msg {
    Job(usize, Event),
    Skipped(usize),
    Device(String),
}

pub struct App {
    items: Vec<Item>,
    log: Vec<String>,
    stage: String,
    progress: f32,
    device: String,
    settings: Arc<Mutex<Settings>>,
    saved_settings: Settings,
    models: Vec<String>,
    models_rx: Option<Receiver<Result<Vec<String>, String>>>,
    jobs_tx: Sender<Job>,
    msgs_rx: Receiver<Msg>,
    cancel: Arc<AtomicBool>,
    generation: Arc<AtomicU64>,
}

fn settings_path() -> PathBuf {
    directories::ProjectDirs::from("", "", "kotoba-subs")
        .map(|d| d.config_dir().join("settings.json"))
        .unwrap_or_else(|| PathBuf::from("kotoba-subs-settings.json"))
}

pub fn load_settings() -> Settings {
    std::fs::read(settings_path())
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default()
}

fn save_settings(s: &Settings) {
    let p = settings_path();
    if let Some(dir) = p.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let _ = std::fs::write(p, serde_json::to_vec_pretty(s).unwrap_or_default());
}

/// egui's built-in fonts have no Japanese glyphs; borrow a system font for file names and logs.
fn install_cjk_font(ctx: &egui::Context) {
    const CANDIDATES: &[&str] = &[
        "C:\\Windows\\Fonts\\YuGothM.ttc",
        "C:\\Windows\\Fonts\\meiryo.ttc",
        "C:\\Windows\\Fonts\\msgothic.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    ];
    let Some(bytes) = CANDIDATES.iter().find_map(|p| std::fs::read(p).ok()) else {
        return;
    };
    let mut fonts = egui::FontDefinitions::default();
    fonts
        .font_data
        .insert("cjk".into(), Arc::new(egui::FontData::from_owned(bytes)));
    for family in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
        fonts.families.entry(family).or_default().push("cjk".into());
    }
    ctx.set_fonts(fonts);
}

impl App {
    pub fn new(cc: &eframe::CreationContext<'_>, initial: Vec<PathBuf>) -> Self {
        install_cjk_font(&cc.egui_ctx);
        let settings = load_settings();
        let (jobs_tx, jobs_rx) = channel::<Job>();
        let (msgs_tx, msgs_rx) = channel::<Msg>();
        let shared = Arc::new(Mutex::new(settings.clone()));
        let cancel = Arc::new(AtomicBool::new(false));
        let generation = Arc::new(AtomicU64::new(0));

        {
            let ctx = cc.egui_ctx.clone();
            let shared = shared.clone();
            let cancel = cancel.clone();
            let generation = generation.clone();
            std::thread::spawn(move || {
                let send = |m: Msg| {
                    let _ = msgs_tx.send(m);
                    ctx.request_repaint();
                };
                let (device, label) = pick_device();
                send(Msg::Device(label));
                let mut worker = Worker::new(device);
                while let Ok(job) = jobs_rx.recv() {
                    // Clear the flag first: a cancel that lands after this still stops the job.
                    cancel.store(false, Ordering::SeqCst);
                    if job.generation != generation.load(Ordering::SeqCst) {
                        send(Msg::Skipped(job.index));
                        continue;
                    }
                    let settings = shared.lock().unwrap().clone();
                    let i = job.index;
                    let result = worker.run(&job.path, &settings, &cancel, &mut |e| {
                        send(Msg::Job(i, e))
                    });
                    send(Msg::Job(
                        i,
                        match result {
                            Ok(p) => Event::Done(p),
                            Err(e) => Event::Failed(format!("{e:#}")),
                        },
                    ));
                }
            });
        }

        let mut app = Self {
            items: Vec::new(),
            log: Vec::new(),
            stage: String::new(),
            progress: 0.0,
            device: "detecting...".into(),
            saved_settings: settings,
            settings: shared,
            models: Vec::new(),
            models_rx: None,
            jobs_tx,
            msgs_rx,
            cancel,
            generation,
        };
        app.add_paths(initial);
        app
    }

    fn add_paths(&mut self, paths: Vec<PathBuf>) {
        for p in paths {
            if p.is_dir() {
                let mut files: Vec<PathBuf> = std::fs::read_dir(&p)
                    .into_iter()
                    .flatten()
                    .flatten()
                    .map(|e| e.path())
                    .filter(|f| is_media(f))
                    .collect();
                files.sort();
                files.into_iter().for_each(|f| self.enqueue(f));
            } else if p.is_file() {
                // Files dropped directly are taken as-is, including a .ja.srt to re-translate.
                self.enqueue(p);
            }
        }
    }

    fn enqueue(&mut self, path: PathBuf) {
        let index = self.items.len();
        let generation = self.generation.load(Ordering::SeqCst);
        self.items.push(Item { path: path.clone(), status: Status::Queued });
        let _ = self.jobs_tx.send(Job { index, path, generation });
    }

    fn cancel_all(&mut self) {
        self.generation.fetch_add(1, Ordering::SeqCst);
        self.cancel.store(true, Ordering::SeqCst);
        for item in &mut self.items {
            if matches!(item.status, Status::Queued) {
                item.status = Status::Cancelled;
            }
        }
    }

    fn busy(&self) -> bool {
        self.items
            .iter()
            .any(|i| matches!(i.status, Status::Queued | Status::Running))
    }

    fn name(&self, i: usize) -> String {
        file_name(&self.items[i].path)
    }

    fn handle_messages(&mut self) {
        while let Ok(msg) = self.msgs_rx.try_recv() {
            match msg {
                Msg::Device(d) => {
                    self.log.push(format!("Speech recognition will run on: {d}"));
                    self.device = d;
                }
                Msg::Skipped(i) => self.items[i].status = Status::Cancelled,
                Msg::Job(i, ev) => {
                    if matches!(self.items[i].status, Status::Queued) {
                        self.items[i].status = Status::Running;
                        self.log.push(format!("── {} ──", self.name(i)));
                    }
                    match ev {
                        Event::Log(l) => self.log.push(l),
                        Event::Progress(stage, f) => {
                            self.stage = stage;
                            self.progress = f;
                        }
                        Event::Done(p) => {
                            self.log.push(format!("Done: {}", p.display()));
                            self.items[i].status = Status::Done(p);
                            self.stage.clear();
                        }
                        Event::Failed(e) => {
                            self.log.push(format!("Failed: {e}"));
                            self.items[i].status = if e == "cancelled" {
                                Status::Cancelled
                            } else {
                                Status::Failed(e)
                            };
                            self.stage.clear();
                        }
                    }
                }
            }
        }

        if let Some(rx) = &self.models_rx
            && let Ok(r) = rx.try_recv()
        {
            match r {
                Ok(m) => {
                    self.log.push(format!("LLM server offers: {}", m.join(", ")));
                    let mut s = self.settings.lock().unwrap();
                    if s.llm.model.is_empty()
                        && let Some(first) = m.first()
                    {
                        s.llm.model = first.clone();
                    }
                    self.models = m;
                }
                Err(e) => self.log.push(format!("Couldn't list models: {e}")),
            }
            self.models_rx = None;
        }
    }

    fn fetch_models(&mut self, ctx: &egui::Context) {
        let (url, key) = {
            let s = self.settings.lock().unwrap();
            (s.llm.base_url.clone(), s.llm.api_key.clone())
        };
        let (tx, rx) = channel();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let _ = tx.send(list_models(&url, &key).map_err(|e| format!("{e:#}")));
            ctx.request_repaint();
        });
        self.models_rx = Some(rx);
    }

    fn output_ui(&mut self, ui: &mut egui::Ui) {
        let mut s = self.settings.lock().unwrap();
        ui.horizontal(|ui| {
            ui.label("Speech recognition:");
            for m in crate::pipeline::AsrModel::ALL {
                ui.radio_value(&mut s.asr, m, m.label());
            }
        })
        .response
        .on_hover_text("Cohere Transcribe makes far fewer mistakes on Japanese (see bench/RESULTS.md). Each model downloads once, about 4 GB for Cohere and 3 GB for Kotoba.");
        ui.horizontal(|ui| {
            ui.label("Save to:");
            if s.output_dir.trim().is_empty() {
                ui.weak("the video's folder");
            } else {
                ui.monospace(&s.output_dir);
            }
            if ui.button("Choose...").clicked()
                && let Some(dir) = rfd::FileDialog::new().pick_folder()
            {
                s.output_dir = dir.display().to_string();
            }
            if !s.output_dir.trim().is_empty()
                && ui.button("Use video's folder").clicked()
            {
                s.output_dir.clear();
            }
        });
        ui.horizontal(|ui| {
            ui.label("English file name:");
            ui.radio_value(&mut s.plain_english_name, false, "movie.en.srt")
                .on_hover_text("VLC, mpv, MPC-HC, Plex and Jellyfin load this automatically and show it as English");
            ui.radio_value(&mut s.plain_english_name, true, "movie.srt")
                .on_hover_text("For players that only load a subtitle named exactly like the video (Windows Media Player, many TVs)");
        });
        ui.checkbox(&mut s.save_japanese, "Also save the Japanese transcript (movie.ja.srt)");
    }

    fn save_if_changed(&mut self) {
        let s = self.settings.lock().unwrap();
        if *s != self.saved_settings {
            save_settings(&s);
            self.saved_settings = s.clone();
        }
    }

    fn settings_ui(&mut self, ui: &mut egui::Ui) {
        let mut fetch = false;
        {
            let mut guard = self.settings.lock().unwrap();
            let s = &mut *guard;
            egui::Grid::new("llm").num_columns(2).spacing([8.0, 6.0]).show(ui, |ui| {
                ui.label("Server URL");
                ui.add(egui::TextEdit::singleline(&mut s.llm.base_url).desired_width(320.0))
                    .on_hover_text("Any OpenAI-compatible endpoint, ending in /v1");
                ui.end_row();

                ui.label("API key");
                ui.add(
                    egui::TextEdit::singleline(&mut s.llm.api_key)
                        .password(true)
                        .hint_text("(none)")
                        .desired_width(320.0),
                );
                ui.end_row();

                ui.label("Model");
                ui.horizontal(|ui| {
                    egui::ComboBox::from_id_salt("model")
                        .width(250.0)
                        .selected_text(if s.llm.model.is_empty() {
                            "(server default)"
                        } else {
                            s.llm.model.as_str()
                        })
                        .show_ui(ui, |ui| {
                            for m in &self.models {
                                ui.selectable_value(&mut s.llm.model, m.clone(), m);
                            }
                        });
                    let label = if self.models_rx.is_some() { "Checking..." } else { "Refresh" };
                    if ui.button(label).on_hover_text("Ask the server which models it has").clicked() {
                        fetch = true;
                    }
                });
                ui.end_row();

                ui.label("Lines per request");
                ui.add(egui::Slider::new(&mut s.llm.batch_size, 5..=80));
                ui.end_row();

                ui.label("Parallel requests");
                ui.add(egui::Slider::new(&mut s.llm.parallel_requests, 1..=16))
                    .on_hover_text("Batches sent to the server at once. vLLM serves several requests at nearly the speed of one.");
                ui.end_row();
            });
            ui.checkbox(&mut s.llm.keep_honorifics, "Keep honorifics (-san, -kun, -chan...)");
            ui.checkbox(&mut s.llm.proofread, "Fix mis-heard words before translating")
                .on_hover_text("The model checks the Japanese for words the speech recognizer got wrong (homophones, garbled names). Each fix is shown in the log. The .ja.srt keeps the original.");
            ui.checkbox(&mut s.llm.disable_thinking, "Turn off model \"thinking\" (about 8x faster)")
                .on_hover_text("With thinking on, the model catches more mis-heard words and awkward sentence splits, but translation takes much longer.");
            ui.label("Notes for the translator: show title, character names, terms (optional)");
            ui.add(
                egui::TextEdit::multiline(&mut s.llm.notes)
                    .desired_rows(3)
                    .desired_width(f32::INFINITY)
                    .hint_text("e.g. Characters: 佐藤ハルカ = Haruka Sato (girl), 先輩 = the narrator's senior"),
            );
        }
        if fetch && self.models_rx.is_none() {
            self.fetch_models(ui.ctx());
        }
    }
}

fn is_media(p: &Path) -> bool {
    p.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| VIDEO_EXTS.contains(&e.to_ascii_lowercase().as_str()))
}

fn file_name(p: &Path) -> String {
    p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.handle_messages();
        // Persists edits made during the previous frame.
        self.save_if_changed();
        let ctx = ui.ctx().clone();

        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).collect()
        });
        if !dropped.is_empty() {
            self.add_paths(dropped);
        }
        let hovering = ctx.input(|i| !i.raw.hovered_files.is_empty());

        egui::Panel::bottom("log")
            .resizable(true)
            .default_size(160.0)
            .show(ui, |ui| {
                ui.add_space(4.0);
                egui::ScrollArea::vertical()
                    .stick_to_bottom(true)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        for line in &self.log {
                            ui.monospace(line);
                        }
                    });
            });

        egui::CentralPanel::default_margins().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.heading("Japanese video → English subtitles");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.weak(format!("ASR: {}", self.device));
                });
            });
            ui.add_space(6.0);

            // Drop zone.
            let stroke_color = if hovering {
                ui.visuals().selection.stroke.color
            } else {
                ui.visuals().widgets.noninteractive.bg_stroke.color
            };
            let zone = egui::Frame::group(ui.style())
                .stroke(egui::Stroke::new(if hovering { 2.5 } else { 1.0 }, stroke_color))
                .inner_margin(24.0)
                .show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    ui.vertical_centered(|ui| {
                        ui.label(
                            egui::RichText::new(if hovering {
                                "Drop to add"
                            } else {
                                "Drag video files or folders here (or a .ja.srt to re-translate)"
                            })
                            .size(18.0),
                        );
                        ui.add_space(6.0);
                        if ui.button("Browse...").clicked()
                            && let Some(files) = rfd::FileDialog::new()
                                .add_filter("Video / audio", VIDEO_EXTS)
                                .add_filter("Japanese subtitles (re-translate)", &["srt"])
                                .add_filter("All files", &["*"])
                                .pick_files()
                        {
                            self.add_paths(files);
                        }
                    });
                });
            let _ = zone;
            ui.add_space(8.0);

            // Progress for the current file.
            if self.busy() {
                ui.horizontal(|ui| {
                    ui.add(
                        egui::ProgressBar::new(self.progress)
                            .desired_width(ui.available_width() - 80.0)
                            .text(&self.stage)
                            .animate(true),
                    );
                    if ui.button("Cancel").clicked() {
                        self.cancel_all();
                    }
                });
                ui.add_space(6.0);
            }

            self.output_ui(ui);
            ui.add_space(6.0);

            egui::CollapsingHeader::new("Translation settings")
                .default_open(self.saved_settings.llm.model.is_empty())
                .show(ui, |ui| self.settings_ui(ui));
            ui.add_space(6.0);

            // Queue.
            ui.horizontal(|ui| {
                ui.strong("Files");
                if !self.items.is_empty()
                    && !self.busy()
                    && ui.small_button("Clear").clicked()
                {
                    self.items.clear();
                }
            });
            egui::ScrollArea::vertical().auto_shrink([false, true]).show(ui, |ui| {
                for item in &self.items {
                    ui.horizontal(|ui| {
                        let (icon, color) = match &item.status {
                            Status::Queued => ("…", ui.visuals().weak_text_color()),
                            Status::Running => ("▶", ui.visuals().hyperlink_color),
                            Status::Done(_) => ("✔", egui::Color32::from_rgb(80, 180, 90)),
                            Status::Failed(_) => ("✖", ui.visuals().error_fg_color),
                            Status::Cancelled => ("■", ui.visuals().weak_text_color()),
                        };
                        ui.colored_label(color, icon);
                        ui.label(file_name(&item.path));
                        match &item.status {
                            Status::Done(out) => {
                                if ui.small_button("Show").on_hover_text(out.display().to_string()).clicked() {
                                    reveal(out);
                                }
                            }
                            Status::Failed(e) => {
                                ui.colored_label(ui.visuals().error_fg_color, e.lines().next().unwrap_or(""));
                            }
                            _ => {}
                        }
                    });
                }
            });
        });
    }
}

/// Open the folder holding `path` and select the file.
fn reveal(path: &Path) {
    #[cfg(windows)]
    {
        let mut cmd = std::process::Command::new("explorer");
        cmd.arg(format!("/select,{}", path.display()));
        let _ = cmd.spawn();
    }
    #[cfg(not(windows))]
    if let Some(dir) = path.parent() {
        let _ = std::process::Command::new("xdg-open").arg(dir).spawn();
    }
}
