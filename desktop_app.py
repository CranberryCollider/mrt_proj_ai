"""Tkinter desktop app: prepare data, train, test, score a single image file."""

from __future__ import annotations

import queue
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from data_io import DataScanner, manifest_channel_mode
from presets import PRESETS, list_preset_ids
from storage import ModelStorage, sanitize_model_id
from dicom_act import format_folder_summary, score_dicom_folder
from test import Evaluator, ScoreResult, format_test_summary, score_image_file
from train import Trainer, training_config_from_preset

try:
    from PIL import Image, ImageTk
except ImportError:  # pragma: no cover
    raise SystemExit("Missing Pillow. Install python-pillow / pillow.")


ProgressCallback = Callable[[float, str, dict], None]

PREVIEW_DISPLAY_SCALE = 1.75


@dataclass
class UIState:
    train_dataset_id: str = "lgg_mri"
    test_dataset_id: str = "lgg_mri"
    active_model_id: str | None = None
    selected_model_id: str | None = None


class TextQueueLogger:
    def __init__(self, text_widget: tk.Text, q: queue.Queue[str]) -> None:
        self.text_widget = text_widget
        self.q = q

    def poll(self) -> None:
        while True:
            try:
                line = self.q.get_nowait()
            except queue.Empty:
                break
            self.text_widget.insert("end", line + "\n")
            self.text_widget.see("end")


def _fmt_metrics(metrics: dict[str, Any]) -> str:
    if not metrics:
        return ""
    parts = []
    for k, v in metrics.items():
        if isinstance(v, float):
            parts.append(f"{k}={v:.5f}")
        else:
            parts.append(f"{k}={v}")
    return " | " + ", ".join(parts)


class DesktopApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Neuroslop2 — Segmentation Sandbox")
        self.geometry("1280x920")
        self.minsize(1000, 720)

        self.log_q: queue.Queue[str] = queue.Queue()
        self.ui_state = UIState()

        self.scanner = DataScanner()
        self.model_storage = ModelStorage()
        self.test_samples = []
        self.current_sample_idx = 0
        self._preview_tk_img = None
        self._preview_tk_img_original = None
        self._preview_mode: str | None = None
        self._dicom_score_meta: list[ScoreResult] = []
        self._user_set_model_title = False
        self.model_title_var = tk.StringVar(value="")
        self._model_label_to_id: dict[str, str] = {}
        self.preset_var = tk.StringVar(value="unet2d")
        self.train_pct_var = tk.IntVar(value=80)
        self.val_pct_var = tk.IntVar(value=10)
        self.test_pct_var = tk.StringVar(value="10")

        self._setup_main_scroll()
        self._build_ui(self.scroll_inner)
        self._refresh_scan()
        self._poll_logs()

    def _setup_main_scroll(self) -> None:
        self.main_canvas = tk.Canvas(self, highlightthickness=0)
        self.main_scroll = ttk.Scrollbar(self, orient="vertical", command=self.main_canvas.yview)
        self.scroll_inner = ttk.Frame(self.main_canvas)

        self._scroll_window_id = self.main_canvas.create_window((0, 0), window=self.scroll_inner, anchor="nw")
        self.main_canvas.configure(yscrollcommand=self.main_scroll.set)
        self.main_canvas.pack(side="left", fill="both", expand=True)
        self.main_scroll.pack(side="right", fill="y")

        def _on_inner_configure(_event: Any) -> None:
            self.main_canvas.configure(scrollregion=self.main_canvas.bbox("all"))

        def _on_canvas_configure(event: Any) -> None:
            self.main_canvas.itemconfig(self._scroll_window_id, width=event.width)

        self.scroll_inner.bind("<Configure>", _on_inner_configure)
        self.main_canvas.bind("<Configure>", _on_canvas_configure)

        def _on_mousewheel(event: Any) -> None:
            if getattr(event, "num", None) == 5:
                self.main_canvas.yview_scroll(1, "units")
            elif getattr(event, "num", None) == 4:
                self.main_canvas.yview_scroll(-1, "units")
            elif getattr(event, "delta", 0):
                self.main_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        self.bind_all("<MouseWheel>", _on_mousewheel)
        self.bind_all("<Button-4>", _on_mousewheel)
        self.bind_all("<Button-5>", _on_mousewheel)

    def _build_ui(self, parent: ttk.Frame) -> None:
        top = ttk.Frame(parent, padding=10)
        top.pack(fill="x")

        ttk.Label(top, text="Датасет (обучение):").grid(row=0, column=0, sticky="w")
        self.train_dataset_var = tk.StringVar(value=self.ui_state.train_dataset_id)
        self.train_dataset_combo = ttk.Combobox(top, textvariable=self.train_dataset_var, state="readonly", width=30)
        self.train_dataset_combo.grid(row=0, column=1, sticky="w", padx=5)
        self.train_dataset_combo.bind("<<ComboboxSelected>>", self._on_train_dataset_changed)

        ttk.Label(top, text="Датасет (тест):").grid(row=1, column=0, sticky="w", pady=(8, 0))
        self.test_dataset_var = tk.StringVar(value=self.ui_state.test_dataset_id)
        self.test_dataset_combo = ttk.Combobox(top, textvariable=self.test_dataset_var, state="readonly", width=30)
        self.test_dataset_combo.grid(row=1, column=1, sticky="w", padx=5, pady=(8, 0))

        ttk.Label(top, text="Модель:").grid(row=2, column=0, sticky="w", pady=(8, 0))
        self.model_var = tk.StringVar(value="")
        self.model_combo = ttk.Combobox(top, textvariable=self.model_var, state="readonly", width=60)
        self.model_combo.grid(row=2, column=1, sticky="w", padx=5, pady=(8, 0))

        self.btn_prepare = ttk.Button(top, text="Разделить набор данных", command=self.on_prepare)
        self.btn_prepare.grid(row=3, column=0, columnspan=2, sticky="w", pady=(12, 0))

        split_frame = ttk.LabelFrame(parent, text="Соотношение train / val / test (%)", padding=8)
        split_frame.pack(fill="x", padx=10, pady=(8, 0))

        ttk.Label(split_frame, text="Train:").grid(row=0, column=0, sticky="w")
        self.train_pct_scale = ttk.Scale(
            split_frame,
            from_=50,
            to=90,
            orient="horizontal",
            variable=self.train_pct_var,
            command=self._on_split_changed,
        )
        self.train_pct_scale.grid(row=0, column=1, sticky="ew", padx=5)
        self.train_pct_label = ttk.Label(split_frame, text="80%")
        self.train_pct_label.grid(row=0, column=2, sticky="w")

        ttk.Label(split_frame, text="Val:").grid(row=1, column=0, sticky="w", pady=(6, 0))
        self.val_pct_spin = ttk.Spinbox(
            split_frame,
            from_=5,
            to=30,
            textvariable=self.val_pct_var,
            width=6,
            command=self._on_split_changed,
        )
        self.val_pct_spin.grid(row=1, column=1, sticky="w", padx=5, pady=(6, 0))
        self.val_pct_spin.bind("<KeyRelease>", self._on_split_changed)
        ttk.Label(split_frame, text="Val %").grid(row=1, column=2, sticky="w", pady=(6, 0))

        ttk.Label(split_frame, text="Test:").grid(row=2, column=0, sticky="w", pady=(6, 0))
        ttk.Label(split_frame, textvariable=self.test_pct_var).grid(row=2, column=1, sticky="w", padx=5, pady=(6, 0))
        split_frame.columnconfigure(1, weight=1)

        preset_row = ttk.Frame(top)
        preset_row.grid(row=4, column=0, columnspan=2, sticky="w", pady=(8, 0))
        ttk.Label(preset_row, text="Тип модели:").pack(side="left")
        preset_labels = [f"{pid} — {PRESETS[pid].label}" for pid in list_preset_ids()]
        self.preset_combo = ttk.Combobox(
            preset_row,
            textvariable=self.preset_var,
            values=preset_labels,
            state="readonly",
            width=45,
        )
        self.preset_combo.pack(side="left", padx=(8, 0))
        if preset_labels:
            self.preset_combo.set(preset_labels[0])
        self.preset_combo.bind("<<ComboboxSelected>>", self._on_preset_changed)

        self.btn_train = ttk.Button(top, text="Обучение модели", command=self.on_train)
        self.btn_train.grid(row=5, column=0, sticky="w", pady=(8, 0))
        train_title_frame = ttk.Frame(top)
        train_title_frame.grid(row=5, column=1, sticky="w", padx=5, pady=(8, 0))
        ttk.Label(train_title_frame, text="Название модели:").pack(side="left")
        self.model_title_entry = ttk.Entry(train_title_frame, textvariable=self.model_title_var, width=30)
        self.model_title_entry.pack(side="left", padx=(8, 0))
        self.model_title_entry.bind("<KeyRelease>", self.on_model_title_edited)

        self.btn_test = ttk.Button(top, text="Тест модели", command=self.on_test)
        self.btn_test.grid(row=6, column=0, columnspan=2, sticky="w", pady=(8, 0))

        self.btn_score = ttk.Button(top, text="Проанализировать файл", command=self.on_score_file)
        self.btn_score.grid(row=7, column=0, columnspan=2, sticky="w", pady=(8, 0))

        self.btn_dicom = ttk.Button(top, text="Сканировать DICOM-папку", command=self.on_score_dicom_folder)
        self.btn_dicom.grid(row=8, column=0, columnspan=2, sticky="w", pady=(8, 0))

        params = ttk.LabelFrame(parent, text="Параметры обучения", padding=10)
        params.pack(fill="x", padx=10)

        self.epochs_var = tk.IntVar(value=20)
        self.batch_var = tk.IntVar(value=8)
        self.lr_var = tk.DoubleVar(value=1e-3)

        ttk.Label(params, text="Epochs:").grid(row=0, column=0, sticky="w")
        ttk.Spinbox(params, from_=1, to=200, textvariable=self.epochs_var, width=8).grid(row=0, column=1, sticky="w", padx=5)
        ttk.Label(params, text="Batch size:").grid(row=0, column=2, sticky="w")
        ttk.Spinbox(params, from_=1, to=64, textvariable=self.batch_var, width=8).grid(row=0, column=3, sticky="w", padx=5)
        ttk.Label(params, text="LR:").grid(row=0, column=4, sticky="w")
        ttk.Entry(params, textvariable=self.lr_var, width=10).grid(row=0, column=5, sticky="w", padx=5)

        prog = ttk.Frame(parent, padding=10)
        prog.pack(fill="x", padx=10)
        ttk.Label(prog, text="Прогресс:").pack(anchor="w")
        self.progress = ttk.Progressbar(prog, orient="horizontal", mode="determinate", maximum=100)
        self.progress.pack(fill="x", pady=(5, 0))

        log_frame = ttk.LabelFrame(parent, text="Лог", padding=6)
        log_frame.pack(fill="x", padx=10, pady=(8, 0))
        self.log_text = tk.Text(log_frame, height=5, wrap="word")
        self.log_text.pack(fill="x")
        self.logger = TextQueueLogger(self.log_text, self.log_q)

        preview = ttk.LabelFrame(parent, text="Превью (тест / скоринг файла)", padding=8)
        preview.pack(fill="x", padx=10, pady=(8, 10))

        nav = ttk.Frame(preview)
        nav.pack(fill="x", pady=(0, 8))
        self.btn_prev = ttk.Button(nav, text="◀  Назад", width=14, command=self.on_prev_sample)
        self.btn_prev.pack(side="left")
        self.btn_next = ttk.Button(nav, text="Вперёд  ▶", width=14, command=self.on_next_sample)
        self.btn_next.pack(side="left", padx=(8, 0))
        self.preview_info = ttk.Label(nav, text="Превью: 0/0")
        self.preview_info.pack(side="left", padx=(16, 0))

        canvas_frame = ttk.Frame(preview)
        canvas_frame.pack(fill="x")
        self.preview_canvas = tk.Canvas(canvas_frame, height=420, highlightthickness=0)
        self.preview_scroll = ttk.Scrollbar(canvas_frame, orient="vertical", command=self.preview_canvas.yview)
        self.preview_inner = ttk.Frame(self.preview_canvas)
        self.preview_inner_id = self.preview_canvas.create_window((0, 0), window=self.preview_inner, anchor="nw")
        self.preview_canvas.configure(yscrollcommand=self.preview_scroll.set)
        self.preview_canvas.pack(side="left", fill="both", expand=True)
        self.preview_scroll.pack(side="right", fill="y")

        def _on_configure(event: Any) -> None:
            self.preview_canvas.itemconfig(self.preview_inner_id, width=event.width)
            self.preview_canvas.configure(scrollregion=self.preview_canvas.bbox("all"))

        self.preview_canvas.bind("<Configure>", _on_configure)
        self.preview_inner.bind("<Configure>", lambda e: self.preview_canvas.configure(scrollregion=self.preview_canvas.bbox("all")))
        self.bind("<Left>", lambda _e: self.on_prev_sample())
        self.bind("<Right>", lambda _e: self.on_next_sample())
        self._on_split_changed()

    def _poll_logs(self) -> None:
        self.logger.poll()
        self.after(100, self._poll_logs)

    def log(self, msg: str) -> None:
        self.log_q.put(msg)

    def _set_progress(self, p: float) -> None:
        self.progress["value"] = max(0.0, min(float(p), 1.0)) * 100.0
        self.update_idletasks()

    def _preset_id_from_label(self, label: str) -> str:
        text = (label or "").strip()
        if not text:
            return "unet2d"
        return text.split(" ", 1)[0].strip()

    def _split_ratios(self) -> tuple[float, float, float]:
        train_pct = int(float(self.train_pct_var.get()))
        val_pct = int(self.val_pct_var.get())
        train_pct = max(50, min(90, train_pct))
        val_pct = max(5, min(30, val_pct))
        test_pct = 100 - train_pct - val_pct
        if test_pct < 5:
            val_pct = max(5, 100 - train_pct - 5)
            test_pct = 100 - train_pct - val_pct
        return train_pct / 100.0, val_pct / 100.0, test_pct / 100.0

    def _on_split_changed(self, *_args: Any) -> None:
        train_pct = int(float(self.train_pct_var.get()))
        val_pct = int(self.val_pct_var.get())
        train_pct = max(50, min(90, train_pct))
        val_pct = max(5, min(30, val_pct))
        test_pct = max(0, 100 - train_pct - val_pct)
        if test_pct < 5:
            val_pct = max(5, 100 - train_pct - 5)
            test_pct = 100 - train_pct - val_pct
        self.train_pct_var.set(train_pct)
        self.val_pct_var.set(val_pct)
        self.train_pct_label.configure(text=f"{train_pct}%")
        self.test_pct_var.set(f"{test_pct}%")

    def _default_model_name(self) -> str:
        dataset_id = self._dataset_id_from_label(self.train_dataset_var.get()) or "lgg_mri"
        preset_id = self._preset_id_from_label(self.preset_combo.get())
        prefix = f"{dataset_id}_{preset_id}"
        count = sum(1 for m in self.model_storage.list_models() if m.name.startswith(f"{prefix}_"))
        return f"{prefix}_{count + 1}"

    def _refresh_default_model_name(self) -> None:
        self.model_title_var.set(self._default_model_name())

    def _on_train_dataset_changed(self, _event: Any = None) -> None:
        self.ui_state.train_dataset_id = self._dataset_id_from_label(self.train_dataset_var.get())
        self._user_set_model_title = False
        self._refresh_default_model_name()

    def _on_preset_changed(self, _event: Any = None) -> None:
        if not self._user_set_model_title:
            self._refresh_default_model_name()

    def _model_combo_label(self, model, models) -> str:
        if sum(1 for m in models if m.name == model.name) > 1:
            return f"{model.name} [{model.id}]"
        return model.name

    def _model_id_from_label(self, label: str) -> str:
        label = label.strip()
        if label in self._model_label_to_id:
            return self._model_label_to_id[label]
        return label

    def _dataset_labels(self, scan) -> list[str]:
        labels: list[str] = []
        for ds in scan.datasets:
            status = "ready" if ds.ready else "raw"
            labels.append(f"{ds.id} ({status})")
        return labels

    def _dataset_id_from_label(self, label: str) -> str:
        return label.split(" ", 1)[0].strip()

    def _set_combobox_dataset(self, combo: ttk.Combobox, var: tk.StringVar, dataset_id: str, labels: list[str]) -> None:
        combo["values"] = labels
        matching = next((lbl for lbl in labels if lbl.startswith(f"{dataset_id} ")), None)
        if matching:
            var.set(matching)
        elif labels:
            var.set(labels[0])

    def _refresh_scan(self) -> None:
        scan = self.scanner.scan()
        labels = self._dataset_labels(scan)
        if not labels:
            labels = ["lgg_mri (raw)"]

        self._set_combobox_dataset(self.train_dataset_combo, self.train_dataset_var, self.ui_state.train_dataset_id, labels)
        self._set_combobox_dataset(self.test_dataset_combo, self.test_dataset_var, self.ui_state.test_dataset_id, labels)

        self.ui_state.train_dataset_id = self._dataset_id_from_label(self.train_dataset_var.get())
        self.ui_state.test_dataset_id = self._dataset_id_from_label(self.test_dataset_var.get())

        model_ids = [m.id for m in scan.models]
        models = scan.models
        labels: list[str] = []
        self._model_label_to_id = {}
        for m in models:
            label = self._model_combo_label(m, models)
            labels.append(label)
            self._model_label_to_id[label] = m.id

        active_id = self.model_storage.get_active_model_id()
        selected_id = self.ui_state.selected_model_id
        pick_id = selected_id if selected_id in model_ids else active_id if active_id in model_ids else (model_ids[0] if model_ids else None)
        if pick_id:
            pick_label = next((lbl for lbl, mid in self._model_label_to_id.items() if mid == pick_id), pick_id)
            self.model_var.set(pick_label)
            self.ui_state.selected_model_id = pick_id
        else:
            self.model_var.set("")
            self.ui_state.selected_model_id = None

        self.model_combo["values"] = labels
        self.ui_state.active_model_id = active_id
        if not self._user_set_model_title:
            self._refresh_default_model_name()

    def on_model_title_edited(self, _event: Any) -> None:
        auto_name = self._default_model_name()
        current = self.model_title_var.get().strip()
        self._user_set_model_title = bool(current and current != auto_name)

    def _resolve_model_name_conflict(
        self, desired_name: str
    ) -> tuple[str, bool, str | None]:
        existing = self.model_storage.list_models()
        existing_names = {m.name for m in existing}
        existing_ids = {m.id for m in existing}

        def _is_taken(name: str) -> bool:
            return name in existing_names or sanitize_model_id(name) in existing_ids

        if not _is_taken(desired_name):
            return desired_name, False, None

        replace = messagebox.askyesno(
            "Конфликт названий",
            f'Модель с названием "{desired_name}" уже существует.\nЗаменить её новым чекпоинтом?',
        )
        if replace:
            # Replace the first model with this name.
            for m in existing:
                if m.name == desired_name:
                    return desired_name, True, m.id
            return desired_name, True, None

        k = 2
        while True:
            candidate = f"{desired_name}_{k}"
            if not _is_taken(candidate):
                return candidate, False, None
            k += 1

    def on_prepare(self) -> None:
        dataset_id = self._dataset_id_from_label(self.train_dataset_var.get()) or "lgg_mri"
        self.ui_state.train_dataset_id = dataset_id
        train_r, val_r, test_r = self._split_ratios()
        self.log(
            f"[data] Prepare split for {dataset_id} "
            f"(train={train_r*100:.0f}%, val={val_r*100:.0f}%, test={test_r*100:.0f}%) ..."
        )
        try:
            manifest = self.scanner.prepare_dataset_splits(
                dataset_id,
                train_ratio=train_r,
                val_ratio=val_r,
                test_ratio=test_r,
            )
            self.log(f"[data] Manifest saved: {manifest.manifest_path}")
            self.log(f"[data] Stats: {manifest.stats}")
            self._refresh_scan()
        except Exception as exc:
            self.log(f"[data] ERROR: {exc}")

    def on_train(self) -> None:
        dataset_id = self._dataset_id_from_label(self.train_dataset_var.get()) or "lgg_mri"
        preset_id = self._preset_id_from_label(self.preset_combo.get())
        self.ui_state.train_dataset_id = dataset_id
        epochs = int(self.epochs_var.get())
        batch_size = int(self.batch_var.get())
        lr = float(self.lr_var.get())
        desired_title_input = self.model_title_var.get().strip()

        def worker() -> None:
            try:
                manifest = self.scanner.get_manifest(dataset_id)
                channel = manifest_channel_mode(manifest)
                cfg = training_config_from_preset(
                    preset_id,
                    dataset_id=dataset_id,
                    manifest_path=Path(manifest.manifest_path),
                    epochs=epochs,
                    batch_size=batch_size,
                    learning_rate=lr,
                    channel=channel,
                )
                self.log(
                    f"[train] {dataset_id} | preset={preset_id} | channel={channel} | "
                    f"epochs={epochs}, batch={batch_size}, lr={lr}"
                )
                self._set_progress(0.0)

                def cb(p: float, msg: str, metrics: dict) -> None:
                    self.log(f"[train] {msg}{_fmt_metrics(metrics)}")
                    self.after(0, self._set_progress, p)

                result = Trainer(cfg, manifest).run(progress_callback=cb)

                desired_name = desired_title_input or result.run_name
                resolve_out: dict[str, Any] = {}
                evt = threading.Event()

                def resolve_ui() -> None:
                    final_name, do_replace, target_id = self._resolve_model_name_conflict(desired_name)
                    resolve_out["final_name"] = final_name
                    resolve_out["do_replace"] = do_replace
                    resolve_out["target_id"] = target_id
                    evt.set()

                self.after(0, resolve_ui)
                evt.wait()

                final_name = resolve_out["final_name"]
                do_replace = bool(resolve_out["do_replace"])
                target_id = resolve_out.get("target_id")
                arch = cfg.architecture

                if do_replace:
                    if not target_id:
                        raise RuntimeError("Conflict resolver returned empty target model id.")
                    record = self.model_storage.replace_checkpoint(
                        str(target_id),
                        result.checkpoint_path,
                        name=final_name,
                        architecture=arch,
                        dataset_id=dataset_id,
                        train_dataset_id=dataset_id,
                        preset_id=preset_id,
                        metrics={
                            "dice": float(result.metrics.get("dice", 0.0)),
                            "val_dice": float(result.metrics.get("val_dice", 0.0)),
                        },
                    )
                else:
                    record = self.model_storage.register_checkpoint(
                        result.checkpoint_path,
                        name=final_name,
                        model_id=final_name,
                        architecture=arch,
                        dataset_id=dataset_id,
                        train_dataset_id=dataset_id,
                        preset_id=preset_id,
                        metrics={
                            "dice": float(result.metrics.get("dice", 0.0)),
                            "val_dice": float(result.metrics.get("val_dice", 0.0)),
                        },
                    )
                self.ui_state.selected_model_id = record.id
                self.log(f"[train] Saved model: {record.id} ({record.name})")
                self._user_set_model_title = False
                self._refresh_scan()
            except Exception as exc:
                self.log(f"[train] ERROR: {exc}")

        threading.Thread(target=worker, daemon=True).start()

    def _scale_display_image(self, rgb: Any) -> Image.Image:
        img = Image.fromarray(rgb)
        if PREVIEW_DISPLAY_SCALE != 1.0:
            w, h = img.size
            img = img.resize(
                (max(1, int(w * PREVIEW_DISPLAY_SCALE)), max(1, int(h * PREVIEW_DISPLAY_SCALE))),
                Image.Resampling.NEAREST,
            )
        return img

    def _clear_preview(self) -> None:
        for child in self.preview_inner.winfo_children():
            child.destroy()
        self._preview_tk_img = None
        self._preview_tk_img_original = None
        self.preview_info.configure(text="Превью: 0/0")

    def _show_pair(self, original_rgb, overlay_rgb, caption: str) -> None:
        self._clear_preview()
        frame = ttk.Frame(self.preview_inner, padding=6)
        frame.grid(row=0, column=0, sticky="nw")

        col_left = ttk.Frame(frame, padding=4)
        col_left.grid(row=0, column=0, sticky="n")
        col_right = ttk.Frame(frame, padding=4)
        col_right.grid(row=0, column=1, sticky="n")

        tk_orig = ImageTk.PhotoImage(self._scale_display_image(original_rgb))
        tk_overlay = ImageTk.PhotoImage(self._scale_display_image(overlay_rgb))
        self._preview_tk_img_original = tk_orig
        self._preview_tk_img = tk_overlay

        ttk.Label(col_left, text="Исходное").pack(pady=(0, 4))
        ttk.Label(col_left, image=tk_orig).pack()
        ttk.Label(col_right, text="Overlay (предсказание)").pack(pady=(0, 4))
        ttk.Label(col_right, image=tk_overlay).pack()
        ttk.Label(frame, text=caption).grid(row=1, column=0, columnspan=2, pady=(8, 0))
        self.preview_canvas.configure(scrollregion=self.preview_canvas.bbox("all"))

    def _score_caption(self, score: ScoreResult) -> str:
        pct = score.tumor_fraction * 100.0
        caption = f"Файл: {Path(score.image_path).name} | опухоль {pct:.2f}%"
        if score.tumor_present_prob is not None:
            caption += f" | present={score.tumor_present_pred} (p={score.tumor_present_prob:.3f})"
        if score.dice is not None:
            caption += f" | Dice={score.dice:.3f}"
        return caption

    def _show_current_sample(self) -> None:
        total = len(self.test_samples)
        if total == 0:
            self._clear_preview()
            return

        idx = max(0, min(self.current_sample_idx, total - 1))
        self.current_sample_idx = idx
        sample = self.test_samples[idx]

        if self._preview_mode == "dicom" and idx < len(self._dicom_score_meta):
            caption = self._score_caption(self._dicom_score_meta[idx])
            info = f"DICOM: {idx + 1}/{total}"
        elif self._preview_mode == "test":
            caption = f"{sample.patient_id} | Dice={sample.dice:.3f}"
            info = f"Тестовые overlay: {idx + 1}/{total}"
        else:
            caption = sample.patient_id
            info = f"Превью: {idx + 1}/{total}"

        self._show_pair(sample.original_rgb, sample.overlay_rgb, caption)
        self.preview_info.configure(text=info)

    def on_prev_sample(self) -> None:
        if self._preview_mode == "single" or not self.test_samples:
            return
        self.current_sample_idx = (self.current_sample_idx - 1) % len(self.test_samples)
        self._show_current_sample()

    def on_next_sample(self) -> None:
        if self._preview_mode == "single" or not self.test_samples:
            return
        self.current_sample_idx = (self.current_sample_idx + 1) % len(self.test_samples)
        self._show_current_sample()

    def on_test(self) -> None:
        test_dataset_id = self._dataset_id_from_label(self.test_dataset_var.get()) or "lgg_mri"
        self.ui_state.test_dataset_id = test_dataset_id
        model_id = self._model_id_from_label(self.model_var.get().strip()) or self.model_storage.get_active_model_id()
        if not model_id:
            self.log("[test] No model selected. Train first.")
            return

        def worker() -> None:
            try:
                test_manifest = self.scanner.get_manifest(test_dataset_id)
                record = self.model_storage.get_model(model_id)
                train_dataset_id = record.meta.get("train_dataset_id", record.dataset_id)
                cross = train_dataset_id != test_dataset_id
                if cross:
                    self.log(
                        f"[test] Cross-dataset: model trained on {train_dataset_id}, "
                        f"testing on {test_dataset_id} | channel={manifest_channel_mode(test_manifest)} "
                        f"| polarity TTA=on"
                    )
                else:
                    self.log(f"[test] Same dataset: {test_dataset_id}")

                self._preview_mode = "test"
                self._dicom_score_meta = []
                self._clear_preview()
                self._set_progress(0.0)

                def cb(p: float, msg: str, metrics: dict) -> None:
                    self.log(f"[test] {msg}{_fmt_metrics(metrics)}")
                    self.after(0, self._set_progress, p)

                result = Evaluator(
                    test_manifest,
                    record.path,
                    train_dataset_id=train_dataset_id,
                ).run(max_preview=None, progress_callback=cb)
                for line in format_test_summary(result.stats, dataset_id=test_dataset_id).split("\n"):
                    self.log(f"[test] {line}")
                self.test_samples = result.samples
                self.current_sample_idx = 0
                self.after(0, self._show_current_sample)
            except Exception as exc:
                self.log(f"[test] ERROR: {exc}")

        threading.Thread(target=worker, daemon=True).start()

    def on_score_file(self) -> None:
        model_id = self._model_id_from_label(self.model_var.get().strip()) or self.model_storage.get_active_model_id()
        if not model_id:
            self.log("[score] No model selected. Train first.")
            return

        image_path = filedialog.askopenfilename(
            title="Выберите MRI-срез",
            filetypes=[
                ("Images", "*.tif *.tiff *.png *.jpg *.jpeg"),
                ("All files", "*.*"),
            ],
        )
        if not image_path:
            return

        mask_path = filedialog.askopenfilename(
            title="Маска (опционально, для Dice)",
            filetypes=[("Mask images", "*.tif *.tiff *.png"), ("All files", "*.*")],
        )
        mask = Path(mask_path) if mask_path else None

        def worker() -> None:
            try:
                record = self.model_storage.get_model(model_id)
                self.log(f"[score] File: {image_path}")
                self._set_progress(0.1)

                result = score_image_file(record.path, Path(image_path), mask_path=mask)
                self._preview_mode = "single"
                self._set_progress(1.0)

                pct = result.tumor_fraction * 100.0
                msg = f"[score] tumor_area={pct:.2f}% ({result.tumor_pixels}/{result.total_pixels} px)"
                if result.tumor_present_prob is not None:
                    msg += f" | present={result.tumor_present_pred} (p={result.tumor_present_prob:.3f})"
                if result.dice is not None:
                    msg += f" | Dice vs mask={result.dice:.4f}"
                self.log(msg)

                caption = self._score_caption(result)
                self.after(0, self._show_pair, result.original_rgb, result.overlay_rgb, caption)
                self.after(0, self.preview_info.configure, {"text": "Скоринг одного файла"})
            except Exception as exc:
                self.log(f"[score] ERROR: {exc}")

        threading.Thread(target=worker, daemon=True).start()

    def _score_results_to_samples(self, results: list[ScoreResult]) -> list:
        from test import SampleResult

        samples = []
        for item in results:
            samples.append(
                SampleResult(
                    patient_id=Path(item.image_path).name,
                    image_path=item.image_path,
                    dice=item.dice or 0.0,
                    original_rgb=item.original_rgb,
                    overlay_rgb=item.overlay_rgb,
                    has_tumor=item.tumor_present_pred,
                )
            )
        return samples

    def on_score_dicom_folder(self) -> None:
        model_id = self._model_id_from_label(self.model_var.get().strip()) or self.model_storage.get_active_model_id()
        if not model_id:
            self.log("[dicom] No model selected. Train first.")
            return

        folder = filedialog.askdirectory(title="Папка с DICOM-файлами (только файлы внутри, без подпапок)")
        if not folder:
            return

        def worker() -> None:
            try:
                record = self.model_storage.get_model(model_id)
                self.log(f"[dicom] Folder: {folder}")
                self._preview_mode = "dicom"
                self.test_samples = []
                self._dicom_score_meta = []
                self.current_sample_idx = 0
                self.after(0, self._clear_preview)
                self._set_progress(0.0)

                def cb(p: float, msg: str, metrics: dict) -> None:
                    self.log(f"[dicom] {msg}{_fmt_metrics(metrics)}")
                    self.after(0, self._set_progress, p)

                def on_each(score: ScoreResult, index: int, total: int) -> None:
                    def ui_update() -> None:
                        self.test_samples.extend(self._score_results_to_samples([score]))
                        self._dicom_score_meta.append(score)
                        self.current_sample_idx = len(self.test_samples) - 1
                        self._show_current_sample()

                    self.after(0, ui_update)

                result = score_dicom_folder(
                    record.path,
                    Path(folder),
                    progress_callback=cb,
                    result_callback=on_each,
                )
                for line in format_folder_summary(result).split("\n"):
                    self.log(f"[dicom] {line}")

                if self.test_samples:
                    first_positive = next(
                        (i for i, s in enumerate(self.test_samples) if s.has_tumor),
                        0,
                    )

                    def finish_preview() -> None:
                        self.current_sample_idx = first_positive
                        self._show_current_sample()

                    self.after(0, finish_preview)
                else:
                    self.after(
                        0,
                        self.preview_info.configure,
                        {"text": "DICOM: нет успешно обработанных файлов"},
                    )

                self._set_progress(1.0)
            except ImportError as exc:
                self.log(f"[dicom] ERROR: {exc}")
            except Exception as exc:
                self.log(f"[dicom] ERROR: {exc}")

        threading.Thread(target=worker, daemon=True).start()


if __name__ == "__main__":
    DesktopApp().mainloop()
