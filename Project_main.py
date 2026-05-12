"""
Telco Müşteri Kaybı — ML Analiz Arayüzü  (9 Algoritma)
Gereksinimler: pip install pandas scikit-learn matplotlib kagglehub
"""

import threading
import tkinter as tk
from tkinter import ttk, scrolledtext

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# ── Palet ────────────────────────────────────────────────────────────────────
BG        = "#0d0f1a"
PANEL     = "#131624"
CARD      = "#1c2035"
CARD2     = "#222740"
ACCENT    = "#4f8ef7"
GREEN     = "#1db87a"
ORANGE    = "#e8622a"
PURPLE    = "#9b6dff"
TEXT      = "#dde1f0"
TEXT_DIM  = "#626886"
TEXT_MID  = "#9499bb"
BORDER    = "#252a42"
DANGER    = "#e8622a"
HDR_TOP   = "#1a2040"

MODEL_COLORS = {
    "Lojistik Regresyon":  GREEN,
    "Random Forest":       ACCENT,
    "KNN (k=5)":           ORANGE,
    "Gradient Boosting":   PURPLE,
    "Hist Gradient Boost": "#f0a500",
    "SVM":                 "#e84393",
    "Naive Bayes":         "#00d4d4",
    "Decision Tree":       "#ff6b6b",
    "Extra Trees":         "#a8e063",
}

METRIC_INFO = {
    "Doğruluk": (
        "Doğruluk (Accuracy)",
        "Tüm tahminler içinde doğru olanların oranı.\n"
        "Formül: (TP + TN) / (TP + TN + FP + FN)\n\n"
        "Ne zaman yanıltıcı olur? Veri dengesizse (örn. %85 müşteri kayıp olmuyorsa) "
        "her şeyi 'hayır' tahmin eden model yine %85 doğruluk gösterir."
    ),
    "AUC": (
        "AUC — ROC Eğrisi Altındaki Alan",
        "Eşik değerinden bağımsız olarak modelin ayırt etme gücünü ölçer.\n"
        "Formül: ROC eğrisinin (TPR - FPR) altındaki alan\n\n"
        "0.5 → rastgele tahmin  |  1.0 → mükemmel model\n"
        "Dengesiz veri setlerinde Doğruluk'tan çok daha güvenilir bir ölçüttür."
    ),
    "Hassasiyet": (
        "Hassasiyet (Precision)",
        "'Evet' dediğimiz örneklerin kaçı gerçekten 'Evet'?\n"
        "Formül: TP / (TP + FP)\n\n"
        "Yüksek hassasiyet → yanlış alarm az demektir.\n"
        "Müşteriye haksız yere kampanya göndermemek istiyorsanız önceliklendirin."
    ),
    "Recall": (
        "Recall (Duyarlılık / TPR)",
        "Gerçek 'Evet' örneklerinin kaçını yakaladık?\n"
        "Formül: TP / (TP + FN)\n\n"
        "Yüksek recall → kaçan kayıp az demektir.\n"
        "Hiçbir riski kaçırmak istemiyorsanız (tıp, dolandırıcılık) önceliklendirin."
    ),
    "F1": (
        "F1 Skoru",
        "Hassasiyet ve Recall'ün harmonik ortalaması.\n"
        "Formül: 2 × (Hassasiyet × Recall) / (Hassasiyet + Recall)\n\n"
        "İkisi arasında denge kurar; biri çok yüksek diğeri çok düşükse ceza alır.\n"
        "Dengesiz veri setlerinde Doğruluk yerine tercih edilir."
    ),
}

# ── Matplotlib tema ───────────────────────────────────────────────────────────
def apply_mpl_theme():
    plt.rcParams.update({
        "figure.facecolor":  BG,
        "axes.facecolor":    PANEL,
        "axes.edgecolor":    BORDER,
        "axes.labelcolor":   TEXT_MID,
        "axes.titlecolor":   TEXT,
        "axes.titlesize":    11,
        "axes.labelsize":    9,
        "axes.grid":         True,
        "grid.color":        BORDER,
        "grid.linewidth":    0.4,
        "xtick.color":       TEXT_DIM,
        "ytick.color":       TEXT_DIM,
        "xtick.labelsize":   8,
        "ytick.labelsize":   8,
        "legend.facecolor":  CARD,
        "legend.edgecolor":  BORDER,
        "legend.labelcolor": TEXT,
        "legend.fontsize":   8,
        "text.color":        TEXT,
        "lines.linewidth":   2,
    })

apply_mpl_theme()

# ── Veri & Model ──────────────────────────────────────────────────────────────
def load_and_train(log, on_done):
    try:
        import kagglehub, os
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import LabelEncoder, StandardScaler
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import (RandomForestClassifier,
                                      GradientBoostingClassifier,
                                      ExtraTreesClassifier,
                                      HistGradientBoostingClassifier)
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.svm import SVC
        from sklearn.naive_bayes import GaussianNB
        from sklearn.tree import DecisionTreeClassifier
        from sklearn.metrics import (accuracy_score, classification_report,
                                     roc_curve, auc, confusion_matrix)

        log("Veri seti indiriliyor...")
        path = kagglehub.dataset_download("blastchar/telco-customer-churn")
        csv  = os.path.join(path, "WA_Fn-UseC_-Telco-Customer-Churn.csv")

        log("CSV okunuyor...")
        df = pd.read_csv(csv)
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        df.dropna(inplace=True)
        df.drop("customerID", axis=1, inplace=True)

        le = LabelEncoder()
        for col in df.select_dtypes(include=["object"]).columns:
            df[col] = le.fit_transform(df[col])

        X = df.drop("Churn", axis=1)
        y = df["Churn"]
        feature_names = X.columns.tolist()

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42)

        scaler     = StandardScaler()
        X_train_sc = scaler.fit_transform(X_train)
        X_test_sc  = scaler.transform(X_test)

        modeller = {
            "Lojistik Regresyon":  (LogisticRegression(max_iter=1000),                              X_train,    X_test),
            "Random Forest":       (RandomForestClassifier(n_estimators=100, random_state=42),      X_train,    X_test),
            "KNN (k=5)":           (KNeighborsClassifier(n_neighbors=5),                            X_train,    X_test),
            "Gradient Boosting":   (GradientBoostingClassifier(n_estimators=100, random_state=42),  X_train,    X_test),
            "Hist Gradient Boost": (HistGradientBoostingClassifier(max_iter=100, random_state=42),  X_train,    X_test),
            "SVM":                 (SVC(probability=True, kernel="rbf", random_state=42),           X_train_sc, X_test_sc),
            "Naive Bayes":         (GaussianNB(),                                                   X_train,    X_test),
            "Decision Tree":       (DecisionTreeClassifier(max_depth=8, random_state=42),           X_train,    X_test),
            "Extra Trees":         (ExtraTreesClassifier(n_estimators=100, random_state=42),        X_train,    X_test),
        }

        sonuclar = {}
        for isim, (model, Xtr, Xte) in modeller.items():
            log(f"{isim} eğitiliyor...")
            model.fit(Xtr, y_train)
            y_pred  = model.predict(Xte)
            y_proba = model.predict_proba(Xte)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_proba)
            roc_auc = auc(fpr, tpr)
            cm      = confusion_matrix(y_test, y_pred)
            rep     = classification_report(y_test, y_pred, output_dict=True)
            sonuclar[isim] = {
                "model": model, "y_pred": y_pred, "y_proba": y_proba,
                "acc": accuracy_score(y_test, y_pred),
                "fpr": fpr, "tpr": tpr, "auc": roc_auc,
                "cm": cm, "report": rep,
            }
            log(f"  ✓ {isim}  Doğruluk: %{sonuclar[isim]['acc']*100:.2f}  AUC: {roc_auc:.3f}")

        sonuclar["_meta"] = {"features": feature_names, "n_test": len(y_test)}
        log("Tüm modeller hazır. Grafikler çiziliyor...")
        on_done(sonuclar)

    except Exception as e:
        log(f"HATA: {e}")
        import traceback; log(traceback.format_exc())


# ── Yardımcı ─────────────────────────────────────────────────────────────────
def hex_alpha(hex_color, alpha):
    h = hex_color.lstrip("#")
    r, g, b = tuple(int(h[i:i+2], 16)/255 for i in (0, 2, 4))
    return (r, g, b, alpha)


# ── Özel Scrollable Frame ─────────────────────────────────────────────────────
class ScrollableFrame(tk.Frame):
    """
    Dikey kaydırmalı frame.
    Fare canvas üzerindeyken scroll aktif, dışına çıkınca pasif.
    bind_all kalici degil: sekme degisince otomatik temizlenir.
    """
    def __init__(self, parent, **kw):
        super().__init__(parent, bg=BG, highlightthickness=0, bd=0)

        self.canvas = tk.Canvas(self, bg=BG, highlightthickness=0, bd=0)
        self.scrollbar = tk.Scrollbar(
            self, orient="vertical",
            command=self.canvas.yview,
            troughcolor=PANEL,
            bg=CARD2,
            activebackground=BORDER,
            relief="flat", bd=0, width=8
        )
        self.inner = tk.Frame(self.canvas, bg=BG, highlightthickness=0, bd=0)
        self._win_id = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")

        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.scrollbar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)

        self.inner.bind("<Configure>", self._on_inner_configure)
        self.canvas.bind("<Configure>", self._on_canvas_configure)

        self.canvas.bind("<Enter>", self._bind_scroll)
        self.canvas.bind("<Leave>", self._unbind_scroll)

    def _on_inner_configure(self, _e):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas_configure(self, e):
        self.canvas.itemconfig(self._win_id, width=e.width)

    def _bind_scroll(self, _e):
        self.canvas.bind_all("<MouseWheel>", self._on_win_scroll)
        self.canvas.bind_all("<Button-4>",   self._on_linux_up)
        self.canvas.bind_all("<Button-5>",   self._on_linux_down)

    def _unbind_scroll(self, _e):
        self.canvas.unbind_all("<MouseWheel>")
        self.canvas.unbind_all("<Button-4>")
        self.canvas.unbind_all("<Button-5>")

    def _on_win_scroll(self, e):
        self.canvas.yview_scroll(int(-1 * (e.delta / 120)), "units")

    def _on_linux_up(self, _e):
        self.canvas.yview_scroll(-1, "units")

    def _on_linux_down(self, _e):
        self.canvas.yview_scroll(1, "units")


# ── Ana Pencere ───────────────────────────────────────────────────────────────
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Telco Churn — ML Analiz Arayüzü  (9 Algoritma)")
        self.geometry("1440x880")
        self.minsize(1200, 720)
        self.configure(bg=BG, highlightthickness=0)
        self.sonuclar = None
        self._build_ui()

    # ── UI İskeleti ──────────────────────────────────────────────────────────
    def _build_ui(self):
        # ── Header ──
        header = tk.Frame(self, bg=HDR_TOP, height=62, highlightthickness=0, bd=0)
        header.pack(fill="x")
        header.pack_propagate(False)

        title_frame = tk.Frame(header, bg=HDR_TOP, highlightthickness=0, bd=0)
        title_frame.pack(side="left", padx=22, fill="y")
        tk.Label(title_frame, text="⬡  Telco Churn — ML Analiz",
                 bg=HDR_TOP, fg=TEXT, font=("Segoe UI", 13, "bold")).pack(anchor="w", pady=(14, 0))
        tk.Label(title_frame, text="9 algoritma  ·  sklearn  ·  Kaggle veri seti",
                 bg=HDR_TOP, fg=TEXT_DIM, font=("Segoe UI", 8)).pack(anchor="w")

        self.btn_run = tk.Button(
            header, text="▶  Modeli Çalıştır",
            bg=ACCENT, fg="white", activebackground="#3a7de0", activeforeground="white",
            font=("Segoe UI", 10, "bold"), relief="flat",
            padx=20, pady=8, cursor="hand2", bd=0, highlightthickness=0,
            command=self._start_training)
        self.btn_run.pack(side="right", padx=22, pady=14)

        # ── İnce ayırıcı ──
        tk.Frame(self, bg=BORDER, height=1, highlightthickness=0, bd=0).pack(fill="x")

        # ── Ana gövde ──
        body = tk.Frame(self, bg=BG, highlightthickness=0, bd=0)
        body.pack(fill="both", expand=True)

        # Sol log paneli
        left = tk.Frame(body, bg=PANEL, width=262, highlightthickness=0, bd=0)
        left.pack(side="left", fill="y")
        left.pack_propagate(False)

        lbl_row = tk.Frame(left, bg=PANEL, highlightthickness=0, bd=0)
        lbl_row.pack(fill="x", padx=12, pady=(12, 6))
        tk.Label(lbl_row, text="●", bg=PANEL, fg=GREEN,
                 font=("Segoe UI", 8)).pack(side="left")
        tk.Label(lbl_row, text="  KONSOL", bg=PANEL, fg=TEXT_DIM,
                 font=("Segoe UI", 8, "bold")).pack(side="left")

        log_wrap = tk.Frame(left, bg=BORDER, highlightthickness=0, bd=0)
        log_wrap.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        self.log_box = scrolledtext.ScrolledText(
            log_wrap, bg="#080a12", fg="#6ecf8a",
            insertbackground=TEXT,
            font=("Consolas", 8), relief="flat", wrap="word",
            state="disabled", bd=0, highlightthickness=0)
        self.log_box.pack(fill="both", expand=True, padx=1, pady=1)

        # ScrolledText iç scrollbar'ı temala (100ms sonra widget oluştuktan sonra)
        self.after(150, self._restyle_log_scrollbar)

        # Dikey ayırıcı
        tk.Frame(body, bg=BORDER, width=1, highlightthickness=0, bd=0).pack(side="left", fill="y")

        # Sağ notebook alanı
        right = tk.Frame(body, bg=BG, highlightthickness=0, bd=0)
        right.pack(side="right", fill="both", expand=True)

        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("Dark.TNotebook",
                         background=BG, bordercolor=BG, tabmargins=[0, 4, 0, 0])
        style.configure("Dark.TNotebook.Tab",
                         background=PANEL, foreground=TEXT_DIM,
                         font=("Segoe UI", 9), padding=[16, 8],
                         bordercolor=BORDER, relief="flat")
        style.map("Dark.TNotebook.Tab",
                  background=[("selected", CARD)],
                  foreground=[("selected", TEXT)])

        self.nb = ttk.Notebook(right, style="Dark.TNotebook")
        self.nb.pack(fill="both", expand=True, padx=0, pady=0)

        self.tab_roc  = self._make_tab("📈  ROC Eğrisi")
        self.tab_cm   = self._make_tab("🔲  Confusion Matrix")
        self.tab_fi   = self._make_tab("📊  Feature Önem")
        self.tab_perf = self._make_tab("🏆  Performans Özeti")

        for tab in [self.tab_roc, self.tab_cm, self.tab_fi, self.tab_perf]:
            tk.Label(tab, text="▶  Modeli Çalıştır butonuna tıkla",
                     bg=BG, fg=TEXT_DIM, font=("Segoe UI", 13)
                     ).place(relx=.5, rely=.5, anchor="center")

        self._log("Hazır. 'Modeli Çalıştır' butonuna tıkla.")
        self._log("9 algoritma: LR · RF · KNN · GBM · HistGBM · SVM · NB · DT · ET")

    def _restyle_log_scrollbar(self):
        """ScrolledText'in otomatik oluşturduğu scrollbar'ı sonradan temala."""
        try:
            for child in self.log_box.winfo_children():
                if isinstance(child, tk.Scrollbar):
                    child.config(
                        troughcolor=PANEL, bg=CARD2,
                        activebackground=BORDER,
                        relief="flat", bd=0, width=7)
        except Exception:
            pass

    def _make_tab(self, name):
        f = tk.Frame(self.nb, bg=BG, highlightthickness=0, bd=0)
        self.nb.add(f, text=name)
        return f

    def _log(self, msg):
        self.log_box.configure(state="normal")
        self.log_box.insert("end", msg + "\n")
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    # ── Eğitim ───────────────────────────────────────────────────────────────
    def _start_training(self):
        self.btn_run.configure(state="disabled", text="⏳  Çalışıyor...")
        self._log("\n─── Yeni çalıştırma ───")

        def safe_log(msg):
            self.after(0, lambda m=msg: self._log(m))

        def on_done(sonuclar):
            self.after(0, lambda: self._on_training_done(sonuclar))

        threading.Thread(target=load_and_train,
                         args=(safe_log, on_done), daemon=True).start()

    def _on_training_done(self, sonuclar):
        self.sonuclar = sonuclar
        self._draw_all()
        self.btn_run.configure(state="normal", text="▶  Yeniden Çalıştır")

    # ── Grafik yardımcıları ───────────────────────────────────────────────────
    def _clear_tab(self, tab):
        for w in tab.winfo_children():
            w.destroy()

    def _embed_fig(self, fig, parent, fixed_h=None):
        """
        Matplotlib figürünü parent'a göm.
        fixed_h (piksel) verilirse figür o yükseklikte sabitlenir —
        scroll.inner gibi büyüyen container'larda kullanılır.
        """
        canvas = FigureCanvasTkAgg(fig, master=parent)
        canvas.draw()
        w = canvas.get_tk_widget()
        w.configure(highlightthickness=0, bd=0)
        if fixed_h:
            w.pack(fill="x", expand=False)
            w.configure(height=fixed_h)
            w.pack_propagate(False)
        else:
            w.pack(fill="both", expand=True)

    def _draw_all(self):
        apply_mpl_theme()
        self._draw_roc()
        self._draw_cm()
        self._draw_fi()
        self._draw_perf()

    # ── ROC ──────────────────────────────────────────────────────────────────
    def _draw_roc(self):
        self._clear_tab(self.tab_roc)
        fig, ax = plt.subplots(figsize=(9, 5.8), facecolor=BG)
        fig.subplots_adjust(left=.09, right=.97, top=.90, bottom=.10)

        ax.plot([0, 1], [0, 1], "--", color=BORDER, lw=1.2,
                label="Rastgele tahmin (AUC = 0.50)")

        for isim, d in self.sonuclar.items():
            if isim == "_meta": continue
            ax.plot(d["fpr"], d["tpr"],
                    color=MODEL_COLORS[isim], lw=2,
                    label=f"{isim}  (AUC = {d['auc']:.3f})")

        ax.set_title("ROC Eğrisi — 9 Algoritma Karşılaştırması",
                     fontsize=11, fontweight="bold", pad=10)
        ax.set_xlabel("False Positive Rate (FPR)")
        ax.set_ylabel("True Positive Rate (TPR / Recall)")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
        ax.legend(loc="lower right", fontsize=7.5)
        self._embed_fig(fig, self.tab_roc)

    # ── Confusion Matrix (3×3 grid) ───────────────────────────────────────────
    def _draw_cm(self):
        self._clear_tab(self.tab_cm)
        model_names = [k for k in self.sonuclar if k != "_meta"]
        n = len(model_names)
        COLS = 3
        ROWS = (n + COLS - 1) // COLS

        fig, axes = plt.subplots(ROWS, COLS, figsize=(14, ROWS * 4.2), facecolor=BG)
        fig.subplots_adjust(left=.04, right=.98, top=.96,
                            bottom=.03, wspace=.35, hspace=.55)
        axes_flat = axes.flatten()

        labels_grid = np.array([["TN", "FP"], ["FN", "TP"]])
        desc_grid   = np.array([["Gerçek\nNegatif", "Yanlış\nPozitif"],
                                 ["Yanlış\nNegatif", "Gerçek\nPozitif"]])

        for idx, isim in enumerate(model_names):
            ax = axes_flat[idx]
            d  = self.sonuclar[isim]
            tn, fp, fn, tp = d["cm"].ravel()
            vals = np.array([[tn, fp], [fn, tp]])
            col  = MODEL_COLORS[isim]

            bg_good = hex_alpha(col, 0.18)
            bg_bad  = hex_alpha(DANGER, 0.18)
            cell_bg = [[bg_good, bg_bad], [bg_bad, bg_good]]

            for r in range(2):
                for c in range(2):
                    ax.add_patch(plt.Rectangle((c, 1-r), 1, 1,
                                               color=cell_bg[r][c], ec=BORDER, lw=1.5))
                    ax.text(c+.5, 1-r+.68, labels_grid[r, c],
                            ha="center", fontsize=8, color=TEXT_DIM, fontweight="bold")
                    ax.text(c+.5, 1-r+.40, str(vals[r, c]),
                            ha="center", fontsize=20, color=col, fontweight="bold")
                    ax.text(c+.5, 1-r+.14, desc_grid[r, c],
                            ha="center", fontsize=7, color=TEXT_DIM)

            ax.set_xlim(0, 2); ax.set_ylim(0, 2)
            ax.set_xticks([.5, 1.5])
            ax.set_xticklabels(["Tahmin:\nHayır", "Tahmin:\nEvet"], fontsize=7.5)
            ax.set_yticks([.5, 1.5])
            ax.set_yticklabels(["Gerçek:\nEvet", "Gerçek:\nHayır"], fontsize=7.5)
            ax.tick_params(length=0)
            for sp in ax.spines.values(): sp.set_visible(False)
            ax.set_facecolor(PANEL)

            tpr_v = tp/(tp+fn); fpr_v = fp/(fp+tn); fnr_v = fn/(fn+tp)
            ax.set_title(f"{isim}\nTPR={tpr_v:.2f}  FPR={fpr_v:.2f}  FNR={fnr_v:.2f}",
                         fontsize=8.5, fontweight="bold", color=col, pad=6)

        for idx in range(n, len(axes_flat)):
            axes_flat[idx].set_visible(False)

        self._embed_fig(fig, self.tab_cm)

    # ── Feature Importance — Scrollable, tüm 9 model görünür ─────────────────
    def _draw_fi(self):
        self._clear_tab(self.tab_fi)
        features = self.sonuclar["_meta"]["features"]

        # Hangi paneller çizilecek?
        fi_items = []

        # 1) Lojistik Regresyon — |katsayı|
        lr   = self.sonuclar["Lojistik Regresyon"]["model"]
        coef = pd.Series(np.abs(lr.coef_[0]), index=features).sort_values()
        fi_items.append(("Lojistik Regresyon", coef, "|Katsayı|"))

        # 2-9) Geri kalanlar — feature_importances_ varsa
        order = ["Random Forest", "Gradient Boosting", "Hist Gradient Boost",
                 "Decision Tree", "Extra Trees", "KNN (k=5)", "SVM", "Naive Bayes"]
        for isim in order:
            model = self.sonuclar[isim]["model"]
            if hasattr(model, "feature_importances_"):
                fi = pd.Series(model.feature_importances_, index=features).sort_values()
                fi_items.append((isim, fi, "Önem Skoru"))
            else:
                fi_items.append((isim, None, "—"))

        # ScrollableFrame
        scroll = ScrollableFrame(self.tab_fi)
        scroll.pack(fill="both", expand=True)

        COLS    = 3
        n_items = len(fi_items)
        n_rows  = (n_items + COLS - 1) // COLS
        panel_h = 4.4

        fig, axes = plt.subplots(n_rows, COLS,
                                  figsize=(15, n_rows * panel_h), facecolor=BG)
        fig.subplots_adjust(left=.14, right=.97, top=.97,
                            bottom=.01, wspace=.55, hspace=.70)

        # axes her zaman 2-D değil; düzleştir
        if n_rows == 1 and COLS == 1:
            axes_flat = [axes]
        elif n_rows == 1:
            axes_flat = list(axes)
        else:
            axes_flat = list(axes.flatten())

        for idx, (isim, data, unit) in enumerate(fi_items):
            ax  = axes_flat[idx]
            col = MODEL_COLORS.get(isim, TEXT_MID)
            ax.set_facecolor(PANEL)
            for sp in ax.spines.values():
                sp.set_color(BORDER)

            if data is not None:
                ax.barh(data.index, data.values,
                        color=col, alpha=0.85, edgecolor=BORDER, linewidth=0.4)
                mx = data.max()
                for i, val in enumerate(data.values):
                    label = f"{val*100:.1f}%" if unit == "Önem Skoru" else f"{val:.3f}"
                    ax.text(val + mx*0.02, i, label,
                            va="center", fontsize=6, color=TEXT_DIM)
                ax.set_xlim(0, mx * 1.38)
                ax.set_xlabel(unit, fontsize=8)
            else:
                ax.text(.5, .5, "Bu model için\nfeature importance\ndesteği yok",
                        ha="center", va="center", transform=ax.transAxes,
                        color=TEXT_DIM, fontsize=9)
                ax.set_xticks([]); ax.set_yticks([])

            ax.set_title(isim, fontweight="bold", pad=7, fontsize=9.5, color=col)

        for idx in range(n_items, len(axes_flat)):
            axes_flat[idx].set_visible(False)

        # DPI × figsize yüksekliği = piksel cinsinden gerçek boyut
        dpi    = fig.get_dpi()
        fig_px = int(n_rows * panel_h * dpi)
        self._embed_fig(fig, scroll.inner, fixed_h=fig_px)

    # ── Performans Özeti ──────────────────────────────────────────────────────
    def _draw_perf(self):
        self._clear_tab(self.tab_perf)
        model_names = [k for k in self.sonuclar if k != "_meta"]
        n_models    = len(model_names)

        scroll = ScrollableFrame(self.tab_perf)
        scroll.pack(fill="both", expand=True)

        # ────────────────────────────────────────────────
        # Bölüm 1 — Bar grafik: Doğruluk · Hassasiyet · Recall · F1
        # ────────────────────────────────────────────────
        self._section_label(scroll.inner, "Doğruluk · Hassasiyet · Recall · F1")

        metrics = ["Doğruluk", "Hassasiyet", "Recall", "F1"]
        bar_w   = 0.075
        x       = np.arange(len(metrics))

        fig1, ax1 = plt.subplots(figsize=(14, 4.6), facecolor=BG)
        fig1.subplots_adjust(left=.06, right=.98, top=.88, bottom=.14)

        for i, isim in enumerate(model_names):
            d   = self.sonuclar[isim]
            rep = d["report"]
            vals = [
                d["acc"],
                rep["weighted avg"]["precision"],
                rep["weighted avg"]["recall"],
                rep["weighted avg"]["f1-score"],
            ]
            offset = (i - n_models / 2 + 0.5) * bar_w
            bars = ax1.bar(x + offset, [v*100 for v in vals],
                           bar_w * 0.9, label=isim,
                           color=MODEL_COLORS[isim], alpha=0.88,
                           edgecolor=BORDER, linewidth=0.4)
            for bar, val in zip(bars, vals):
                ax1.text(bar.get_x() + bar.get_width()/2,
                         bar.get_height() + 0.3,
                         f"{val*100:.1f}", ha="center", va="bottom",
                         fontsize=5.5, color=TEXT_DIM, rotation=90)

        ax1.set_xticks(x)
        ax1.set_xticklabels(metrics, fontsize=10)
        ax1.set_ylabel("%")
        ax1.set_ylim(50, 105)
        ax1.set_title("Model Performans Karşılaştırması", fontsize=11, fontweight="bold", pad=10)
        ax1.legend(loc="upper right", fontsize=7, ncol=3)
        ax1.set_facecolor(PANEL)
        self._embed_fig(fig1, scroll.inner, fixed_h=int(4.6 * fig1.get_dpi()))

        # ────────────────────────────────────────────────
        # Bölüm 2 — AUC Çubuk Grafiği
        # ────────────────────────────────────────────────
        self._section_label(scroll.inner, "AUC Karşılaştırması — Eşikten Bağımsız Ayırt Gücü")

        auc_vals    = [self.sonuclar[m]["auc"] for m in model_names]
        sorted_idx  = np.argsort(auc_vals)[::-1]
        s_names     = [model_names[i] for i in sorted_idx]
        s_aucs      = [auc_vals[i]    for i in sorted_idx]
        s_cols      = [MODEL_COLORS[model_names[i]] for i in sorted_idx]

        fig2, ax2 = plt.subplots(figsize=(14, 3.8), facecolor=BG)
        fig2.subplots_adjust(left=.06, right=.97, top=.84, bottom=.24)

        bars2 = ax2.bar(range(n_models), [v*100 for v in s_aucs],
                        color=s_cols, alpha=0.88,
                        edgecolor=BORDER, linewidth=0.4, width=0.55)
        ax2.axhline(50, color=BORDER, lw=1.2, ls="--", label="Rastgele tahmin (AUC=0.50)")
        for bar, val in zip(bars2, s_aucs):
            ax2.text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + 0.3,
                     f"{val:.3f}", ha="center", va="bottom",
                     fontsize=9, color=TEXT, fontweight="bold")

        ax2.set_xticks(range(n_models))
        ax2.set_xticklabels(s_names, fontsize=8.5, rotation=15, ha="right")
        ax2.set_ylabel("AUC × 100")
        ax2.set_ylim(45, 105)
        ax2.set_title("AUC Skoru — Yüksekten Düşüğe Sıralı", fontsize=11,
                      fontweight="bold", pad=8)
        ax2.set_facecolor(PANEL)
        ax2.legend(fontsize=8)
        self._embed_fig(fig2, scroll.inner, fixed_h=int(3.8 * fig2.get_dpi()))

        # ────────────────────────────────────────────────
        # Bölüm 3 — Özet Tablo (AUC'a göre sıralı, tk widget)
        # ────────────────────────────────────────────────
        self._section_label(scroll.inner, "Özet Tablo — AUC Sıralaması")

        tbl_outer = tk.Frame(scroll.inner, bg=BORDER,
                             highlightthickness=0, bd=0)
        tbl_outer.pack(fill="x", padx=14, pady=(4, 10))

        col_labels = ["Algoritma", "Doğruluk", "AUC", "Hassasiyet", "Recall", "F1"]
        col_w_ch   = [22, 10, 9, 12, 9, 9]

        hdr = tk.Frame(tbl_outer, bg=PANEL, highlightthickness=0, bd=0)
        hdr.pack(fill="x")
        for h, w in zip(col_labels, col_w_ch):
            tk.Label(hdr, text=h, bg=PANEL, fg=TEXT_DIM,
                     font=("Segoe UI", 8, "bold"), width=w,
                     anchor="center").pack(side="left", padx=3, pady=7)

        sorted_by_auc = sorted(model_names,
                               key=lambda m: self.sonuclar[m]["auc"], reverse=True)
        for ri, isim in enumerate(sorted_by_auc):
            d   = self.sonuclar[isim]
            rep = d["report"]
            rbg = CARD if ri % 2 == 0 else CARD2
            row = tk.Frame(tbl_outer, bg=rbg, highlightthickness=0, bd=0)
            row.pack(fill="x")

            cells = [
                (isim,                                          MODEL_COLORS[isim], "bold"),
                (f"%{d['acc']*100:.2f}",                        TEXT, "normal"),
                (f"{d['auc']:.3f}",                             ACCENT, "bold"),
                (f"{rep['weighted avg']['precision']:.3f}",     TEXT, "normal"),
                (f"{rep['weighted avg']['recall']:.3f}",        TEXT, "normal"),
                (f"{rep['weighted avg']['f1-score']:.3f}",      TEXT, "normal"),
            ]
            for (txt, fg, wt), w in zip(cells, col_w_ch):
                tk.Label(row, text=txt, bg=rbg, fg=fg,
                         font=("Segoe UI", 8, wt), width=w,
                         anchor="center").pack(side="left", padx=3, pady=5)

        # ────────────────────────────────────────────────
        # Bölüm 4 — Metrik Sözlüğü
        # ────────────────────────────────────────────────
        self._section_label(scroll.inner, "Metrik Sözlüğü — Ne anlama geliyor?")

        ACCENT_COLORS = [ACCENT, GREEN, ORANGE, PURPLE, "#f0a500"]
        grid = tk.Frame(scroll.inner, bg=BG, highlightthickness=0, bd=0)
        grid.pack(fill="x", padx=14, pady=(4, 14))
        grid.columnconfigure(0, weight=1)
        grid.columnconfigure(1, weight=1)

        for idx, (key, (title, desc)) in enumerate(METRIC_INFO.items()):
            card = tk.Frame(grid, bg=CARD,
                            highlightthickness=1, highlightbackground=BORDER, bd=0)
            card.grid(row=idx//2, column=idx%2, padx=6, pady=6, sticky="nsew")

            ac = ACCENT_COLORS[idx % len(ACCENT_COLORS)]
            tk.Frame(card, bg=ac, height=3, highlightthickness=0, bd=0).pack(fill="x")

            inner = tk.Frame(card, bg=CARD, highlightthickness=0, bd=0)
            inner.pack(fill="both", padx=14, pady=10)
            tk.Label(inner, text=title, bg=CARD, fg=TEXT,
                     font=("Segoe UI", 10, "bold"), anchor="w").pack(anchor="w")
            tk.Label(inner, text=desc, bg=CARD, fg=TEXT_MID,
                     font=("Segoe UI", 8), anchor="w", justify="left",
                     wraplength=520).pack(anchor="w", pady=(6, 0))

        tk.Frame(scroll.inner, bg=BG, height=20, highlightthickness=0, bd=0).pack(fill="x")

    # ── Yardımcı bölüm başlığı ────────────────────────────────────────────────
    @staticmethod
    def _section_label(parent, text):
        bar = tk.Frame(parent, bg=CARD, highlightthickness=0, bd=0, height=36)
        bar.pack(fill="x", pady=(6, 0))
        bar.pack_propagate(False)
        tk.Label(bar, text=f"  {text}", bg=CARD, fg=TEXT_MID,
                 font=("Segoe UI", 9, "bold")).pack(side="left", padx=14, pady=8)


# ── Giriş noktası ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = App()
    app.mainloop()