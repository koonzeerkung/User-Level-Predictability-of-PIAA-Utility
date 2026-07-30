#!/usr/bin/env python3
"""GUI to merge {genre}_c_features.csv with a selectable label file and sort by feature."""

import glob
import os
import tkinter as tk
from tkinter import ttk, messagebox

import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
GENRES = ["art", "fashion", "scenery"]


class MergeApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Feature/Label Merge & Sort")
        self.geometry("1100x600")

        self.merged_df = None

        self._build_controls()
        self._build_table()

    # ---------- UI construction ----------

    def _build_controls(self):
        frame = ttk.Frame(self, padding=8)
        frame.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(frame, text="Genre:").grid(row=0, column=0, sticky="w")
        self.genre_var = tk.StringVar(value=GENRES[0])
        genre_combo = ttk.Combobox(
            frame, textvariable=self.genre_var, values=GENRES, state="readonly", width=12
        )
        genre_combo.grid(row=0, column=1, padx=(0, 16))
        genre_combo.bind("<<ComboboxSelected>>", lambda e: self._refresh_label_files())

        ttk.Label(frame, text="Label file:").grid(row=0, column=2, sticky="w")
        self.label_var = tk.StringVar()
        self.label_combo = ttk.Combobox(
            frame, textvariable=self.label_var, values=[], state="readonly", width=30
        )
        self.label_combo.grid(row=0, column=3, padx=(0, 16))

        merge_btn = ttk.Button(frame, text="Merge", command=self._on_merge)
        merge_btn.grid(row=0, column=4, padx=(0, 16))

        ttk.Label(frame, text="Sort by:").grid(row=0, column=5, sticky="w")
        self.sort_var = tk.StringVar()
        self.sort_combo = ttk.Combobox(
            frame, textvariable=self.sort_var, values=[], state="readonly", width=22
        )
        self.sort_combo.grid(row=0, column=6, padx=(0, 8))
        self.sort_combo.bind("<<ComboboxSelected>>", lambda e: self._apply_sort())

        self.order_var = tk.StringVar(value="ascending")
        order_combo = ttk.Combobox(
            frame,
            textvariable=self.order_var,
            values=["ascending", "descending"],
            state="readonly",
            width=10,
        )
        order_combo.grid(row=0, column=7, padx=(0, 16))
        order_combo.bind("<<ComboboxSelected>>", lambda e: self._apply_sort())

        export_btn = ttk.Button(frame, text="Export CSV", command=self._on_export)
        export_btn.grid(row=0, column=8)

        self.status_var = tk.StringVar(value="Pick genre + label file, then Merge.")
        ttk.Label(self, textvariable=self.status_var, padding=(8, 0)).pack(
            side=tk.TOP, fill=tk.X
        )

        self._refresh_label_files()

    def _build_table(self):
        table_frame = ttk.Frame(self)
        table_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.tree = ttk.Treeview(table_frame, show="headings")
        vsb = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        hsb = ttk.Scrollbar(table_frame, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)

        self.tree.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")

        table_frame.rowconfigure(0, weight=1)
        table_frame.columnconfigure(0, weight=1)

    # ---------- data logic ----------

    def _refresh_label_files(self):
        genre = self.genre_var.get()
        label_dir = os.path.join(BASE_DIR, "label", genre)
        files = sorted(glob.glob(os.path.join(label_dir, "*.csv")))
        names = [os.path.basename(f) for f in files]
        self.label_combo.configure(values=names)
        if names:
            self.label_var.set(names[0])
        else:
            self.label_var.set("")

    def _on_merge(self):
        genre = self.genre_var.get()
        label_name = self.label_var.get()
        if not label_name:
            messagebox.showerror("Error", f"No label files found for genre '{genre}'.")
            return

        feat_path = os.path.join(BASE_DIR, f"{genre}_c_features.csv")
        label_path = os.path.join(BASE_DIR, "label", genre, label_name)

        if not os.path.exists(feat_path):
            messagebox.showerror("Error", f"Missing feature file: {feat_path}")
            return

        try:
            feat_df = pd.read_csv(feat_path)
            label_df = pd.read_csv(label_path)
            merged = feat_df.merge(
                label_df, left_on="user_id", right_on="uid", how="inner"
            )
        except Exception as exc:
            messagebox.showerror("Merge failed", str(exc))
            return

        merged = merged.drop(columns=["uid"])
        merged = merged.drop(columns=[c for c in merged.columns if c.startswith("pic_")])

        cols = list(merged.columns)
        cols.remove("label")
        cols.insert(5, "label")
        merged = merged[cols]

        cols = list(merged.columns)
        giaa_col = next(c for c in cols if c.startswith("GIAA_"))
        cols.remove(giaa_col)
        cols.insert(9, giaa_col)
        merged = merged[cols]

        self.merged_df = merged
        self.feat_columns = list(feat_df.columns)

        sortable_cols = list(merged.columns)
        self.sort_combo.configure(values=sortable_cols)
        if sortable_cols:
            self.sort_var.set(sortable_cols[0])

        self._render_table(merged)
        self.status_var.set(
            f"Merged {len(feat_df)} feature rows with {len(label_df)} label rows "
            f"-> {len(merged)} matched rows."
        )

    def _apply_sort(self):
        if self.merged_df is None:
            return
        col = self.sort_var.get()
        if not col:
            return
        ascending = self.order_var.get() == "ascending"
        sorted_df = self.merged_df.sort_values(by=col, ascending=ascending)
        self._render_table(sorted_df)

    def _render_table(self, df):
        self.tree.delete(*self.tree.get_children())
        self.tree["columns"] = list(df.columns)
        for col in df.columns:
            self.tree.heading(col, text=col)
            width = max(80, len(col) * 8 + 16)
            self.tree.column(col, width=width, anchor="center", stretch=False)

        self.tree.tag_configure("label_a", background="#fff3a3")

        for _, row in df.iterrows():
            tags = ("label_a",) if row.get("label") == "A" else ()
            self.tree.insert("", tk.END, values=list(row), tags=tags)

    def _on_export(self):
        if self.merged_df is None:
            messagebox.showerror("Error", "Nothing to export yet. Merge first.")
            return
        genre = self.genre_var.get()
        label_name = os.path.splitext(self.label_var.get())[0]
        out_path = os.path.join(BASE_DIR, f"{genre}_merged_{label_name}.csv")

        col = self.sort_var.get()
        df = self.merged_df
        if col:
            df = df.sort_values(by=col, ascending=self.order_var.get() == "ascending")

        df.to_csv(out_path, index=False)
        self.status_var.set(f"Exported to {out_path}")


if __name__ == "__main__":
    app = MergeApp()
    app.mainloop()
