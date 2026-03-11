import pandas as pd
import missingno as msno
import seaborn as sns
import matplotlib
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.io as pio
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QPushButton,
    QSizePolicy, QStackedWidget, QTableWidget, QTableWidgetItem, QHeaderView,
    QTextEdit, QVBoxLayout, QWidget, QFileDialog
)
from PySide6.QtCore import QFile, Qt
from PySide6.QtUiTools import QUiLoader
from PySide6.QtWebEngineWidgets import QWebEngineView
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from pathlib import Path
from typeguard import typechecked
from datetime import datetime
from ..profiling.statistics import fetch_statistics, get_categorical_features, get_numeric_features
from ..utils.load_data import load_dataset
# from ..utils.missing_data_generation import multivariate_md_generation
from ..profiling.models import DatasetStatistics

matplotlib.use("QtAgg")

@typechecked
def fit_table_to_contents(table) -> None:
    table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

    policy = table.sizePolicy()
    policy.setVerticalPolicy(QSizePolicy.Policy.Fixed)
    policy.setHorizontalPolicy(QSizePolicy.Policy.Expanding)
    table.setSizePolicy(policy)

    total_height = table.horizontalHeader().height()
    for i in range(table.rowCount()):
        total_height += table.rowHeight(i)

    table.setFixedHeight(total_height + 2)

@typechecked
def scroll_to_widget(scroll_area, widget: QWidget) -> None:
    pos = widget.mapTo(scroll_area.widget(), widget.rect().topLeft())
    scroll_area.verticalScrollBar().setValue(pos.y())

@typechecked
def _make_canvas(fig: plt.Figure, height: int = 300) -> FigureCanvas:
    """Helper to create, size, and draw a FigureCanvas from a figure."""
    canvas = FigureCanvas(fig)
    canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
    canvas.setFixedHeight(height)
    canvas.draw()
    plt.close(fig)
    return canvas

@typechecked
def _make_plotly_widget(fig) -> QWebEngineView:
    html = pio.to_html(fig, include_plotlyjs="cdn", full_html=True)
    view = QWebEngineView()
    view.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
    view.setMinimumHeight(400)

    def on_load_finished():
        view.page().runJavaScript(
            "document.documentElement.scrollHeight",
            lambda height: view.setMinimumHeight(max(400, int(height)))
        )

    view.loadFinished.connect(on_load_finished)
    view.setHtml(html)
    return view

def _make_note_button(window: QWidget, current_fig: list) -> QPushButton:
    btn = QPushButton("Add to Data Card")

    def open_note_dialog():
        if current_fig[0] is None:
            return

        dialog = QDialog(window)
        dialog.setWindowTitle("Explanation for Data Card")
        dialog.setMinimumWidth(400)

        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel("Explanation:"))
        text_edit = QTextEdit()
        text_edit.setPlaceholderText("Write your explanation here...")
        text_edit.setMinimumHeight(120)
        layout.addWidget(text_edit)

        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        layout.addWidget(buttons)

        def save():
            note = text_edit.toPlainText().strip()
            if not note:
                return

            save_dir = Path("notes")
            save_dir.mkdir(exist_ok=True)

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

            explanation_path = save_dir / f"note_{timestamp}.txt"
            explanation_path.write_text(note)

            img_path = save_dir / f"plot_{timestamp}.png"
            current_fig[0].write_image(str(img_path), format="png", scale=2)

            print(f"Saved note: {explanation_path}")
            print(f"Saved plot: {img_path}")
            dialog.accept()

        buttons.accepted.connect(save)
        buttons.rejected.connect(dialog.reject)
        dialog.exec()

    btn.clicked.connect(open_note_dialog)
    return btn

@typechecked
def open_dataset_dialog(window):
    file_path, _ = QFileDialog.getOpenFileName(
        window,
        "Select a Dataset",
        "",
        "Data Files (*.csv);"
    )

    if file_path:  # user didn't cancel
        dataset = load_dataset(file_path)
        return dataset
    return None

@typechecked
def clear_layout(layout) -> None:
    """Recursively remove and delete all items from a layout."""
    while layout.count():
        item = layout.takeAt(0)
        widget = item.widget()
        if widget is not None:
            widget.deleteLater()
        elif item.layout() is not None:
            clear_layout(item.layout())

@typechecked
def link_navigation_buttons(window: QWidget) -> None:
    window.overview.clicked.connect(
        lambda: scroll_to_widget(window.data_profiling_scroll_area, window.overview_label)
    )
    window.features.clicked.connect(
        lambda: scroll_to_widget(window.data_profiling_scroll_area, window.features_label)
    )

    window.interactions.clicked.connect(
        lambda: scroll_to_widget(window.data_profiling_scroll_area, window.interactions_label)
    )

    window.correlations.clicked.connect(
        lambda: scroll_to_widget(window.data_profiling_scroll_area, window.correlations_label)
    )

    window.missing_data.clicked.connect(
        lambda: scroll_to_widget(window.data_profiling_scroll_area, window.missing_data_label)
    )

    window.samples.clicked.connect(
        lambda: scroll_to_widget(window.data_profiling_scroll_area, window.samples_label)
    )

    window.duplicate_rows.clicked.connect(
        lambda: scroll_to_widget(window.data_profiling_scroll_area, window.duplicate_rows_label)
    )

@typechecked
def setup_overview(window: QWidget, statistics: DatasetStatistics) -> None:
    window.statistics_table.setColumnCount(2)
    window.statistics_table.setHorizontalHeaderLabels(["Statistic", "Value"])
    window.statistics_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    window.insights_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)

    stats_data = [
        ("Number of features", str(statistics.n_features)),
        ("Number of samples", str(statistics.n_rows)),
        ("Missing cells", str(statistics.missing_values_count)),
        ("Missing cells (%)", str(round(statistics.missing_values_percentage,3))),
    ]

    window.statistics_table.setRowCount(len(stats_data))
    for row, (stat, value) in enumerate(stats_data):
        window.statistics_table.setItem(row, 0, QTableWidgetItem(stat))
        window.statistics_table.setItem(row, 1, QTableWidgetItem(value))

    window.statistics_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    fit_table_to_contents(window.statistics_table)
    window.insights_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    fit_table_to_contents(window.insights_table)

@typechecked
def setup_features(window: QWidget, statistics: DatasetStatistics) -> None:
    clear_layout(window.features_layout)

    feature_data: dict = {}
    for feature, ftype in statistics.feature_types.items():
        feature_data[feature] = {
            "type": ftype,
            "missing_count": statistics.missing_values_count_per_feature[feature],
            "missing_percentage": round(statistics.missing_values_percentage_per_feature[feature], 2),
        }

    if statistics.numeric_summary is not None:
        for feature, summary in statistics.numeric_summary.items():
            feature_data[feature].update({
                "mean": round(summary["mean"], 3),
                "std":  round(summary["std"],  3),
                "min":  round(summary["min"],  3),
                "25%":  round(summary["25%"],  3),
                "50%":  round(summary["50%"],  3),
                "75%":  round(summary["75%"],  3),
                "max":  round(summary["max"],  3),
            })

    if statistics.categorical_summary is not None:
        for feature, summary in statistics.categorical_summary.items():
            feature_data[feature].update({
                "Mode":     summary["Mode"],
                "Distinct": summary["Distinct"],
            })

    for feature, data in feature_data.items():
        label = QLabel(f"{feature} ({data["type"]})")
        label.setStyleSheet("font-size: 14px; font-weight: bold;")
        window.features_layout.addWidget(label)

        feature_table = QTableWidget()
        feature_table.setColumnCount(2)
        feature_table.setHorizontalHeaderLabels(["Statistic", "Value"])
        feature_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        feature_stats = [
            ("Missing count", str(data["missing_count"])),
            ("Missing percentage", str(data["missing_percentage"]))
        ]
        if "mean" in data.keys():
            feature_stats.extend([
                ("Mean", str(data["mean"])),
                ("Std", str(data["std"])),
                ("Min", str(data["min"])),
                ("25%", str(data["25%"])),
                ("50%", str(data["50%"])),
                ("75%", str(data["75%"])),
                ("Max", str(data["max"]))
            ])
        else:
            feature_stats.extend([
                ("Mode", str(data["Mode"])),
                ("Distinct", str(data["Distinct"]))
            ])

        feature_table.setRowCount(len(feature_stats))
        for row, (stat, value) in enumerate(feature_stats):
            feature_table.setItem(row, 0, QTableWidgetItem(stat))
            feature_table.setItem(row, 1, QTableWidgetItem(value))

        feature_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        feature_table.verticalHeader().setVisible(False)

        fit_table_to_contents(feature_table)

        window.features_layout.addWidget(feature_table, alignment=Qt.AlignTop)

@typechecked
def setup_missing_data_visualizations(window: QWidget, df: pd.DataFrame) -> None:
    clear_layout(window.md_matrix_layout)
    clear_layout(window.md_bar_layout)
    clear_layout(window.md_heatmap_layout)
    clear_layout(window.md_dendrogram_layout)

    if df.isnull().sum().sum() == 0:
        missing_data_layouts = [window.md_matrix_layout,
                                window.md_bar_layout,
                                window.md_heatmap_layout,
                                window.md_dendrogram_layout]
        for layout in missing_data_layouts:
            layout.addWidget(QLabel("No missing data found."))
        return

    def create_missingno_widget(plot_type: str) -> FigureCanvas:
        fig, ax = plt.subplots()

        if plot_type == "matrix":
            msno.matrix(df, ax=ax, fontsize=8)
        elif plot_type == "bar":
            msno.bar(df, ax=ax, fontsize=8)
        elif plot_type == "heatmap":
            msno.heatmap(df, ax=ax, fontsize=8)
        elif plot_type == "dendrogram":
            msno.dendrogram(df, ax=ax, fontsize=8)

        fig.tight_layout(pad=4.0)

        return _make_canvas(fig)

    window.md_matrix_layout.addWidget(create_missingno_widget("matrix"))
    window.md_bar_layout.addWidget(create_missingno_widget("bar"))
    window.md_heatmap_layout.addWidget(create_missingno_widget("heatmap"))
    window.md_dendrogram_layout.addWidget(create_missingno_widget("dendrogram"))

@typechecked
def setup_interactions(window: QWidget, df: pd.DataFrame) -> None:
    clear_layout(window.interactions_layout)

    layout = window.interactions_layout

    # ── Dropdowns row ─────────────────────────────────────────────
    controls = QHBoxLayout()

    label1 = QLabel("Feature 1:")
    combo1 = QComboBox()
    combo1.addItems(df.columns.tolist())

    label2 = QLabel("Feature 2:")
    combo2 = QComboBox()
    combo2.addItems(df.columns.tolist())
    combo2.setCurrentIndex(1)  # default to second feature

    controls.addWidget(label1)
    controls.addWidget(combo1)
    controls.addWidget(label2)
    controls.addWidget(combo2)

    controls_widget = QWidget()
    controls_widget.setLayout(controls)
    layout.addWidget(controls_widget)

    # ── Plot area ─────────────────────────────────────────────────
    canvas_container = QVBoxLayout()
    canvas_widget = QWidget()
    canvas_widget.setLayout(canvas_container)
    layout.addWidget(canvas_widget)

    # Store canvas reference so we can replace it
    current_canvas = [None]

    def update_plot():
        feature1 = combo1.currentText()
        feature2 = combo2.currentText()

        # Clear previous canvas
        if current_canvas[0] is not None:
            current_canvas[0].deleteLater()

        fig, ax = plt.subplots()

        ax.scatter(df[feature1], df[feature2], alpha=0.5)
        ax.set_xlabel(feature1)
        ax.set_ylabel(feature2)
        fig.tight_layout(pad=4.0)

        canvas = _make_canvas(fig)
        canvas_container.addWidget(canvas)
        current_canvas[0] = canvas

    # Connect dropdowns to update
    combo1.currentIndexChanged.connect(update_plot)
    combo2.currentIndexChanged.connect(update_plot)
    update_plot()

@typechecked
def setup_correlation(window: QWidget, df: pd.DataFrame) -> None:
    clear_layout(window.correlations_layout)

    fig, ax = plt.subplots()
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm",
                fmt=".2f", linewidths=0.5, ax=ax)
    fig.tight_layout(pad=4.0)
    window.correlations_layout.addWidget(_make_canvas(fig))

@typechecked
def setup_samples(window: QWidget, df: pd.DataFrame) -> None:
    clear_layout(window.samples_layout)

    label = QLabel("First 10 samples of the dataset:")
    label.setStyleSheet("font-size: 12px; font-weight: bold;")
    window.samples_layout.addWidget(label)

    samples = df.head(10)
    samples_table = QTableWidget()
    samples_table.setColumnCount(len(samples.columns))
    samples_table.setHorizontalHeaderLabels(samples.columns)
    samples_table.setRowCount(len(samples))
    for row in range(len(samples)):
        for col in range(len(samples.columns)):
            samples_table.setItem(row, col, QTableWidgetItem(str(samples.iat[row, col])))
    samples_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    samples_table.verticalHeader().setVisible(False)
    fit_table_to_contents(samples_table)
    window.samples_layout.addWidget(samples_table)

@typechecked
def setup_duplicate_rows(window: QWidget, df: pd.DataFrame) -> None:
    clear_layout(window.duplicate_rows_layout)

    label = QLabel("Duplicate rows in the dataset:")
    label.setStyleSheet("font-size: 12px; font-weight: bold;")
    window.duplicate_rows_layout.addWidget(label)
    duplicates = df[df.duplicated()]
    if duplicates.empty:
        window.duplicate_rows_layout.addWidget(QLabel("No duplicate rows found."))
    else:
        duplicates_table = QTableWidget()
        duplicates_table.setColumnCount(len(duplicates.columns))
        duplicates_table.setHorizontalHeaderLabels(duplicates.columns)
        duplicates_table.setRowCount(len(duplicates))
        for row in range(len(duplicates)):
            for col in range(len(duplicates.columns)):
                duplicates_table.setItem(row, col, QTableWidgetItem(str(duplicates.iat[row, col])))
        duplicates_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        duplicates_table.verticalHeader().setVisible(False)
        fit_table_to_contents(duplicates_table)
        window.duplicate_rows_layout.addWidget(duplicates_table)

@typechecked
def setup_visualisation(window: QWidget, df: pd.DataFrame) -> None:
    clear_layout(window.visualisation_layout)

    numeric_cols = get_numeric_features(df)
    categorical_cols = get_categorical_features(df)

    # ── Main layout ───────────────────────────────────────────────
    controls_widget = QWidget()
    controls_layout = QHBoxLayout(controls_widget)

    # ── Plot type selector ────────────────────────────────────────
    controls_layout.addWidget(QLabel("Plot:"))
    plot_combo = QComboBox()
    plot_combo.addItems(["Scatter Plot", "Histogram", "Box Plot", "Bar Chart"])
    controls_layout.addWidget(plot_combo)

    # ── Parameter controls ────────────────────────────────────────
    param_stack = QStackedWidget()

    # Scatter Plot
    scatter_widget = QWidget()
    scatter_layout = QHBoxLayout(scatter_widget)
    scatter_layout.addWidget(QLabel("X:"))
    scatter_x = QComboBox()
    scatter_x.addItems(numeric_cols)
    scatter_layout.addWidget(scatter_x)
    scatter_layout.addWidget(QLabel("Y:"))
    scatter_y = QComboBox()
    scatter_y.addItems(numeric_cols)
    scatter_y.setCurrentIndex(1 if len(numeric_cols) > 1 else 0)
    scatter_layout.addWidget(scatter_y)
    # Optional: color by categorical
    scatter_layout.addWidget(QLabel("Color by:"))
    scatter_color = QComboBox()
    scatter_color.addItems(["None"] + categorical_cols)
    scatter_layout.addWidget(scatter_color)
    param_stack.addWidget(scatter_widget)   # index 0

    # Histogram
    hist_widget = QWidget()
    hist_layout = QHBoxLayout(hist_widget)
    hist_layout.addWidget(QLabel("Column:"))
    hist_col = QComboBox()
    hist_col.addItems(numeric_cols)
    hist_layout.addWidget(hist_col)
    # Optional: color by categorical
    hist_layout.addWidget(QLabel("Color by:"))
    hist_color = QComboBox()
    hist_color.addItems(["None"] + categorical_cols)
    hist_layout.addWidget(hist_color)
    param_stack.addWidget(hist_widget)      # index 1

    # Box Plot
    box_widget = QWidget()
    box_layout = QHBoxLayout(box_widget)
    box_layout.addWidget(QLabel("Column:"))
    box_col = QComboBox()
    box_col.addItems(numeric_cols)
    box_layout.addWidget(box_col)
    box_layout.addWidget(QLabel("Group by:"))
    box_group = QComboBox()
    box_group.addItems(["None"] + categorical_cols)
    box_layout.addWidget(box_group)
    param_stack.addWidget(box_widget)       # index 2

    # Bar Chart
    bar_widget = QWidget()
    bar_layout = QHBoxLayout(bar_widget)
    bar_layout.addWidget(QLabel("Column:"))
    bar_col = QComboBox()
    bar_col.addItems(categorical_cols)
    bar_layout.addWidget(bar_col)
    param_stack.addWidget(bar_widget)       # index 3

    controls_layout.addWidget(param_stack)

    # ── Canvas area ───────────────────────────────────────────────
    canvas_container = QVBoxLayout()
    canvas_holder = QWidget()
    canvas_holder.setLayout(canvas_container)
    canvas_holder.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
    current_view = [None]
    current_fig = [None]

    def update_plot() -> None:
        if current_view[0] is not None:
            current_view[0].deleteLater()
            current_view[0] = None

        plot_type = plot_combo.currentText()
        color_col = None

        if plot_type == "Scatter Plot":
            color = scatter_color.currentText()
            color_col = color if color != "None" else None
            fig = px.scatter(
                df,
                x=scatter_x.currentText(),
                y=scatter_y.currentText(),
                color=color_col,
                opacity=0.5,
            )

        elif plot_type == "Histogram":
            color = hist_color.currentText()
            color_col = color if color != "None" else None
            fig = px.histogram(
                df,
                x=hist_col.currentText(),
                color=color_col,
                nbins=20,
                barmode="overlay",
            )

        elif plot_type == "Box Plot":
            group = box_group.currentText()
            fig = px.box(
                df,
                y=box_col.currentText(),
                x=group if group != "None" else None,
            )

        elif plot_type == "Bar Chart":
            counts = df[bar_col.currentText()].value_counts().reset_index()
            counts.columns = [bar_col.currentText(), "Count"]
            fig = px.bar(
                counts,
                x=bar_col.currentText(),
                y="Count",
            )

        if plot_type in ["Scatter Plot", "Histogram", "Box Plot", "Bar Chart"]:
            current_fig[0] = fig

            view = _make_plotly_widget(fig)
            canvas_container.addWidget(view)
            current_view[0] = view

    # ── Connect signals ───────────────────────────────────────────
    plot_combo.currentIndexChanged.connect(param_stack.setCurrentIndex)
    plot_combo.currentIndexChanged.connect(update_plot)
    scatter_x.currentIndexChanged.connect(update_plot)
    scatter_y.currentIndexChanged.connect(update_plot)
    scatter_color.currentIndexChanged.connect(update_plot)
    hist_col.currentIndexChanged.connect(update_plot)
    hist_color.currentIndexChanged.connect(update_plot)
    box_col.currentIndexChanged.connect(update_plot)
    box_group.currentIndexChanged.connect(update_plot)
    bar_col.currentIndexChanged.connect(update_plot)

    # ── Bottom bar with note button ───────────────────────────────
    bottom_bar = QWidget()
    bottom_layout = QHBoxLayout(bottom_bar)
    bottom_layout.addStretch()
    note_btn = _make_note_button(window, current_fig)
    bottom_layout.addWidget(note_btn)

    window.visualisation_layout.addWidget(controls_widget)
    window.visualisation_layout.addWidget(canvas_holder, stretch=1)
    window.visualisation_layout.addWidget(bottom_bar)

    canvas_holder.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    update_plot()


@typechecked
def make_interface() -> None:
    app = QApplication([])

    plt.rcParams.update({"font.size": 8})

    # Load the .ui file
    loader = QUiLoader()
    ui_path = Path(__file__).parent.parent / "resources" / "UI" / "gui.ui"
    file = QFile(str(ui_path))
    file.open(QFile.ReadOnly)
    window = loader.load(file)
    file.close()

    def on_dataset_selected(window, file_path):
        dataset = load_dataset(file_path)
        # x = dataset.iloc[:, :-1]
        # y  = dataset.iloc[:, -1]
        # x_miss, y_miss = multivariate_md_generation(x,y, method="MCAR", missing_rate=7)
        # dataset = x_miss.copy()
        # dataset["target"] = y_miss

        statistics = fetch_statistics(dataset)

        window.data_profiling_button.setEnabled(True)
        window.visualisation_button.setEnabled(True)
        window.data_issues_button.setEnabled(True)

        ##### Data Profiling Page Setup #####

        setup_overview(window, statistics)
        setup_features(window, statistics)
        setup_interactions(window, dataset)
        setup_correlation(window, dataset)
        setup_missing_data_visualizations(window, dataset)
        setup_samples(window, dataset)
        setup_duplicate_rows(window, dataset)

        ##### Visualisation Page Setup #####

        setup_visualisation(window, dataset)

        window.stackedWidget.setCurrentWidget(window.data_profiling_page)

    window.actionSelect_Dataset.triggered.connect(
        lambda: (
            path := QFileDialog.getOpenFileName(
                window, "Select Dataset", "",
                "Data Files (*.csv)"
            )[0]
        ) and on_dataset_selected(window, path)
    )

    window.select_dataset_button.clicked.connect(
        lambda: (
            path := QFileDialog.getOpenFileName(
                window, "Select Dataset", "",
                "Data Files (*.csv)"
            )[0]
        ) and on_dataset_selected(window, path)
    )

    window.stackedWidget.setCurrentWidget(window.start_page)
    window.data_profiling_button.clicked.connect(
        lambda: window.stackedWidget.setCurrentWidget(window.data_profiling_page)
    )
    window.visualisation_button.clicked.connect(
        lambda: window.stackedWidget.setCurrentWidget(window.visualisation_page)
    )
    window.data_issues_button.clicked.connect(
        lambda: window.stackedWidget.setCurrentWidget(window.data_issues_page)
    )

    ###### Link Navigation Buttons ##########
    link_navigation_buttons(window)

    window.data_profiling_button.setEnabled(False)
    window.visualisation_button.setEnabled(False)
    window.data_issues_button.setEnabled(False)

    window.show()
    app.exec()


if __name__ == "__main__":
    make_interface()
