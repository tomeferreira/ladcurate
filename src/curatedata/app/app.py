from PySide6.QtWidgets import (
    QApplication, QComboBox, QHBoxLayout, QLabel, QSizePolicy,
    QTableWidget, QTableWidgetItem, QHeaderView, QVBoxLayout, QWidget
)
from PySide6.QtCore import QFile, Qt
from PySide6.QtUiTools import QUiLoader

import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
import matplotlib.pyplot as plt

import pandas as pd
import missingno as msno
import seaborn as sns
from pathlib import Path
from typeguard import typechecked


from ..profiling.statistics import fetch_statistics
from ..utils.load_data import load_dataset
from ..utils.missing_data_generation import multivariate_md_generation
from ..profiling.models import DatasetStatistics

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

def _make_canvas(fig: plt.Figure, height: int = 300) -> FigureCanvas:
    """Helper to create, size, and draw a FigureCanvas from a figure."""
    canvas = FigureCanvas(fig)
    canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
    canvas.setFixedHeight(height)
    canvas.draw()
    plt.close(fig)
    return canvas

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

    feature_data: dict = {}
    for feature, ftype in statistics.feature_types.items():
        feature_data[feature] = {
            "type": ftype,
            "missing_count": statistics.missing_values_count_per_feature[feature],
            "missing_percentage": round(statistics.missing_values_percentage_per_feature[feature], 2),
        }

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
    fig, ax = plt.subplots()
    sns.heatmap(df.corr(), annot=True, cmap="coolwarm",
                fmt=".2f", linewidths=0.5, ax=ax)
    fig.tight_layout(pad=4.0)
    window.correlations_layout.addWidget(_make_canvas(fig))

@typechecked
def setup_samples(window: QWidget, df: pd.DataFrame) -> None:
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
def make_interface(dataset: pd.DataFrame):
    app = QApplication([])

    plt.rcParams.update({"font.size": 8})

    # Load the .ui file
    loader = QUiLoader()
    ui_path = Path(__file__).parent.parent / "resources" / "UI" / "gui.ui"
    file = QFile(str(ui_path))
    file.open(QFile.ReadOnly)
    window = loader.load(file)
    file.close()

    window.option_Data_Profiling.aboutToShow.connect(
        lambda: window.stackedWidget.setCurrentWidget(window.data_profiling_page)
    )
    window.option_Visualisation.aboutToShow.connect(
        lambda: window.stackedWidget.setCurrentWidget(window.visualisation_page)
    )
    window.option_Dealing_with_data_issues.aboutToShow.connect(
        lambda: window.stackedWidget.setCurrentWidget(window.data_issues_page)
    )

    ###### Link Navigation Buttons ##########
    link_navigation_buttons(window)
    ######## Statistics Table ###############
    statistics = fetch_statistics(dataset)
    setup_overview(window, statistics)
    ######## Features Table #################
    setup_features(window, statistics)
    ###### Interactions Tab #################
    setup_interactions(window, dataset)
    ###### Correlations Tab #################
    setup_correlation(window, dataset)
    ###### Missing Data Visualizations ######
    setup_missing_data_visualizations(window, dataset)
    ###### Samples Tab ######################
    setup_samples(window, dataset)
    ###### Duplicate Rows Tab ###############
    setup_duplicate_rows(window, dataset)
    #########################################

    window.show()
    app.exec()


if __name__ == "__main__":
    dataset = load_dataset("datasets/bccoimbra.csv")
    x = dataset.iloc[:, :-1]
    y  = dataset.iloc[:, -1]
    x_miss, y_miss = multivariate_md_generation(x,y, method="MCAR", missing_rate=7)
    dataset = x_miss.copy()
    dataset["target"] = y_miss
    make_interface(dataset)
