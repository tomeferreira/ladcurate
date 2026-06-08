import plotly.express as px
import plotly.figure_factory as ff
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import LabelEncoder

def create_scatter(df, x, y, color=None):
    return px.scatter(
        df,
        x=x,
        y=y,
        color=color,
        opacity=0.6
    )

def create_histogram(df, col, color=None):
    return px.histogram(
        df,
        x=col,
        color=color,
        nbins=20,
        barmode="overlay"
    )

def create_box(df, col, group=None):
    return px.box(
        df,
        y=col,
        x=group
    )

def create_bar(df, col):
    counts = df[col].value_counts().reset_index()
    counts.columns = [col, "Count"]
    return px.bar(counts, x=col, y="Count")


def create_violin(df, x, y, color=None):
    return px.violin(
        df,
        x=x,
        y=y,
        color=color,
        box=True,
        points="all"
    )

def create_kde(df, col):
    return ff.create_distplot(
        [df[col].dropna()],
        group_labels=[col]
    )

def create_lower_dimension_plot(df, mode='PCA', color_col=None):
    numeric_cols = df.select_dtypes(include='number').columns.tolist()
    valid_df = df.dropna(subset=numeric_cols).reset_index(drop=True)

    cat_cols = valid_df.select_dtypes(include=['object', 'category']).columns
    encoded_df = valid_df.copy()
    for col in cat_cols:
        encoded_df[col] = LabelEncoder().fit_transform(valid_df[col].astype(str))

    features = encoded_df.select_dtypes(include='number')

    if mode == 'PCA':
        reducer = PCA(n_components=2)
    elif mode == 't-SNE':
        reducer = TSNE(n_components=2, random_state=42)
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    components = reducer.fit_transform(features)

    plot_df = valid_df.copy()
    plot_df['Dim 1'] = components[:, 0]
    plot_df['Dim 2'] = components[:, 1]

    fig = px.scatter(
        plot_df,
        x='Dim 1', y='Dim 2',
        color=color_col,
        hover_data=valid_df.columns.tolist(),
        title=f"{mode} Projection"
    )

    if mode == 'PCA':
        var = reducer.explained_variance_ratio_
        fig.update_layout(
            xaxis_title=f"PC1 ({var[0]:.1%} variance explained)",
            yaxis_title=f"PC2 ({var[1]:.1%} variance explained)"
        )

    return fig
