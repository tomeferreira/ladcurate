import plotly.express as px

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
