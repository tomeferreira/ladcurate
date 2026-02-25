import plotly.io as pio

def pytest_configure(config):
    # This sets the renderer globally for the entire test session
    pio.renderers.default = "none"
