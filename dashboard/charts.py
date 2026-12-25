import plotly.graph_objects as go
from plotly.subplots import make_subplots

TEAL = "#6be0cf"
BLUE = "#9caeff"
AMBER = "#f0c66e"
CORAL = "#ff9d98"


def telemetry(frame, events, labelled, height=418):
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.15,
        row_heights=[0.60, 0.40],
    )

    def line(column, label, color, row, dash="solid"):
        fig.add_trace(
            go.Scatter(
                x=frame.index,
                y=frame[column],
                name=label,
                mode="lines",
                line={"color": color, "width": 1.7, "dash": dash},
                hovertemplate="%{y:.4g}<extra>%{fullData.name}</extra>",
            ),
            row=row,
            col=1,
        )

    line("actual", "Observed", TEAL, 1)
    line("forecast", "LSTM forecast", BLUE, 1, "dot")
    line("reconstruction", "Reconstructed", "#a9b6c9", 1, "dash")
    line("forecast_error", "Forecast error", BLUE, 2, "dot")
    line("reconstruction_error", "Reconstruction error", TEAL, 2)
    line("threshold", "Selected threshold", AMBER, 2, "dash")
    selected = frame[frame["alert"]]
    fig.add_trace(
        go.Scatter(
            x=selected.index,
            y=selected["score"],
            name="Confirmed alert",
            mode="markers",
            marker={"color": CORAL, "size": 6, "symbol": "diamond"},
        ),
        row=2,
        col=1,
    )

    def shade(start, end, color, row):
        left, right = max(start, frame.index[0]), min(end, frame.index[-1])
        if left <= right:
            fig.add_vrect(
                x0=left - 0.5,
                x1=right + 0.5,
                fillcolor=color,
                opacity=0.15,
                line_width=0,
                layer="below",
                row=row,
                col=1,
            )

    for event in events:
        shade(event["start"], event["end"], CORAL, 1)
    for start, end in labelled:
        shade(start, end, BLUE, 2)
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#0d1622",
        font={"family": "system-ui, sans-serif", "color": "#b8c6d9", "size": 11},
        margin={"l": 6, "r": 12, "t": 12, "b": 45},
        hovermode="x unified",
        legend={"orientation": "h", "x": 0, "y": -0.20, "font": {"size": 10}},
    )
    fig.update_xaxes(showgrid=True, gridcolor="#1c2b3d", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#1c2b3d", zeroline=False, automargin=True)
    fig.update_yaxes(title_text="Telemetry", row=1, col=1)
    fig.update_yaxes(title_text="Error", row=2, col=1)
    fig.update_xaxes(title_text="Sample index", row=2, col=1)
    return fig
