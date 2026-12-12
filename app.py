import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dash import Dash, dcc, html, dash_table, Input, Output, State

from beam import SECTIONS, section_properties, analyse

app = Dash(__name__, title="Beam calculator")
server = app.server  # exposed for gunicorn / Azure App Service

PARAM_IDS = ["b", "h", "d", "t", "tw", "tf"]
DEFAULTS = {"b": 100, "h": 200, "d": 150, "t": 8, "tw": 6, "tf": 10}
LABELS = {"b": "Width / flange b [mm]", "h": "Height h [mm]", "d": "Diameter d [mm]",
          "t": "Wall thickness t [mm]", "tw": "Web thickness tw [mm]", "tf": "Flange thickness tf [mm]"}
USED = {k: list(v["params"]) for k, v in SECTIONS.items()}


def num(id_, label, value, step="any", minimum=None):
    return html.Div([html.Label(label), dcc.Input(id=id_, type="number", value=value, step=step, min=minimum,
                                                  debounce=True, style={"width": "100%"})],
                    style={"marginBottom": "8px"}, id=f"wrap-{id_}")


app.layout = html.Div([
    html.H2("Beam calculator"),
    html.Div([
        html.Div([
            html.H4("Cross-section"),
            dcc.Dropdown(id="section", clearable=False, value="rect",
                         options=[{"label": v["label"], "value": k} for k, v in SECTIONS.items()]),
            *[num(i, LABELS[i], DEFAULTS[i], minimum=0) for i in PARAM_IDS],
            html.H4("Beam"),
            num("L", "Length L [m]", 4.0, minimum=0),
            num("E", "Young's modulus E [GPa]", 210, minimum=0),
            html.Label("Support"),
            dcc.RadioItems(id="support", value="ss", options=[
                {"label": " Simply supported", "value": "ss"}, {"label": " Cantilever (fixed at x=0)", "value": "cant"}]),
            html.Label("Load", style={"marginTop": "8px", "display": "block"}),
            dcc.RadioItems(id="load", value="udl", options=[
                {"label": " Uniform (UDL)", "value": "udl"}, {"label": " Point load", "value": "point"},
                {"label": " Both", "value": "both"}]),
            num("w", "UDL w [kN/m]", 10, minimum=0),
            num("P", "Point load P [kN]", 20, minimum=0),
            num("a", "Point load position a [m]", 2.0, minimum=0),
        ], style={"width": "280px", "padding": "10px", "flex": "none"}),
        html.Div([
            html.Div(id="error", style={"color": "crimson"}),
            dash_table.DataTable(id="table", columns=[
                {"name": "Result", "id": "name"}, {"name": "Value", "id": "value"}, {"name": "Unit", "id": "unit"}],
                style_cell={"textAlign": "left", "padding": "4px 10px"},
                style_header={"fontWeight": "bold"}, style_table={"maxWidth": "600px"}),
            dcc.Graph(id="section-graph", style={"height": "380px"}),
            dcc.Graph(id="beam-graph", style={"height": "800px"}),
        ], style={"flex": "1", "padding": "10px", "minWidth": 0}),
    ], style={"display": "flex", "flexWrap": "wrap"}),
], style={"fontFamily": "sans-serif", "maxWidth": "1300px", "margin": "auto"})


@app.callback([Output(f"wrap-{i}", "style") for i in PARAM_IDS], Input("section", "value"))
def toggle(kind):
    return [{"marginBottom": "8px"} if i in USED[kind] else {"display": "none"} for i in PARAM_IDS]


@app.callback(
    Output("table", "data"), Output("section-graph", "figure"), Output("beam-graph", "figure"), Output("error", "children"),
    Input("section", "value"), *[Input(i, "value") for i in PARAM_IDS],
    Input("L", "value"), Input("E", "value"), Input("support", "value"), Input("load", "value"),
    Input("w", "value"), Input("P", "value"), Input("a", "value"))
def update(kind, b, h, d, t, tw, tf, L, E, support, load, w, P, a):
    vals = dict(b=b, h=h, d=d, t=t, tw=tw, tf=tf)
    p = {k: vals[k] for k in USED[kind]}
    empty = go.Figure()
    try:
        if any(v is None or v <= 0 for v in p.values()) or not L or L <= 0 or not E or E <= 0:
            raise ValueError("Enter positive values for all section and beam parameters")
        sp = section_properties(kind, p)
        w, P = w or 0, P or 0
        a = a if a is not None else L / 2
        if load in ("point", "both") and not 0 <= a <= L:
            raise ValueError("Point load position a must be between 0 and L")
        Lmm = L * 1000
        x, V, M, y = analyse(support, load, Lmm, E * 1000, sp["I"], w=w, P=P * 1000, a=a * 1000) \
            if load != "udl" else analyse(support, load, Lmm, E * 1000, sp["I"], w=w)
    except ValueError as e:
        return [], empty, empty, str(e)

    # w kN/m == N/mm, so no conversion is needed for the UDL
    i_max = int(np.argmax(np.abs(y)))
    Mmax = float(np.max(np.abs(M)))
    sigma = Mmax * 1e3 * 1e3 * sp["c"] / sp["I"] / 1e6 if False else Mmax * sp["c"] / sp["I"]
    rows = [
        ("Area A", f"{sp['A']:.4g}", "mm²"),
        ("Second moment of area I (strong axis)", f"{sp['I']:.4g}", "mm⁴"),
        ("Extreme fibre distance c", f"{sp['c']:.4g}", "mm"),
        ("Section modulus W = I/c", f"{sp['I'] / sp['c']:.4g}", "mm³"),
        ("Beam length L", f"{L:.4g}", "m"),
        ("Max deflection", f"{y[i_max]:.4g}", "mm"),
        ("Location of max deflection", f"{x[i_max] / 1000:.4g}", "m"),
        ("Span/deflection ratio", f"{Lmm / abs(y[i_max]):.0f}" if y[i_max] else "∞", "–"),
        ("Max |bending moment|", f"{Mmax / 1e6:.4g}", "kNm"),
        ("Max bending stress", f"{sigma:.4g}", "MPa"),
        ("Max |shear force|", f"{np.max(np.abs(V)) / 1e3:.4g}", "kN"),
    ]
    data = [dict(name=n, value=v, unit=u) for n, v, u in rows]

    sec = go.Figure()
    for role, pts in sp["shapes"]:
        xs, ys = zip(*pts)
        sec.add_trace(go.Scatter(x=list(xs) + [xs[0]], y=list(ys) + [ys[0]], mode="lines", fill="toself",
                                 fillcolor="steelblue" if role == "outer" else "white",
                                 line=dict(color="navy"), showlegend=False, hoverinfo="skip"))
    sec.add_hline(y=0, line_dash="dash", line_color="gray")
    sec.update_layout(title=f"Cross-section (A = {sp['A']:.4g} mm², I = {sp['I']:.4g} mm⁴, dashed = neutral axis)",
                      xaxis=dict(title="mm", scaleanchor="y"), yaxis=dict(title="mm"), margin=dict(t=50))

    xm = x / 1000
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.25, 0.25, 0.5],
                        subplot_titles=("Beam and loads", "Bending moment [kNm]", "Deflection [mm] (downward positive, axis reversed)"))
    fig.add_trace(go.Scatter(x=[0, L], y=[0, 0], mode="lines", line=dict(color="black", width=8), name="Beam"), 1, 1)
    sup_x = [0, L] if support == "ss" else [0]
    fig.add_trace(go.Scatter(x=sup_x, y=[-0.1] * len(sup_x), mode="markers",
                             marker=dict(symbol="triangle-up" if support == "ss" else "square", size=16, color="gray"),
                             name="Support"), 1, 1)
    if load in ("udl", "both") and w:
        xs = np.linspace(0, L, 15)
        for xi in xs:
            fig.add_annotation(x=xi, y=0.05, ax=xi, ay=-0.9, xref="x", yref="y", axref="x", ayref="y",
                               showarrow=True, arrowhead=2, arrowcolor="crimson", row=1, col=1)
    if load in ("point", "both") and P:
        fig.add_annotation(x=a, y=0.05, ax=a, ay=-1.3, xref="x", yref="y", axref="x", ayref="y",
                           showarrow=True, arrowhead=2, arrowwidth=3, arrowcolor="darkgreen",
                           text=f"P = {P:g} kN", row=1, col=1)
    fig.update_yaxes(range=[-0.5, 1.6], visible=False, row=1, col=1)
    fig.add_trace(go.Scatter(x=xm, y=M / 1e6, fill="tozeroy", name="M", line=dict(color="orange")), 2, 1)
    fig.add_trace(go.Scatter(x=xm, y=y, name="Deflection", line=dict(color="royalblue")), 3, 1)
    fig.add_trace(go.Scatter(x=[xm[i_max]], y=[y[i_max]], mode="markers+text", text=[f"{y[i_max]:.3g} mm"],
                             textposition="top center", marker=dict(size=10, color="red"), name="Max"), 3, 1)
    fig.update_yaxes(autorange="reversed", row=3, col=1)
    fig.update_xaxes(title_text="Position along beam x [m]", row=3, col=1)
    fig.update_layout(showlegend=False, margin=dict(t=40))
    return data, sec, fig, ""


if __name__ == "__main__":
    app.run(debug=True)
