"""Section properties and Euler-Bernoulli beam analysis (units: mm, N, MPa)."""
import numpy as np

SECTIONS = {
    "rect": {"label": "Rectangle", "params": {"b": ("Width b [mm]", 100), "h": ("Height h [mm]", 200)}},
    "circle": {"label": "Circle", "params": {"d": ("Diameter d [mm]", 150)}},
    "hollow_rect": {"label": "Hollow rectangle", "params": {
        "b": ("Width b [mm]", 100), "h": ("Height h [mm]", 200), "t": ("Wall t [mm]", 8)}},
    "hollow_circle": {"label": "Hollow circle (tube)", "params": {
        "d": ("Outer diameter d [mm]", 150), "t": ("Wall t [mm]", 8)}},
    "i_beam": {"label": "I-beam", "params": {
        "b": ("Flange width b [mm]", 100), "h": ("Height h [mm]", 200),
        "tw": ("Web thickness tw [mm]", 6), "tf": ("Flange thickness tf [mm]", 10)}},
}


def section_properties(kind, p):
    """Return dict with A, I (about the horizontal centroidal axis), c, Wel, and polygons for drawing."""
    if kind == "rect":
        b, h = p["b"], p["h"]
        A, I, c = b * h, b * h**3 / 12, h / 2
        outer = [(-b/2, -h/2), (b/2, -h/2), (b/2, h/2), (-b/2, h/2)]
        return dict(A=A, I=I, c=c, shapes=[("outer", outer)])
    if kind == "circle":
        d = p["d"]
        return dict(A=np.pi * d**2 / 4, I=np.pi * d**4 / 64, c=d / 2, shapes=[("outer", _circle(d / 2))])
    if kind == "hollow_rect":
        b, h, t = p["b"], p["h"], p["t"]
        if 2 * t >= min(b, h):
            raise ValueError("Wall thickness too large")
        A = b * h - (b - 2*t) * (h - 2*t)
        I = (b * h**3 - (b - 2*t) * (h - 2*t)**3) / 12
        outer = [(-b/2, -h/2), (b/2, -h/2), (b/2, h/2), (-b/2, h/2)]
        bi, hi = b/2 - t, h/2 - t
        inner = [(-bi, -hi), (bi, -hi), (bi, hi), (-bi, hi)]
        return dict(A=A, I=I, c=h / 2, shapes=[("outer", outer), ("hole", inner)])
    if kind == "hollow_circle":
        d, t = p["d"], p["t"]
        if 2 * t >= d:
            raise ValueError("Wall thickness too large")
        di = d - 2 * t
        return dict(A=np.pi * (d**2 - di**2) / 4, I=np.pi * (d**4 - di**4) / 64, c=d / 2,
                    shapes=[("outer", _circle(d / 2)), ("hole", _circle(di / 2))])
    if kind == "i_beam":
        b, h, tw, tf = p["b"], p["h"], p["tw"], p["tf"]
        if 2 * tf >= h or tw >= b:
            raise ValueError("Invalid I-beam dimensions")
        hw = h - 2 * tf
        A = 2 * b * tf + hw * tw
        I = (b * h**3 - (b - tw) * hw**3) / 12
        pts = [(-b/2, -h/2), (b/2, -h/2), (b/2, -h/2 + tf), (tw/2, -h/2 + tf), (tw/2, h/2 - tf),
               (b/2, h/2 - tf), (b/2, h/2), (-b/2, h/2), (-b/2, h/2 - tf), (-tw/2, h/2 - tf),
               (-tw/2, -h/2 + tf), (-b/2, -h/2 + tf)]
        return dict(A=A, I=I, c=h / 2, shapes=[("outer", pts)])
    raise ValueError("Unknown section")


def _circle(r, n=120):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return list(zip(r * np.cos(a), r * np.sin(a)))


def analyse(support, load_type, L, E, I, w=0.0, P=0.0, a=None, n=401):
    """L [mm], E [MPa], I [mm^4], w [N/mm], P [N]; a = point load position [mm].
    Returns x, V, M, deflection y (downward positive, mm)."""
    x = np.linspace(0, L, n)
    EI = E * I
    y = np.zeros_like(x)
    M = np.zeros_like(x)
    V = np.zeros_like(x)
    if load_type in ("udl", "both") and w:
        if support == "ss":
            y += w * x * (L**3 - 2*L*x**2 + x**3) / (24 * EI)
            M += w * x * (L - x) / 2
            V += w * (L / 2 - x)
        else:
            y += w * x**2 * (6*L**2 - 4*L*x + x**2) / (24 * EI)
            M += -w * (L - x)**2 / 2
            V += w * (L - x)
    if load_type in ("point", "both") and P:
        if a is None or not 0 <= a <= L:
            raise ValueError("Point load position must be within the beam")
        if support == "ss":
            b = L - a
            left = x <= a
            y += np.where(left, P * b * x * (L**2 - b**2 - x**2) / (6 * L * EI),
                          P * a * (L - x) * (L**2 - a**2 - (L - x)**2) / (6 * L * EI))
            M += np.where(left, P * b * x / L, P * a * (L - x) / L)
            V += np.where(left, P * b / L, -P * a / L)
        else:
            left = x <= a
            y += np.where(left, P * x**2 * (3*a - x) / (6 * EI), P * a**2 * (3*x - a) / (6 * EI))
            M += np.where(left, -P * (a - x), 0.0)
            V += np.where(left, P, 0.0)
    return x, V, M, y
