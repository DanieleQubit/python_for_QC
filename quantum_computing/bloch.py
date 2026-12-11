"""
Qubit state -> normalization -> interactive 3D Bloch sphere.

Builds on two PennyLane Codebook exercises:
  * normalize_state(alpha, beta)
  * inner_product(state_1, state_2)

Usage
-----
    python bloch_sphere.py                      # asks for alpha and beta
    python bloch_sphere.py --alpha 1 --beta 1j  # pass them directly
    python bloch_sphere.py --alpha "3+4j" --beta -2 --backend matplotlib

Complex numbers can be written as 1+2j or 1+2i.

Plotting
--------
* plotly (recommended): opens an interactive sphere in your browser and saves
  it as bloch_sphere.html.  Install with:  pip install plotly
* matplotlib: used if plotly is not installed (drag with the mouse to rotate).
"""

import argparse
import sys

import numpy as np

# Vector representations of |0> and |1>
ket_0 = np.array([1, 0], dtype=complex)
ket_1 = np.array([0, 1], dtype=complex)


# ---------------------------------------------------------------------------
# Exercise 1: normalization
# ---------------------------------------------------------------------------
def normalize_state(alpha, beta):
    """Compute a normalized quantum state given arbitrary amplitudes.

    Args:
        alpha (complex): The amplitude associated with the |0> state.
        beta (complex): The amplitude associated with the |1> state.

    Returns:
        np.array[complex]: A 2-element vector representing a normalized state.
    """
    alpha, beta = complex(alpha), complex(beta)

    # |alpha|^2 + |beta|^2  (alpha * alpha_conj is real; .real drops the 0j part)
    N_norm = (alpha * alpha.conjugate() + beta * beta.conjugate()).real

    if N_norm == 0:
        raise ValueError("alpha and beta cannot both be zero: that is not a quantum state.")

    ket_Psi = alpha * ket_0 + beta * ket_1
    ket_Psi_N = ket_Psi / np.sqrt(N_norm)
    return ket_Psi_N


# ---------------------------------------------------------------------------
# Exercise 2: inner product
# ---------------------------------------------------------------------------
def inner_product(state_1, state_2):
    """Compute the inner product <state_1 | state_2>.

    Args:
        state_1 (np.array[complex]): A normalized quantum state vector.
        state_2 (np.array[complex]): A second normalized quantum state vector.

    Returns:
        complex: The value of the inner product <state_1 | state_2>.
    """
    return state_1.conjugate()[0] * state_2[0] + state_1.conjugate()[1] * state_2[1]


# ---------------------------------------------------------------------------
# Bloch-sphere geometry
# ---------------------------------------------------------------------------
def bloch_angles(state):
    """Return (theta, phi, global_phase) such that
    state = e^{i*gamma} [cos(theta/2)|0> + e^{i*phi} sin(theta/2)|1>]."""
    a, b = state
    theta = 2 * np.arccos(np.clip(abs(a), 0.0, 1.0))
    # Global phase is the phase of alpha (or of beta if alpha = 0)
    gamma = np.angle(a) if abs(a) > 1e-12 else np.angle(b)
    # Relative phase is undefined at the poles; set it to 0 there
    phi = (np.angle(b) - np.angle(a)) % (2 * np.pi) if abs(a) > 1e-12 and abs(b) > 1e-12 else 0.0
    return theta, phi, gamma


def bloch_vector(state):
    """Cartesian Bloch vector (<X>, <Y>, <Z>)."""
    a, b = state
    x = 2 * (a.conjugate() * b).real
    y = 2 * (a.conjugate() * b).imag
    z = abs(a) ** 2 - abs(b) ** 2
    return np.array([x, y, z])


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------
def fmt(c, digits=4):
    """Pretty-print a complex number."""
    c = complex(c)
    re, im = round(c.real, digits) + 0.0, round(c.imag, digits) + 0.0
    if im == 0:
        return f"{re:.{digits}f}"
    if re == 0:
        return f"{im:.{digits}f}j"
    return f"{re:.{digits}f} {'+' if im >= 0 else '-'} {abs(im):.{digits}f}j"


def print_state_info(alpha_in, beta_in, state):
    a, b = state
    theta, phi, gamma = bloch_angles(state)
    vec = bloch_vector(state)

    # Reference states for overlaps
    s = 1 / np.sqrt(2)
    refs = {
        "|0>": ket_0,
        "|1>": ket_1,
        "|+>": s * (ket_0 + ket_1),
        "|->": s * (ket_0 - ket_1),
        "|+i>": s * (ket_0 + 1j * ket_1),
        "|-i>": s * (ket_0 - 1j * ket_1),
    }

    line = "=" * 60
    print(line)
    print("QUBIT STATE SUMMARY")
    print(line)
    print(f"Input amplitudes      alpha = {fmt(alpha_in)}, beta = {fmt(beta_in)}")
    norm_in = abs(complex(alpha_in)) ** 2 + abs(complex(beta_in)) ** 2
    print(f"Input norm^2          |alpha|^2 + |beta|^2 = {norm_in:.4f}")
    print()
    print("Normalized state      |psi> = a|0> + b|1>")
    print(f"  a = {fmt(a)}    (|a| = {abs(a):.4f}, phase = {np.degrees(np.angle(a)):.2f} deg)")
    print(f"  b = {fmt(b)}    (|b| = {abs(b):.4f}, phase = {np.degrees(np.angle(b)):.2f} deg)")
    print(f"  Check <psi|psi> = {fmt(inner_product(state, state))}")
    print()
    print("Measurement probabilities (Z basis)")
    print(f"  P(0) = |a|^2 = {abs(a)**2:.4f}")
    print(f"  P(1) = |b|^2 = {abs(b)**2:.4f}")
    print()
    print("Bloch-sphere representation")
    print(f"  theta (polar)        = {theta:.4f} rad = {np.degrees(theta):.2f} deg")
    print(f"  phi (relative phase) = {phi:.4f} rad = {np.degrees(phi):.2f} deg")
    print(f"  global phase         = {gamma:.4f} rad (not visible on the sphere)")
    print(f"  Bloch vector (x,y,z) = ({vec[0]:.4f}, {vec[1]:.4f}, {vec[2]:.4f})")
    print(f"  |vector|             = {np.linalg.norm(vec):.4f}  (1 = pure state)")
    print(f"  <X> = {vec[0]:.4f}, <Y> = {vec[1]:.4f}, <Z> = {vec[2]:.4f}")
    print()
    print("Overlaps with reference states   <ref|psi>     |<ref|psi>|^2")
    for name, ref in refs.items():
        ip = inner_product(ref, state)
        print(f"  {name:<5}                          {fmt(ip):<18} {abs(ip)**2:.4f}")
    print(line)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_plotly(state, html_file="bloch_sphere.html", show=True):
    import plotly.graph_objects as go

    vec = bloch_vector(state)
    theta, phi, _ = bloch_angles(state)
    traces = []

    # Translucent sphere
    u, v = np.mgrid[0:2 * np.pi:60j, 0:np.pi:30j]
    traces.append(go.Surface(
        x=np.cos(u) * np.sin(v), y=np.sin(u) * np.sin(v), z=np.cos(v),
        opacity=0.15, showscale=False, colorscale=[[0, "lightblue"], [1, "lightblue"]],
        hoverinfo="skip", name="sphere"))

    # Equator and prime meridians
    t = np.linspace(0, 2 * np.pi, 200)
    for xs, ys, zs in [(np.cos(t), np.sin(t), 0 * t),
                       (np.cos(t), 0 * t, np.sin(t)),
                       (0 * t, np.cos(t), np.sin(t))]:
        traces.append(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines",
                                   line=dict(color="gray", width=2),
                                   hoverinfo="skip", showlegend=False))

    # Axes and labels of the six basis states
    for p, q in [((-1.2, 0, 0), (1.2, 0, 0)), ((0, -1.2, 0), (0, 1.2, 0)), ((0, 0, -1.2), (0, 0, 1.2))]:
        traces.append(go.Scatter3d(x=[p[0], q[0]], y=[p[1], q[1]], z=[p[2], q[2]], mode="lines",
                                   line=dict(color="black", width=3), hoverinfo="skip",
                                   showlegend=False))
    labels = {"|0>": (0, 0, 1.35), "|1>": (0, 0, -1.35), "|+>": (1.35, 0, 0),
              "|->": (-1.35, 0, 0), "|+i>": (0, 1.35, 0), "|-i>": (0, -1.35, 0)}
    traces.append(go.Scatter3d(
        x=[p[0] for p in labels.values()], y=[p[1] for p in labels.values()],
        z=[p[2] for p in labels.values()], mode="text", text=list(labels.keys()),
        textfont=dict(size=16), hoverinfo="skip", showlegend=False))

    # State vector: line + cone arrowhead + point
    hover = (f"|psi> = ({fmt(state[0], 3)})|0> + ({fmt(state[1], 3)})|1><br>"
             f"theta = {np.degrees(theta):.1f} deg, phi = {np.degrees(phi):.1f} deg<br>"
             f"(x, y, z) = ({vec[0]:.3f}, {vec[1]:.3f}, {vec[2]:.3f})")
    traces.append(go.Scatter3d(x=[0, vec[0]], y=[0, vec[1]], z=[0, vec[2]], mode="lines",
                               line=dict(color="crimson", width=8), name="|psi>",
                               hovertext=hover, hoverinfo="text"))
    traces.append(go.Cone(x=[vec[0]], y=[vec[1]], z=[vec[2]],
                          u=[vec[0]], v=[vec[1]], w=[vec[2]], sizemode="absolute",
                          sizeref=0.15, anchor="tip", showscale=False,
                          colorscale=[[0, "crimson"], [1, "crimson"]],
                          hovertext=hover, hoverinfo="text"))

    fig = go.Figure(traces)
    fig.update_layout(
        title=f"Bloch sphere  |  P(0) = {abs(state[0])**2:.3f},  P(1) = {abs(state[1])**2:.3f}",
        scene=dict(xaxis=dict(range=[-1.5, 1.5], title="x"),
                   yaxis=dict(range=[-1.5, 1.5], title="y"),
                   zaxis=dict(range=[-1.5, 1.5], title="z"),
                   aspectmode="cube"),
        showlegend=False, margin=dict(l=0, r=0, t=50, b=0))
    fig.write_html(html_file)
    print(f"Interactive plot saved to {html_file} (open it in any browser)")
    if show:
        fig.show()


def plot_matplotlib(state, png_file="bloch_sphere.png", show=True):
    import matplotlib.pyplot as plt

    vec = bloch_vector(state)
    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(projection="3d")

    u, v = np.mgrid[0:2 * np.pi:60j, 0:np.pi:30j]
    ax.plot_surface(np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v),
                    color="lightblue", alpha=0.15, linewidth=0)
    t = np.linspace(0, 2 * np.pi, 200)
    for xs, ys, zs in [(np.cos(t), np.sin(t), 0 * t), (np.cos(t), 0 * t, np.sin(t)),
                       (0 * t, np.cos(t), np.sin(t))]:
        ax.plot(xs, ys, zs, color="gray", lw=0.8)
    for d in np.eye(3):
        ax.plot(*zip(-1.2 * d, 1.2 * d), color="black", lw=1)
    for name, p in {"|0>": (0, 0, 1.3), "|1>": (0, 0, -1.3), "|+>": (1.3, 0, 0),
                    "|->": (-1.3, 0, 0), "|+i>": (0, 1.3, 0), "|-i>": (0, -1.3, 0)}.items():
        ax.text(*p, name, fontsize=12, ha="center")

    ax.quiver(0, 0, 0, *vec, color="crimson", lw=3, arrow_length_ratio=0.12)
    ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.3, 1.3); ax.set_zlim(-1.3, 1.3)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    ax.set_title(f"Bloch sphere  |  P(0) = {abs(state[0])**2:.3f},  P(1) = {abs(state[1])**2:.3f}")
    fig.savefig(png_file, dpi=120, bbox_inches="tight")
    print(f"Static image saved to {png_file} (drag the window to rotate)")
    if show:
        plt.show()


# ---------------------------------------------------------------------------
# Input handling
# ---------------------------------------------------------------------------
def parse_complex(text):
    """Accept '1', '-0.5', '2j', '1+2j', '1 + 2i', etc."""
    cleaned = text.strip().replace(" ", "").replace("i", "j")
    try:
        return complex(cleaned)
    except ValueError:
        raise ValueError(f"Could not read '{text}' as a complex number (try e.g. 1+2j).")


def ask(name):
    while True:
        try:
            return parse_complex(input(f"Enter {name} (complex allowed, e.g. 1+2j): "))
        except ValueError as err:
            print(err)


def main():
    parser = argparse.ArgumentParser(description="Normalize a qubit state and draw it on the Bloch sphere.")
    parser.add_argument("--alpha", type=str, help="amplitude of |0>")
    parser.add_argument("--beta", type=str, help="amplitude of |1>")
    parser.add_argument("--backend", choices=["auto", "plotly", "matplotlib"], default="auto")
    parser.add_argument("--no-show", action="store_true", help="save the plot without opening it")
    args = parser.parse_args()

    alpha = parse_complex(args.alpha) if args.alpha is not None else ask("alpha")
    beta = parse_complex(args.beta) if args.beta is not None else ask("beta")

    try:
        state = normalize_state(alpha, beta)
    except ValueError as err:
        sys.exit(f"Error: {err}")

    print_state_info(alpha, beta, state)

    backend = args.backend
    if backend == "auto":
        try:
            import plotly  # noqa: F401
            backend = "plotly"
        except ImportError:
            print("plotly not found, falling back to matplotlib (pip install plotly for a browser view).")
            backend = "matplotlib"

    if backend == "plotly":
        plot_plotly(state, show=not args.no_show)
    else:
        plot_matplotlib(state, show=not args.no_show)


if __name__ == "__main__":
    main()
