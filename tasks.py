"""Visualization tasks for Project 2.

The fitted models and their predictions are supplied by ``main.py``.
This module only draws those results; it never fits a model.
"""

import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize
from matplotlib.lines import Line2D


CLASS_COLORS = ["#3D8DFF", "#D55E00", "#009E73"]
CLASS_NAMES = ("setosa", "versicolor", "virginica")
CLASS_LEVELS = [-0.5, 0.5, 1.5, 2.5]
PROB_LEVELS = np.linspace(0.0, 1.0, 11)
PROBE_A = (5.0, 1.2)


def _class_cmap():
    return ListedColormap(CLASS_COLORS)


def _class_norm():
    return BoundaryNorm(CLASS_LEVELS, len(CLASS_COLORS))


def _set_2d_axes(ax, title=None):
    ax.set_xlabel(r"Petal length $x_3$ (cm)")
    ax.set_ylabel(r"Petal width $x_4$ (cm)")
    if title:
        ax.set_title(title)


# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    """Draw predicted class regions with the measured flowers on top."""
    cmap = _class_cmap()
    norm = _class_norm()

    im = ax.contourf(
        xx, yy, region,
        levels=CLASS_LEVELS, cmap=cmap, norm=norm, alpha=0.82,
    )
    ax.scatter(
        X[:, 0], X[:, 1], c=y, cmap=cmap, norm=norm,
        s=28, edgecolors="black", linewidths=0.5, zorder=3,
    )
    ax.scatter(
        [PROBE_A[0]], [PROBE_A[1]], marker="*", s=95,
        c="black", zorder=4,
    )

    ax.set_xlim(float(xx.min()), float(xx.max()))
    ax.set_ylim(float(yy.min()), float(yy.max()))
    _set_2d_axes(ax, "Predicted class regions")

    cbar = ax.get_figure().colorbar(im, ax=ax, ticks=[0, 1, 2], fraction=0.046, pad=0.04)
    cbar.set_ticklabels(CLASS_NAMES)
    cbar.set_label("Predicted class")

    handles = [
        Line2D([0], [0], marker="o", linestyle="none", color=color,
               markeredgecolor="black", label=name)
        for color, name in zip(CLASS_COLORS, CLASS_NAMES)
    ]
    handles.append(Line2D([0], [0], marker="*", linestyle="none",
                          color="black", label="Probe A"))
    ax.legend(handles=handles, loc="upper left", fontsize=8, frameon=True)


# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    """Draw one class-probability panel per species on a shared 0–1 scale."""
    ix = int(np.argmin(np.abs(xx[0] - PROBE_A[0])))
    iy = int(np.argmin(np.abs(yy[:, 0] - PROBE_A[1])))

    for k, ax in enumerate(axes):
        layer = probabilities[:, :, k]
        im = ax.contourf(
            xx, yy, layer, levels=PROB_LEVELS,
            cmap="viridis", vmin=0.0, vmax=1.0,
        )
        ax.scatter(
            [PROBE_A[0]], [PROBE_A[1]], facecolors="none",
            edgecolors="black", s=55, linewidths=1.2, zorder=3,
        )
        ax.annotate(
            f"A: {layer[iy, ix]:.2f}", PROBE_A,
            xytext=(6, 6), textcoords="offset points",
            fontsize=9, color="black", zorder=4,
        )
        ax.set_xlim(float(xx.min()), float(xx.max()))
        ax.set_ylim(float(yy.min()), float(yy.max()))
        _set_2d_axes(ax, f"P({class_names[k]})")

        cbar = ax.get_figure().colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Probability")


# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    """Draw the observed flowers and the plane where P(virginica) = 0.5."""
    w2, w3, w4 = model.coef_[0]
    b = float(model.intercept_[0])

    x2 = np.linspace(X[:, 0].min() - 0.1, X[:, 0].max() + 0.1, 40)
    x3 = np.linspace(X[:, 1].min() - 0.1, X[:, 1].max() + 0.1, 40)
    gx2, gx3 = np.meshgrid(x2, x3)
    gx4 = -(w2 * gx2 + w3 * gx3 + b) / w4

    ax.plot_surface(
        gx2, gx3, gx4, color="#888780", alpha=0.38,
        edgecolor="none", shade=True,
    )
    ax.scatter(
        X[:, 0], X[:, 1], X[:, 2], c=y,
        cmap=ListedColormap(CLASS_COLORS[1:]), norm=Normalize(1, 2),
        s=34, edgecolors="black", linewidths=0.3, depthshade=False,
    )

    zmin = float(X[:, 2].min() - 0.2)
    zmax = float(X[:, 2].max() + 0.3)
    ax.set_xlim(float(x2.min()), float(x2.max()))
    ax.set_ylim(float(x3.min()), float(x3.max()))
    ax.set_zlim(zmin, zmax)
    ax.set_xlabel(r"$x_2$ sepal width (cm)")
    ax.set_ylabel(r"$x_3$ petal length (cm)")
    ax.set_zlabel(r"$x_4$ petal width (cm)")
    ax.set_title(r"Binary decision plane: $P(\mathrm{virginica})=0.5$")
    ax.view_init(elev=23, azim=-58)
    ax.set_box_aspect((
        float(x2.max() - x2.min()),
        float(x3.max() - x3.min()),
        zmax - zmin,
    ))

    handles = [
        Line2D([0], [0], marker="o", linestyle="none", color=CLASS_COLORS[1],
               markeredgecolor="black", label="versicolor"),
        Line2D([0], [0], marker="o", linestyle="none", color=CLASS_COLORS[2],
               markeredgecolor="black", label="virginica"),
        Line2D([0], [0], color="#888780", alpha=0.38, linewidth=6, label="P = 0.5 plane"),
    ]
    ax.legend(handles=handles, loc="upper left", fontsize=8, frameon=True)


# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    """Color a 3D probe grid by P(virginica) on a fixed 0–1 scale."""
    x2 = np.linspace(X[:, 0].min() - 0.1, X[:, 0].max() + 0.1, 11)
    x3 = np.linspace(X[:, 1].min() - 0.1, X[:, 1].max() + 0.1, 15)
    x4 = np.linspace(X[:, 2].min() - 0.2, X[:, 2].max() + 0.2, 11)
    gx2, gx3, gx4 = np.meshgrid(x2, x3, x4, indexing="ij")
    probes = np.column_stack([gx2.ravel(), gx3.ravel(), gx4.ravel()])

    p = model.predict_proba(probes)
    virginica_col = int(np.where(model.classes_ == 2)[0][0])
    q = p[:, virginica_col]

    ax.scatter(
        gx2.ravel(), gx3.ravel(), gx4.ravel(), c=q,
        cmap="viridis", vmin=0.0, vmax=1.0,
        s=11, alpha=0.75, edgecolors="none", depthshade=False,
    )
    ax.scatter(
        X[:, 0], X[:, 1], X[:, 2], facecolors="none",
        edgecolors="black", s=34, linewidths=0.6, depthshade=False,
        label="Measured flowers",
    )

    ax.set_xlim(float(x2.min()), float(x2.max()))
    ax.set_ylim(float(x3.min()), float(x3.max()))
    ax.set_zlim(float(x4.min()), float(x4.max()))
    ax.set_xlabel(r"$x_2$ sepal width (cm)")
    ax.set_ylabel(r"$x_3$ petal length (cm)")
    ax.set_zlabel(r"$x_4$ petal width (cm)")
    ax.set_title(r"3D probes colored by $P(\mathrm{virginica})$")
    ax.view_init(elev=21, azim=-57)
    ax.set_box_aspect((
        float(x2.max() - x2.min()),
        float(x3.max() - x3.min()),
        float(x4.max() - x4.min()),
    ))
    ax.legend(loc="upper left", fontsize=8, frameon=True)

    sm = ScalarMappable(cmap="viridis", norm=Normalize(0.0, 1.0))
    sm.set_array([])
    cbar = ax.get_figure().colorbar(sm, ax=ax, shrink=0.65, pad=0.12, aspect=28)
    cbar.set_label(r"$P(\mathrm{virginica})$")
    ax.get_figure().subplots_adjust(right=0.84)


# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y, scaler=None):
    """Draw one saved (W, b) state; no fitting is performed here.

    ``grid`` holds the probe coordinates in the same units as ``X``.
    If ``scaler`` is supplied, the probes are standardized before applying
    the saved weights, while the axes and flowers stay in the original cm.
    Without ``scaler``, both ``grid`` and ``X`` are treated as already
    standardized.
    """
    W, b = state
    probe = np.asarray(grid)
    model_input = scaler.transform(probe) if scaler is not None else probe
    classes = (model_input @ W + b).argmax(axis=1).reshape(shape)

    gx = probe[:, 0].reshape(shape)
    gy = probe[:, 1].reshape(shape)
    ax.contourf(
        gx, gy, classes, levels=CLASS_LEVELS,
        cmap=_class_cmap(), norm=_class_norm(), alpha=0.28,
    )

    y_arr = np.asarray(y)
    for c in range(3):
        mask = y_arr == c
        if not mask.any():
            continue
        ax.scatter(
            X[mask, 0], X[mask, 1], s=16, color=CLASS_COLORS[c],
            edgecolors="black", linewidths=0.25, zorder=3,
        )

    ax.set_xlim(float(gx.min()), float(gx.max()))
    ax.set_ylim(float(gy.min()), float(gy.max()))
    if scaler is not None:
        ax.set_xlabel(r"Petal length $x_3$ (cm)")
        ax.set_ylabel(r"Petal width $x_4$ (cm)")
    else:
        ax.set_xlabel("Standardized petal length")
        ax.set_ylabel("Standardized petal width")
