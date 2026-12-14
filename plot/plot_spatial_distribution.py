"""Audit NYC Grid143 evaluation logs and render the spatial distribution figure."""

import argparse
from pathlib import Path
import re

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.ticker import FuncFormatter


METHODS = ("MAPPO", "FR-MAPPO", "TailQ-MAPPO")
TRAIN_SEEDS = range(3)
EPISODES = range(5)
ROWS, COLS = 13, 11
REGIONS, WORST_COUNT = ROWS * COLS, 15
SCALARS = ("gmv", "orr", "regional_service_worst10_mean")
RATES_KEY = "regional_service_rates"
EPISODE_START = re.compile(r"^test_episode=(-?\d+)(?=\s|$)")
FIELD = re.compile(r"(?<!\S)(\w+)=(\[[^\]]*\]|\S+)(?=\s|$)")
DEFAULT_LOG_DIR = Path(__file__).resolve().parents[1] / "experiment_best_log"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "Paper" / "figures"
FIGURE_NAME = "fig_spatial_distribution"


def resolve_logs(base_dir):
    paths = {}
    missing = []
    for method in METHODS:
        for seed in TRAIN_SEEDS:
            stem = base_dir / method / f"best_s{seed}"
            log = stem.with_suffix(".log")
            if log.is_file():
                paths[method, seed] = log
            elif stem.is_file():
                paths[method, seed] = stem
            else:
                missing.append(f"{log} or {stem}")
    if missing:
        raise FileNotFoundError("Missing evaluation logs:\n  " + "\n  ".join(missing))
    return paths


def parse_log(path):
    metrics = np.empty((len(EPISODES), len(SCALARS)))
    rates = np.full((len(EPISODES), REGIONS), np.nan)
    observed = set()
    required = (*SCALARS, RATES_KEY)
    with path.open(encoding="utf-8-sig") as log:
        for line_num, line in enumerate(log, 1):
            line = line.strip()
            if not line.startswith("test_episode="):
                continue
            try:
                match = EPISODE_START.match(line)
                if match is None:
                    raise ValueError("invalid test_episode ID")
                episode = int(match[1])
                if episode not in EPISODES or episode in observed:
                    raise ValueError(f"unexpected or duplicate test_episode={episode}")
                fields = {}
                for key, value in FIELD.findall(line[match.end():]):
                    if key not in required:
                        continue
                    if key in fields:
                        raise ValueError(f"duplicate {key}")
                    fields[key] = value
                missing = [key for key in required if key not in fields]
                if missing:
                    raise ValueError("missing " + ", ".join(missing))

                metrics[episode] = [float(fields[key]) for key in SCALARS]
                if not np.isfinite(metrics[episode]).all():
                    raise ValueError("non-finite scalar metric")
                if not ((0 <= metrics[episode, 1:]) & (metrics[episode, 1:] <= 1)).all():
                    raise ValueError("ORR and logged Worst10 must be in [0, 1]")

                listing = fields[RATES_KEY]
                if not (listing.startswith("[") and listing.endswith("]")):
                    raise ValueError(f"expected a bracketed {RATES_KEY} list")
                entries = listing[1:-1].strip()
                for item in entries.split(",") if entries else ():
                    region_text, rate_text = item.split(":")
                    region, rate = int(region_text), float(rate_text)
                    if region not in range(REGIONS):
                        raise ValueError(f"region ID {region} is outside 0..{REGIONS - 1}")
                    if not np.isnan(rates[episode, region]):
                        raise ValueError(f"duplicate region ID {region}")
                    if not 0 <= rate <= 1:
                        raise ValueError(f"region {region} has invalid service rate {rate}")
                    rates[episode, region] = rate
                if np.count_nonzero(np.isfinite(rates[episode])) < WORST_COUNT:
                    raise ValueError(f"bottom-{WORST_COUNT} requires at least {WORST_COUNT} rates")
                observed.add(episode)
            except ValueError as exc:
                raise ValueError(f"{path}:{line_num}: {exc}") from exc
    if absent := sorted(set(EPISODES) - observed):
        raise ValueError(f"{path}: missing test_episode IDs {absent}; expected 0..4")
    return metrics, rates


def available_mean(values, axis):
    count = np.count_nonzero(~np.isnan(values), axis=axis)
    return np.nansum(values, axis=axis) / np.where(count > 0, count, np.nan)


def aggregate_and_audit(paths):
    spatial, curves = {}, {}
    print("Evaluation audit: mean of five episodes per seed, then mean +/- sample SD across seeds")
    print(f"{'Method':<12} {'GMV':>26} {'ORR (%)':>24} "
          f"{'Worst10 log (%)':>24} {'Bottom 15 (%)':>24}")
    for method in METHODS:
        seed_logs = [parse_log(paths[method, seed]) for seed in TRAIN_SEEDS]
        metrics = np.stack([log[0] for log in seed_logs])
        rates = np.stack([log[1] for log in seed_logs])  # [train seed, episode, region]
        ordered = np.sort(rates, axis=-1)  # Missing rates follow the valid ranks.
        worst15 = ordered[..., :WORST_COUNT].mean(axis=-1)
        seed_means = np.concatenate((metrics, worst15[..., None]), axis=-1).mean(axis=1)
        seed_means *= (1, 100, 100, 100)
        means, sds = seed_means.mean(axis=0), seed_means.std(axis=0, ddof=1)
        results = " ".join(
            f"{mean:.6f} +/- {sd:.6f}".rjust(width)
            for mean, sd, width in zip(means, sds, (26, 24, 24, 24))
        )
        print(f"{method:<12} {results}")

        spatial[method] = available_mean(available_mean(rates, axis=1), axis=0) * 100
        seed_curves = available_mean(ordered, axis=1) * 100
        mean_curve = available_mean(seed_curves, axis=0)
        support = np.count_nonzero(np.isfinite(seed_curves), axis=0)
        sd_curve = np.full(REGIONS, np.nan)
        has_sd = support >= 2
        sd_curve[has_sd] = np.nanstd(seed_curves[:, has_sd], axis=0, ddof=1)
        curves[method] = mean_curve, sd_curve
        if np.any(np.isnan(rates)):
            print(f"  {method}: {np.isnan(rates).sum()} omitted episode-region rates, "
                  f"{np.count_nonzero(support == len(TRAIN_SEEDS))}/{REGIONS} ranks "
                  "represented in all three seeds.")
        difference = np.max(np.abs(worst15 - metrics[..., 2])) * 100
        print(f"  Maximum episode-level logged vs. recomputed gap: {difference:.6f} pp")

    mappo = spatial["MAPPO"]
    delta = spatial["TailQ-MAPPO"] - mappo
    print("\nRegion-wise audit")
    print(f"{'Measure':<23} {'Min':>11} {'P5':>11} {'P50':>11} {'P95':>11} {'Max':>11}")
    for label, values in (("MAPPO SR (%)", mappo), ("Delta SR (pp)", delta)):
        valid = values[np.isfinite(values)]
        if not valid.size:
            raise ValueError(f"no observed regions for {label}")
        quantiles = np.percentile(valid, (0, 5, 50, 95, 100))
        print(f"{label:<23} " + " ".join(f"{value:11.6f}" for value in quantiles))
    print(f"Delta SR > 0: {np.count_nonzero(delta > 0)}/{np.isfinite(delta).sum()} "
          f"comparable regions ({REGIONS} grid regions)")
    return mappo, delta, curves


def nyc_hexagons():
    # Full-width geometry in data/read_data.ipynb, before Folium's lon/lat swap.
    dlon = (-73.72 - (-74.04)) / COLS
    dlat = (40.91553 - 40.58) / ROWS
    rows, cols = np.divmod(np.arange(REGIONS), COLS)
    centers = np.column_stack((
        -74.04 + cols * dlon,
        40.91553 - (rows + 0.5 * (cols % 2 == 0)) * dlat,
    ))
    offsets = np.array([
        [-1 / 3, 1 / 2], [1 / 3, 1 / 2], [2 / 3, 0],
        [1 / 3, -1 / 2], [-1 / 3, -1 / 2], [-2 / 3, 0],
    ]) * (dlon, dlat)
    return centers[:, None, :] + offsets


def verify_grid_edges(vertices):
    cells = vertices.reshape(ROWS, COLS, 6, 2)
    # Match each vertical and staggered neighbor edge, with endpoints in order.
    pairs = (
        (cells[:-1, :, [3, 4]], cells[1:, :, [1, 0]]),
        (cells[:, :-1:2, [1, 2]], cells[:, 1::2, [5, 4]]),
        (cells[:-1, :-1:2, [2, 3]], cells[1:, 1::2, [0, 5]]),
        (cells[:, 1:-1:2, [2, 3]], cells[:, 2::2, [0, 5]]),
        (cells[1:, 1:-1:2, [1, 2]], cells[:-1, 2::2, [5, 4]]),
    )
    error = max(np.max(np.abs(left - right)) for left, right in pairs)
    if error > 1e-12:
        raise RuntimeError(f"NYC grid edges do not tile (max error {error:.3g} degrees)")
    count = sum(left.size // 4 for left, _ in pairs)
    print(f"NYC Grid143: {count} shared edges matched (max error {error:.3g} degrees)")


def draw_map(fig, ax, cax, title, vertices, values, cmap, norm, ticks, label,
             extend="neither"):
    cmap.set_bad("#E5E7EB")
    polygons = PolyCollection(
        vertices, array=np.ma.masked_invalid(values), cmap=cmap, norm=norm,
        edgecolor="white", linewidth=0.38, rasterized=False,
    )
    ax.add_collection(polygons)
    flat = vertices.reshape(-1, 2)
    lon_min, lat_min = flat.min(axis=0)
    lon_max, lat_max = flat.max(axis=0)
    ax.set(xlim=(lon_min - 0.001, lon_max + 0.001),
           ylim=(lat_min - 0.001, lat_max + 0.001))
    ax.set_aspect(1.0 / np.cos(np.deg2rad(40.75)), anchor="S")
    ax.set_axis_off()
    ax.set_title(title, pad=7)

    colorbar = fig.colorbar(
        polygons, cax=cax, orientation="horizontal", extend=extend, ticks=ticks,
        format=FuncFormatter(lambda value, _: f"{value:g}".replace("-", "\u2212")),
    )
    colorbar.set_label(label, labelpad=3)
    colorbar.outline.set_linewidth(0.6)
    cax.tick_params(length=2.5, width=0.55, pad=2)
    colorbar.solids.set_rasterized(False)
    colorbar.solids.set_edgecolor("face")


def draw_curves(ax, curves):
    styles = {
        "MAPPO": ("#6C7A89", "--", 1.5),
        "FR-MAPPO": ("#2E8B7D", "-.", 1.55),
        "TailQ-MAPPO": ("#2B6CB0", "-", 1.85),
    }
    ranks = np.arange(1, REGIONS + 1)
    ax.axvspan(1, WORST_COUNT, color="#2B6CB0", alpha=0.08, linewidth=0, zorder=0)
    ax.axvline(WORST_COUNT, color="#8C8C8C", linestyle="--", linewidth=0.9, zorder=1)
    ax.text(17.5, 0.96, "Worst10", transform=ax.get_xaxis_transform(),
            ha="left", va="top", fontsize=7.4, color="#4A5568")
    low, high = 35, 102
    handles = []
    for method in METHODS:
        mean, sd = curves[method]
        color, linestyle, linewidth = styles[method]
        lower, upper = mean - sd, mean + sd
        low = min(low, 5 * np.floor((np.nanmin(np.fmin(lower, mean)) - 2) / 5))
        high = max(high, np.ceil(np.nanmax(np.fmax(upper, mean)) + 2))
        ax.fill_between(ranks, lower, upper, color=color, alpha=0.16, linewidth=0)
        line, = ax.plot(ranks, mean, color=color, linestyle=linestyle,
                        linewidth=linewidth, label=method)
        handles.append(line)
    ax.set_title("(c) Ranked Regional Service Rate", pad=7)
    ax.set(xlabel="Region Rank (Ascending Service Rate)", ylabel="Regional Service Rate (%)",
           xlim=(1, REGIONS), ylim=(low, high), xticks=(1, 15, 40, 70, 100, REGIONS),
           yticks=np.arange(10 * np.ceil(low / 10), high + 1, 10))
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=3, width=0.6, pad=3)
    ax.set_axisbelow(True)
    ax.grid(axis="y", linestyle="--", linewidth=0.45, alpha=0.25, color="#B0B0B0")
    ax.legend(handles=handles[::-1], loc="lower right", frameon=False,
              handlelength=2.2, borderaxespad=0.7)


def verify_boundaries(fig, map_a, map_b, curve, cbar_a, cbar_b):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels = [map_a.title, map_b.title, curve.title, *curve.texts,
              *curve.get_legend().get_texts()]
    for ax in (curve, cbar_a, cbar_b):
        for axis in (ax.xaxis, ax.yaxis):
            labels.extend((axis.label, axis.get_offset_text(), *axis.get_ticklabels()))
    inverse = fig.transFigure.inverted()
    for label in labels:
        if not label.get_visible() or not label.get_text():
            continue
        box = label.get_window_extent(renderer).transformed(inverse)
        if not (0.01 < box.x0 and box.x1 < 0.99 and 0.01 < box.y0 and box.y1 < 0.99):
            raise RuntimeError(f"Figure text outside layout bounds: {label.get_text()!r} "
                               f"(normalized bounds {box.extents})")
    ylabel = curve.yaxis.label.get_window_extent(renderer)
    if any(ylabel.overlaps(ax.get_tightbbox(renderer)) for ax in (map_b, cbar_b)):
        raise RuntimeError("Panel (c) y-axis label overlaps Panel (b) or its colorbar")
    print("Layout verified: all labels inside figure bounds, with no Panel (b)/(c) overlap")


def export_figure(output_dir, vertices, mappo, delta, curves):
    settings = {
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "axes.titlesize": 9.0, "axes.titleweight": "bold", "axes.labelsize": 8.4,
        "xtick.labelsize": 7.8, "ytick.labelsize": 7.8, "legend.fontsize": 8.0,
        "axes.linewidth": 0.6, "axes.unicode_minus": True,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "path",
        "savefig.bbox": None,
    }
    with plt.rc_context(settings):
        fig = plt.figure(figsize=(8.6, 3.45), dpi=300, layout="none", facecolor="white")
        grid = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.0, 1.58],
                               height_ratios=[1.0, 0.065])
        fig.subplots_adjust(left=0.027, right=0.975, bottom=0.145, top=0.88,
                            wspace=0.30, hspace=0.12)
        map_a, map_b, curve = (fig.add_subplot(grid[0, col]) for col in range(3))
        cbar_a, cbar_b = (fig.add_subplot(grid[1, col]) for col in range(2))
        minimum = min(40, 5 * np.floor(np.nanmin(mappo) / 5))
        sequential = LinearSegmentedColormap.from_list(
            "YlGnBu_truncated", plt.get_cmap("YlGnBu")(np.linspace(0.06, 0.95, 256)),
        )
        draw_map(fig, map_a, cbar_a, "(a) MAPPO Service Rate", vertices, mappo,
                 sequential, Normalize(minimum, 100),
                 np.arange(100, minimum - 1, -15)[::-1], "Regional Service Rate (%)")

        absolute_gain = np.abs(delta[np.isfinite(delta)])
        limit = 6 * max(1, int(np.ceil(np.percentile(absolute_gain, 98) / 6)))
        outside = np.count_nonzero(absolute_gain > limit)
        diverging = LinearSegmentedColormap.from_list(
            "ServiceRateGain", ["#B83B2A", "#DE8A73", "#F7F9FB", "#6BA3D6", "#1B4F8A"],
            N=257,
        )
        draw_map(fig, map_b, cbar_b, "(b) Spatial Gain (TailQ \u2212 MAPPO)", vertices, delta,
                 diverging, TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit),
                 np.linspace(-limit, limit, 5), "Service Rate Gain ΔSR (pp)",
                 extend="both" if outside else "neither")
        print(f"Spatial gain color scale: +/-{limit} pp; {outside} regions beyond the limits")

        draw_curves(curve, curves)
        try:
            verify_boundaries(fig, map_a, map_b, curve, cbar_a, cbar_b)
            output_dir.mkdir(parents=True, exist_ok=True)
            for extension in ("pdf", "svg", "png"):
                output = output_dir / f"{FIGURE_NAME}.{extension}"
                fig.savefig(output, **({"dpi": 300} if extension == "png" else {}))
                print(f"Saved {output}")
        finally:
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR,
                        help=f"directory with the three method subdirectories ({DEFAULT_LOG_DIR})")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help=f"directory for the PDF, SVG and PNG ({DEFAULT_OUTPUT_DIR})")
    args = parser.parse_args()
    try:
        mappo, delta, curves = aggregate_and_audit(resolve_logs(args.log_dir))
        vertices = nyc_hexagons()
        verify_grid_edges(vertices)
        export_figure(args.output_dir.resolve(), vertices, mappo, delta, curves)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    main()
