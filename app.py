import time

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st


def create_problem(
    problem_name: str,
    grid_size: int,
    plate_separation: float = 1 / 3,
    plate_length: float = 1 / 2,
) -> tuple[np.ndarray, np.ndarray]:
    potential = np.zeros((grid_size, grid_size), dtype=float)
    fixed_mask = np.zeros_like(potential, dtype=bool)

    fixed_mask[0, :] = True
    fixed_mask[-1, :] = True
    fixed_mask[:, 0] = True
    fixed_mask[:, -1] = True

    if problem_name == "Square prism":
        inner_size = max(3, int(0.3 * grid_size))
        if inner_size % 2 == 0:
            inner_size += 1
        start = (grid_size - inner_size) // 2
        end = start + inner_size
        potential[:, :] = 0.0
        fixed_mask[start:end, start:end] = True
        potential[start:end, start:end] = 1.0
        return potential, fixed_mask

    potential[:, :] = 0.0
    plate_half_length = max(2, int(0.5 * plate_length * grid_size))
    center_row = grid_size // 2
    plate_top = center_row - plate_half_length
    plate_bottom = center_row + plate_half_length
    center_col = grid_size // 2
    half_separation = max(2, int(0.5 * plate_separation * grid_size))
    left_plate = center_col - half_separation
    right_plate = center_col + half_separation

    fixed_mask[plate_top:plate_bottom, left_plate] = True
    fixed_mask[plate_top:plate_bottom, right_plate] = True
    potential[plate_top:plate_bottom, left_plate] = 1.0
    potential[plate_top:plate_bottom, right_plate] = -1.0

    return potential, fixed_mask


def build_plate_mask(
    problem_name: str,
    grid_size: int,
    plate_separation: float = 1 / 3,
    plate_length: float = 1 / 2,
) -> np.ndarray:
    plate_mask = np.zeros((grid_size, grid_size), dtype=bool)

    if problem_name == "Finite capacitor plates":
        plate_half_length = max(2, int(0.5 * plate_length * grid_size))
        center_row = grid_size // 2
        plate_top = center_row - plate_half_length
        plate_bottom = center_row + plate_half_length
        center_col = grid_size // 2
        half_separation = max(2, int(0.5 * plate_separation * grid_size))
        left_plate = center_col - half_separation
        right_plate = center_col + half_separation
        plate_mask[plate_top:plate_bottom, left_plate] = True
        plate_mask[plate_top:plate_bottom, right_plate] = True

    return plate_mask


def solve_laplace(
    initial_potential: np.ndarray,
    fixed_mask: np.ndarray,
    method: str,
    max_iterations: int,
    tolerance: float,
    omega: float,
    snapshot_interval: int = 25,
) -> dict[str, np.ndarray | float | int | bool]:
    potential = initial_potential.copy()
    history = []
    snapshots = [potential.copy()]
    start_time = time.perf_counter()

    for iteration in range(1, max_iterations + 1):
        max_change = 0.0

        if method == "Jacobi":
            updated = potential.copy()
            updated[1:-1, 1:-1] = 0.25 * (
                potential[:-2, 1:-1]
                + potential[2:, 1:-1]
                + potential[1:-1, :-2]
                + potential[1:-1, 2:]
            )
            updated[fixed_mask] = initial_potential[fixed_mask]
            max_change = float(np.max(np.abs(updated - potential)))
            potential = updated
        else:
            effective_omega = 1.0 if method == "Gauss-Seidel" else omega
            for row in range(1, potential.shape[0] - 1):
                for col in range(1, potential.shape[1] - 1):
                    if fixed_mask[row, col]:
                        continue
                    relaxed_value = 0.25 * (
                        potential[row - 1, col]
                        + potential[row + 1, col]
                        + potential[row, col - 1]
                        + potential[row, col + 1]
                    )
                    new_value = (1.0 - effective_omega) * potential[row, col] + effective_omega * relaxed_value
                    change = abs(new_value - potential[row, col])
                    if change > max_change:
                        max_change = float(change)
                    potential[row, col] = new_value

            potential[fixed_mask] = initial_potential[fixed_mask]

        history.append(max_change)
        if iteration % snapshot_interval == 0 or max_change < tolerance:
            snapshots.append(potential.copy())
        if max_change < tolerance:
            break

    runtime = time.perf_counter() - start_time
    converged = bool(history and history[-1] < tolerance)

    return {
        "potential": potential,
        "history": np.array(history, dtype=float),
        "iterations": len(history),
        "final_residual": float(history[-1]) if history else 0.0,
        "converged": converged,
        "runtime": runtime,
        "snapshots": snapshots,
    }


def compute_field(potential: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dvy, dvx = np.gradient(potential)
    ex = -dvx
    ey = -dvy
    return ex, ey


def plot_potential_and_field(
    potential: np.ndarray,
    field_stride: int,
    title: str,
    problem_name: str,
    plate_separation: float = 1 / 3,
    plate_length: float = 1 / 2,
    tracer_points: np.ndarray | None = None,
    tracer_trails: list[np.ndarray] | None = None,
    pulse_phase: float = 0.0,
    show_streamlines: bool = False,
) -> plt.Figure:
    ex, ey = compute_field(potential)
    rows, cols = potential.shape
    y_coords, x_coords = np.mgrid[0:rows, 0:cols]

    figure, axis = plt.subplots(figsize=(6.4, 5.2))
    image = axis.imshow(potential, cmap="coolwarm", origin="lower")
    contour_alpha = 0.25 + 0.55 * (0.5 + 0.5 * np.sin(pulse_phase))
    contour_width = 0.45 + 0.45 * (0.5 + 0.5 * np.sin(pulse_phase + 0.7))
    axis.contour(potential, levels=10, colors="black", linewidths=contour_width, alpha=contour_alpha, origin="lower")
    axis.quiver(
        x_coords[::field_stride, ::field_stride],
        y_coords[::field_stride, ::field_stride],
        ex[::field_stride, ::field_stride],
        ey[::field_stride, ::field_stride],
        color="white",
        pivot="mid",
        scale=10,
        width=0.007,
        headwidth=4.5,
        headlength=6.5,
        headaxislength=5.5,
        alpha=0.95,
    )
    if show_streamlines:
        axis.streamplot(
            x_coords,
            y_coords,
            ex,
            ey,
            color="#f8f9fa",
            density=1.05,
            linewidth=0.75,
            arrowsize=0.7,
            minlength=0.1,
            maxlength=4.0,
            zorder=2,
        )
    if tracer_trails:
        tail_count = len(tracer_trails)
        for idx, trail in enumerate(tracer_trails):
            if trail.size == 0:
                continue
            alpha = 0.12 + 0.55 * ((idx + 1) / tail_count)
            size = 12 + 16 * ((idx + 1) / tail_count)
            axis.scatter(
                trail[:, 0],
                trail[:, 1],
                s=size,
                c="#ffd166",
                alpha=alpha,
                edgecolors="none",
                zorder=4,
            )
    if tracer_points is not None and tracer_points.size > 0:
        axis.scatter(
            tracer_points[:, 0],
            tracer_points[:, 1],
            s=44 + 12 * (0.5 + 0.5 * np.sin(pulse_phase)),
            c="#ffd166",
            edgecolors="black",
            linewidths=0.5,
            zorder=5,
        )
    axis.set_title(title)
    axis.set_xlabel("x")
    axis.set_ylabel("y")
    if problem_name == "Finite capacitor plates":
        rows, cols = potential.shape
        plate_half_length = max(2, int(0.5 * plate_length * rows))
        center_row = rows // 2
        plate_top = center_row - plate_half_length
        plate_bottom = center_row + plate_half_length
        center_col = cols // 2
        half_separation = max(2, int(0.5 * plate_separation * cols))
        left_plate = center_col - half_separation
        right_plate = center_col + half_separation
        axis.plot([left_plate, left_plate], [plate_top, plate_bottom], color="yellow", linewidth=3)
        axis.plot([right_plate, right_plate], [plate_top, plate_bottom], color="cyan", linewidth=3)
        axis.text(left_plate - 2, plate_bottom + 2, "+1 V plate", color="yellow", fontsize=10, weight="bold")
        axis.text(right_plate - 2, plate_bottom + 2, "-1 V plate", color="cyan", fontsize=10, weight="bold")
    else:
        rows, cols = potential.shape
        inner_size = max(3, int(0.3 * rows))
        if inner_size % 2 == 0:
            inner_size += 1
        start = (rows - inner_size) // 2
        end = start + inner_size
        axis.plot(
            [start - 0.5, end - 0.5, end - 0.5, start - 0.5, start - 0.5],
            [start - 0.5, start - 0.5, end - 0.5, end - 0.5, start - 0.5],
            color="yellow",
            linewidth=2.5,
        )
        axis.text(start - 1.0, end + 1.5, "Inner conductor: 1 V", color="yellow", fontsize=10, weight="bold")
        axis.text(cols / 2 - 7, rows - 2.5, "Outer boundary: 0 V", color="black", fontsize=10, weight="bold")
    figure.colorbar(image, ax=axis, shrink=0.88, label="Potential V")
    figure.tight_layout()
    return figure


def plot_convergence(histories: dict[str, np.ndarray]) -> plt.Figure:
    figure, axis = plt.subplots(figsize=(6.4, 3.6))
    for label, history in histories.items():
        if history.size == 0:
            continue
        axis.semilogy(np.arange(1, history.size + 1), history, linewidth=2, label=label)

    axis.set_title("Convergence History")
    axis.set_xlabel("Iteration")
    axis.set_ylabel("Max update")
    axis.grid(True, alpha=0.3)
    if histories:
        axis.legend()
    figure.tight_layout()
    return figure


def plot_partial_convergence(history: np.ndarray, label: str) -> plt.Figure:
    figure, axis = plt.subplots(figsize=(6.4, 3.6))
    if history.size > 0:
        axis.semilogy(np.arange(1, history.size + 1), history, linewidth=2, label=label)
        axis.legend()
    axis.set_title("Convergence History")
    axis.set_xlabel("Iteration")
    axis.set_ylabel("Max update")
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    return figure


def generate_tracer_paths(
    potential: np.ndarray,
    problem_name: str,
    num_particles: int,
    num_steps: int,
    plate_separation: float = 1 / 3,
    plate_length: float = 1 / 2,
    step_size: float = 0.7,
) -> list[np.ndarray]:
    ex, ey = compute_field(potential)
    rows, cols = potential.shape
    plate_mask = build_plate_mask(problem_name, rows, plate_separation, plate_length)

    if problem_name == "Square prism":
        center_x = 0.5 * (cols - 1)
        center_y = 0.5 * (rows - 1)
        points_per_edge = max(3, num_particles // 4)
        edge_param = np.linspace(-1.0, 1.0, points_per_edge)
        unit_square_points = np.vstack(
            (
                np.column_stack((edge_param, np.full(points_per_edge, -1.0))),
                np.column_stack((np.full(points_per_edge, 1.0), edge_param)),
                np.column_stack((edge_param[::-1], np.full(points_per_edge, 1.0))),
                np.column_stack((np.full(points_per_edge, -1.0), edge_param[::-1])),
            )
        )
        inner_size = max(3, int(0.3 * rows))
        if inner_size % 2 == 0:
            inner_size += 1
        start_half_width = 0.5 * inner_size
        end_half_width = 0.5 * min(rows, cols) - 2.5
        growth = np.linspace(start_half_width, end_half_width, num_steps)
        frames = []
        for half_width in growth:
            points = np.empty_like(unit_square_points)
            points[:, 0] = center_x + half_width * unit_square_points[:, 0]
            points[:, 1] = center_y + half_width * unit_square_points[:, 1]
            points[:, 0] = np.clip(points[:, 0], 1, cols - 2)
            points[:, 1] = np.clip(points[:, 1], 1, rows - 2)
            frames.append(points)
        return frames

    def sample_field_bilinear(x_pos: np.ndarray, y_pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x0 = np.floor(x_pos).astype(int)
        y0 = np.floor(y_pos).astype(int)
        x1 = np.clip(x0 + 1, 0, cols - 1)
        y1 = np.clip(y0 + 1, 0, rows - 1)
        x0 = np.clip(x0, 0, cols - 1)
        y0 = np.clip(y0, 0, rows - 1)

        wx = x_pos - x0
        wy = y_pos - y0
        w00 = (1.0 - wx) * (1.0 - wy)
        w10 = wx * (1.0 - wy)
        w01 = (1.0 - wx) * wy
        w11 = wx * wy

        ex_sample = (
            w00 * ex[y0, x0]
            + w10 * ex[y0, x1]
            + w01 * ex[y1, x0]
            + w11 * ex[y1, x1]
        )
        ey_sample = (
            w00 * ey[y0, x0]
            + w10 * ey[y0, x1]
            + w01 * ey[y1, x0]
            + w11 * ey[y1, x1]
        )
        return ex_sample, ey_sample

    if problem_name == "Finite capacitor plates":
        plate_half_length = max(2, int(0.5 * plate_length * rows))
        center_row = rows // 2
        plate_top = center_row - plate_half_length
        plate_bottom = center_row + plate_half_length
        center_col = cols // 2
        half_separation = max(2, int(0.5 * plate_separation * cols))
        left_plate = center_col - half_separation
        right_plate = center_col + half_separation

        left_count = max(1, num_particles // 2)
        right_count = max(1, num_particles - left_count)
        y_start_left = np.linspace(plate_top, plate_bottom, left_count)
        y_start_right = np.linspace(plate_top, plate_bottom, right_count)
        # Red-side tracers start at the + plate edge and move away to the left.
        x_start_left = np.full(y_start_left.size, max(2.0, left_plate - 1.0))
        # Blue-side tracers start at the extreme right side and move toward the - plate.
        x_start_right = np.full(y_start_right.size, cols - 3.0)
        initial_positions = np.vstack(
            (
                np.column_stack((x_start_left, y_start_left)),
                np.column_stack((x_start_right, y_start_right)),
            )
        )
    else:
        left_count = max(1, num_particles // 2)
        right_count = max(1, num_particles - left_count)
        y_start_left = np.linspace(rows * 0.25, rows * 0.75, left_count)
        x_start_left = np.full(left_count, cols * 0.15)
        y_start_right = np.linspace(rows * 0.25, rows * 0.75, right_count)
        x_start_right = np.full(right_count, cols * 0.72)
        initial_positions = np.vstack(
            (
                np.column_stack((x_start_left, y_start_left)),
                np.column_stack((x_start_right, y_start_right)),
            )
        )
    positions = initial_positions.copy()
    active = np.ones(positions.shape[0], dtype=bool)
    frames = []

    for _ in range(num_steps):
        frames.append(positions.copy())
        if not np.any(active):
            continue

        vx, vy = sample_field_bilinear(positions[:, 0], positions[:, 1])
        magnitude = np.sqrt(vx**2 + vy**2)
        magnitude[magnitude == 0.0] = 1.0

        positions[active, 0] += step_size * (vx[active] / magnitude[active])
        positions[active, 1] += step_size * (vy[active] / magnitude[active])

        positions[:, 0] = np.clip(positions[:, 0], 1, cols - 2)
        positions[:, 1] = np.clip(positions[:, 1], 1, rows - 2)
        sample_x = np.clip(np.round(positions[:, 0]).astype(int), 0, cols - 1)
        sample_y = np.clip(np.round(positions[:, 1]).astype(int), 0, rows - 1)

        escaped = (
            (positions[:, 0] <= 1)
            | (positions[:, 0] >= cols - 2)
            | (positions[:, 1] <= 1)
            | (positions[:, 1] >= rows - 2)
        )
        weak_field = magnitude < 1e-4
        on_plate = plate_mask[sample_y, sample_x]
        active[escaped | weak_field | on_plate] = False

    return frames


def animate_solver(
    snapshots: list[np.ndarray],
    history: np.ndarray,
    field_stride: int,
    title: str,
    plate_separation: float,
    plate_length: float,
    frame_delay: float,
) -> None:
    plot_placeholder = st.empty()
    curve_placeholder = st.empty()
    status_placeholder = st.empty()
    total_frames = max(1, len(snapshots) - 1)
    points_per_frame = max(1, len(history) // total_frames) if history.size else 1

    for index, snapshot in enumerate(snapshots, start=1):
        upto = min(len(history), index * points_per_frame)
        plot_placeholder.pyplot(
            plot_potential_and_field(
                snapshot,
                field_stride=field_stride,
                title=f"{title} | iteration frame {index}/{len(snapshots)}",
                problem_name=title.split(":")[0],
                plate_separation=plate_separation,
                plate_length=plate_length,
            ),
            clear_figure=True,
        )
        curve_placeholder.pyplot(
            plot_partial_convergence(history[:upto], title),
            clear_figure=True,
        )
        status_placeholder.caption(f"Solver animation frame {index} of {len(snapshots)}")
        time.sleep(frame_delay)


def animate_tracers(
    potential: np.ndarray,
    field_stride: int,
    title: str,
    problem_name: str,
    tracer_frames: list[np.ndarray],
    plate_separation: float,
    plate_length: float,
    frame_delay: float,
) -> None:
    tracer_placeholder = st.empty()
    status_placeholder = st.empty()
    tail_window = 12
    for index, tracer_points in enumerate(tracer_frames, start=1):
        start = max(0, index - tail_window)
        trails = tracer_frames[start:index]
        tracer_placeholder.pyplot(
            plot_potential_and_field(
                potential,
                field_stride=field_stride,
                title=f"{title} | field tracer motion",
                problem_name=problem_name,
                plate_separation=plate_separation,
                plate_length=plate_length,
                tracer_points=tracer_points,
                tracer_trails=trails,
                pulse_phase=0.9 * index,
                show_streamlines=True,
            ),
            clear_figure=True,
        )
        status_placeholder.caption(f"Field motion frame {index} of {len(tracer_frames)}")
        time.sleep(frame_delay)


def animate_solver_and_tracers(
    snapshots: list[np.ndarray],
    history: np.ndarray,
    tracer_frames: list[np.ndarray],
    field_stride: int,
    title: str,
    problem_name: str,
    plate_separation: float,
    plate_length: float,
    frame_delay: float,
    max_frames: int = 12,
) -> None:
    solver_col, tracer_col = st.columns(2)
    with solver_col:
        solver_plot_placeholder = st.empty()
        curve_placeholder = st.empty()
    with tracer_col:
        tracer_plot_placeholder = st.empty()
    status_placeholder = st.empty()

    total_frames = max(len(snapshots), len(tracer_frames), 1)
    total_frames = min(total_frames, max_frames)
    solver_den = max(1, total_frames - 1)
    tracer_den = max(1, total_frames - 1)

    for index in range(total_frames):
        solver_idx = min(len(snapshots) - 1, int(round(index * (len(snapshots) - 1) / solver_den))) if snapshots else 0
        tracer_idx = min(len(tracer_frames) - 1, int(round(index * (len(tracer_frames) - 1) / tracer_den))) if tracer_frames else 0
        upto = min(len(history), (solver_idx + 1) * max(1, len(history) // max(1, len(snapshots) - 1))) if history.size else 0

        if snapshots:
            solver_plot_placeholder.pyplot(
                plot_potential_and_field(
                    snapshots[solver_idx],
                    field_stride=field_stride,
                    title=f"{title} | solver frame {solver_idx + 1}/{len(snapshots)}",
                    problem_name=problem_name,
                    plate_separation=plate_separation,
                    plate_length=plate_length,
                ),
                clear_figure=True,
            )
        curve_placeholder.pyplot(
            plot_partial_convergence(history[:upto], title),
            clear_figure=True,
        )

        if tracer_frames:
            trail_start = max(0, tracer_idx - 6)
            tracer_plot_placeholder.pyplot(
                plot_potential_and_field(
                    snapshots[-1] if snapshots else np.zeros((21, 21)),
                    field_stride=field_stride,
                    title=f"{title} | tracer frame {tracer_idx + 1}/{len(tracer_frames)}",
                    problem_name=problem_name,
                    plate_separation=plate_separation,
                    plate_length=plate_length,
                    tracer_points=tracer_frames[tracer_idx],
                    tracer_trails=tracer_frames[trail_start : tracer_idx + 1],
                    pulse_phase=0.9 * index,
                    show_streamlines=True,
                ),
                clear_figure=True,
            )

        status_placeholder.caption(f"Combined animation frame {index + 1} of {total_frames}")
        time.sleep(frame_delay)


def create_charge_problem(grid_size: int, charge_strength: float, charge_radius: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    potential = np.zeros((grid_size, grid_size), dtype=float)
    fixed_mask = np.zeros_like(potential, dtype=bool)
    source_term = np.zeros_like(potential, dtype=float)

    fixed_mask[0, :] = True
    fixed_mask[-1, :] = True
    fixed_mask[:, 0] = True
    fixed_mask[:, -1] = True

    center = grid_size // 2
    row_idx, col_idx = np.indices((grid_size, grid_size))
    charge_mask = (row_idx - center) ** 2 + (col_idx - center) ** 2 <= charge_radius**2
    source_term[charge_mask] = charge_strength / max(1, np.count_nonzero(charge_mask))
    return potential, fixed_mask, source_term


def solve_poisson(
    initial_potential: np.ndarray,
    fixed_mask: np.ndarray,
    source_term: np.ndarray,
    method: str,
    max_iterations: int,
    tolerance: float,
    omega: float,
) -> dict[str, np.ndarray | float | int | bool]:
    potential = initial_potential.copy()
    history = []
    start_time = time.perf_counter()

    for _ in range(max_iterations):
        max_change = 0.0
        if method == "Jacobi":
            updated = potential.copy()
            updated[1:-1, 1:-1] = 0.25 * (
                potential[:-2, 1:-1]
                + potential[2:, 1:-1]
                + potential[1:-1, :-2]
                + potential[1:-1, 2:]
                + source_term[1:-1, 1:-1]
            )
            updated[fixed_mask] = initial_potential[fixed_mask]
            max_change = float(np.max(np.abs(updated - potential)))
            potential = updated
        else:
            effective_omega = 1.0 if method == "Gauss-Seidel" else omega
            for row in range(1, potential.shape[0] - 1):
                for col in range(1, potential.shape[1] - 1):
                    if fixed_mask[row, col]:
                        continue
                    relaxed_value = 0.25 * (
                        potential[row - 1, col]
                        + potential[row + 1, col]
                        + potential[row, col - 1]
                        + potential[row, col + 1]
                        + source_term[row, col]
                    )
                    new_value = (1.0 - effective_omega) * potential[row, col] + effective_omega * relaxed_value
                    change = abs(new_value - potential[row, col])
                    if change > max_change:
                        max_change = float(change)
                    potential[row, col] = new_value

            potential[fixed_mask] = initial_potential[fixed_mask]

        history.append(max_change)
        if max_change < tolerance:
            break

    runtime = time.perf_counter() - start_time
    converged = bool(history and history[-1] < tolerance)
    return {
        "potential": potential,
        "history": np.array(history, dtype=float),
        "iterations": len(history),
        "final_residual": float(history[-1]) if history else 0.0,
        "converged": converged,
        "runtime": runtime,
    }


def plot_charge_problem(
    potential: np.ndarray,
    field_stride: int,
    title: str,
    tracer_points: np.ndarray | None = None,
    tracer_trails: list[np.ndarray] | None = None,
    pulse_phase: float = 0.0,
    show_streamlines: bool = False,
) -> plt.Figure:
    ex, ey = compute_field(potential)
    rows, cols = potential.shape
    y_coords, x_coords = np.mgrid[0:rows, 0:cols]
    center = rows // 2

    figure, axis = plt.subplots(figsize=(6.4, 5.2))
    image = axis.imshow(potential, cmap="magma", origin="lower")
    contour_alpha = 0.25 + 0.55 * (0.5 + 0.5 * np.sin(pulse_phase))
    contour_width = 0.45 + 0.45 * (0.5 + 0.5 * np.sin(pulse_phase + 0.7))
    axis.contour(potential, levels=10, colors="white", linewidths=contour_width, alpha=contour_alpha, origin="lower")
    axis.quiver(
        x_coords[::field_stride, ::field_stride],
        y_coords[::field_stride, ::field_stride],
        ex[::field_stride, ::field_stride],
        ey[::field_stride, ::field_stride],
        color="#9bf6ff",
        pivot="mid",
        scale=12,
        width=0.007,
        alpha=0.95,
    )
    if show_streamlines:
        axis.streamplot(
            x_coords,
            y_coords,
            ex,
            ey,
            color="#e9ecef",
            density=1.05,
            linewidth=0.75,
            arrowsize=0.7,
            minlength=0.1,
            maxlength=4.0,
            zorder=2,
        )
    if tracer_trails:
        tail_count = len(tracer_trails)
        for idx, trail in enumerate(tracer_trails):
            if trail.size == 0:
                continue
            alpha = 0.12 + 0.55 * ((idx + 1) / tail_count)
            size = 12 + 16 * ((idx + 1) / tail_count)
            axis.scatter(
                trail[:, 0],
                trail[:, 1],
                s=size,
                c="#ffd166",
                alpha=alpha,
                edgecolors="none",
                zorder=4,
            )
    if tracer_points is not None and tracer_points.size > 0:
        axis.scatter(
            tracer_points[:, 0],
            tracer_points[:, 1],
            s=44 + 12 * (0.5 + 0.5 * np.sin(pulse_phase)),
            c="#ffd166",
            edgecolors="black",
            linewidths=0.5,
            zorder=5,
        )
    axis.scatter([center], [center], s=42, c="#d00000", edgecolors="black", linewidths=0.55, zorder=6)
    axis.text(center + 1.5, center + 1.5, "Charge", color="#d00000", fontsize=10, weight="bold")
    axis.set_title(title)
    axis.set_xlabel("x")
    axis.set_ylabel("y")
    figure.colorbar(image, ax=axis, shrink=0.88, label="Potential V")
    figure.tight_layout()
    return figure


def generate_charge_tracer_paths(
    potential: np.ndarray,
    num_particles: int,
    num_steps: int,
    step_size: float = 0.4,
) -> list[np.ndarray]:
    ex, ey = compute_field(potential)
    rows, cols = potential.shape
    center_x = 0.5 * (cols - 1)
    center_y = 0.5 * (rows - 1)
    angles = np.linspace(0.0, 2.0 * np.pi, max(4, num_particles), endpoint=False)
    start_radius = max(2.5, 0.12 * rows)
    positions = np.column_stack((center_x + start_radius * np.cos(angles), center_y + start_radius * np.sin(angles)))
    active = np.ones(positions.shape[0], dtype=bool)
    frames = []

    def sample_field_bilinear(x_pos: np.ndarray, y_pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x0 = np.floor(x_pos).astype(int)
        y0 = np.floor(y_pos).astype(int)
        x1 = np.clip(x0 + 1, 0, cols - 1)
        y1 = np.clip(y0 + 1, 0, rows - 1)
        x0 = np.clip(x0, 0, cols - 1)
        y0 = np.clip(y0, 0, rows - 1)
        wx = x_pos - x0
        wy = y_pos - y0
        w00 = (1.0 - wx) * (1.0 - wy)
        w10 = wx * (1.0 - wy)
        w01 = (1.0 - wx) * wy
        w11 = wx * wy
        vx = w00 * ex[y0, x0] + w10 * ex[y0, x1] + w01 * ex[y1, x0] + w11 * ex[y1, x1]
        vy = w00 * ey[y0, x0] + w10 * ey[y0, x1] + w01 * ey[y1, x0] + w11 * ey[y1, x1]
        return vx, vy

    for _ in range(num_steps):
        frames.append(positions.copy())
        if not np.any(active):
            continue
        vx, vy = sample_field_bilinear(positions[:, 0], positions[:, 1])
        mag = np.sqrt(vx**2 + vy**2)
        mag[mag == 0.0] = 1.0
        positions[active, 0] += step_size * (vx[active] / mag[active])
        positions[active, 1] += step_size * (vy[active] / mag[active])
        positions[:, 0] = np.clip(positions[:, 0], 1, cols - 2)
        positions[:, 1] = np.clip(positions[:, 1], 1, rows - 2)
        escaped = (
            (positions[:, 0] <= 1)
            | (positions[:, 0] >= cols - 2)
            | (positions[:, 1] <= 1)
            | (positions[:, 1] >= rows - 2)
        )
        active[escaped | (mag < 1e-4)] = False

    return frames


def animate_charge_tracers(
    potential: np.ndarray,
    field_stride: int,
    title: str,
    tracer_frames: list[np.ndarray],
    frame_delay: float,
) -> None:
    plot_placeholder = st.empty()
    status_placeholder = st.empty()
    tail_window = 12
    for index, points in enumerate(tracer_frames, start=1):
        trail_start = max(0, index - tail_window)
        plot_placeholder.pyplot(
            plot_charge_problem(
                potential,
                field_stride=field_stride,
                title=f"{title} | charge-field tracer motion",
                tracer_points=points,
                tracer_trails=tracer_frames[trail_start:index],
                pulse_phase=0.9 * index,
                show_streamlines=True,
            ),
            clear_figure=True,
        )
        status_placeholder.caption(f"Charge field motion frame {index} of {len(tracer_frames)}")
        time.sleep(frame_delay)


def plot_charge_centerline(potential: np.ndarray, charge_strength: float) -> plt.Figure:
    figure, axis = plt.subplots(figsize=(6.4, 3.6))
    center = potential.shape[0] // 2
    distances = np.arange(1, center)
    numerical = potential[center, center + 1 : center + 1 + distances.size]
    reference = charge_strength / distances
    reference *= numerical[0] / reference[0] if reference.size and numerical.size and reference[0] != 0 else 1.0

    axis.plot(distances, numerical, linewidth=2, label="Numerical")
    axis.plot(distances, reference, linestyle="--", linewidth=2, label="Scaled 1/r reference")
    axis.set_title("Centerline Potential Comparison")
    axis.set_xlabel("Grid distance from center")
    axis.set_ylabel("Potential")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    return figure


def compute_fringing_strength(potential: np.ndarray, plate_separation: float, plate_length: float) -> float:
    ex, ey = compute_field(potential)
    field_magnitude = np.sqrt(ex**2 + ey**2)
    rows, cols = potential.shape
    plate_half_length = max(2, int(0.5 * plate_length * rows))
    center_row = rows // 2
    plate_top = center_row - plate_half_length
    plate_bottom = center_row + plate_half_length
    center_col = cols // 2
    half_separation = max(2, int(0.5 * plate_separation * cols))
    left_plate = center_col - half_separation
    right_plate = center_col + half_separation

    outside_gap = np.ones_like(field_magnitude, dtype=bool)
    outside_gap[plate_top:plate_bottom, left_plate:right_plate + 1] = False
    return float(np.mean(field_magnitude[outside_gap]))


def plot_fringing_study(
    grid_size: int,
    method_name: str,
    max_iterations: int,
    tolerance: float,
    omega: float,
    plate_length: float,
) -> plt.Figure:
    separations = np.linspace(0.16, 0.64, 7)
    strengths = []

    for separation in separations:
        initial_potential, fixed_mask = create_problem(
            "Finite capacitor plates",
            grid_size,
            plate_separation=float(separation),
            plate_length=plate_length,
        )
        result = solve_laplace(
            initial_potential=initial_potential,
            fixed_mask=fixed_mask,
            method=method_name,
            max_iterations=max_iterations,
            tolerance=tolerance,
            omega=omega,
        )
        strengths.append(compute_fringing_strength(result["potential"], float(separation), plate_length))

    figure, axis = plt.subplots(figsize=(6.4, 3.6))
    axis.plot(separations, strengths, marker="o", linewidth=2, color="#005f73")
    axis.set_title("Fringing Field Strength vs Plate Separation")
    axis.set_xlabel("Plate separation / box size")
    axis.set_ylabel("Mean field magnitude outside central gap")
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    return figure


def plot_method_scaling_study(
    problem_name: str,
    max_grid_size: int,
    tolerance: float,
    omega: float,
    max_iterations: int,
    plate_separation: float,
    plate_length: float,
) -> plt.Figure:
    grid_sizes = list(range(21, max_grid_size + 1, 10))
    if grid_sizes[-1] != max_grid_size and max_grid_size % 2 == 1:
        grid_sizes.append(max_grid_size)

    jacobi_iterations = []
    sor_iterations = []

    for size in grid_sizes:
        initial_potential, fixed_mask = create_problem(
            problem_name,
            size,
            plate_separation=plate_separation,
            plate_length=plate_length,
        )
        jacobi_result = solve_laplace(initial_potential, fixed_mask, "Jacobi", max_iterations, tolerance, omega)
        sor_result = solve_laplace(initial_potential, fixed_mask, "SOR", max_iterations, tolerance, omega)
        jacobi_iterations.append(int(jacobi_result["iterations"]))
        sor_iterations.append(int(sor_result["iterations"]))

    figure, axis = plt.subplots(figsize=(6.4, 3.8))
    axis.plot(grid_sizes, jacobi_iterations, marker="o", linewidth=2, label="Jacobi")
    axis.plot(grid_sizes, sor_iterations, marker="s", linewidth=2, label="SOR")
    axis.set_title("Method Scaling Study")
    axis.set_xlabel("Grid size L")
    axis.set_ylabel("Iterations to converge")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    return figure


def compute_wire_field_profile(
    wire_length: float,
    current: float,
    max_distance: float,
    integration_steps: int,
    num_points: int = 120,
) -> tuple[np.ndarray, np.ndarray]:
    distances = np.linspace(0.05, max_distance, num_points)
    z_values = np.linspace(-wire_length / 2, wire_length / 2, integration_steps)
    if integration_steps > 1:
        dz = z_values[1] - z_values[0]
    else:
        dz = wire_length

    field_values = []
    for x_pos in distances:
        integrand = current * x_pos / (x_pos**2 + z_values**2) ** 1.5
        field_values.append(np.sum(integrand) * dz)

    return distances, np.array(field_values, dtype=float)


def compute_loop_axis_exact(z_points: np.ndarray, radius: float, current: float, center_z: float) -> np.ndarray:
    return current * radius**2 / (2.0 * (radius**2 + (z_points - center_z) ** 2) ** 1.5)


def compute_single_loop_field(
    observation_points: np.ndarray,
    radius: float,
    current: float,
    center_z: float,
    integration_steps: int,
) -> np.ndarray:
    phi = np.linspace(0.0, 2.0 * np.pi, integration_steps, endpoint=False)
    dphi = 2.0 * np.pi / max(1, integration_steps)

    source_x = radius * np.cos(phi)
    source_y = radius * np.sin(phi)
    source_z = np.full_like(source_x, center_z)
    source_points = np.column_stack((source_x, source_y, source_z))
    dl = np.column_stack((-radius * np.sin(phi), radius * np.cos(phi), np.zeros_like(phi))) * dphi

    obs = np.atleast_2d(observation_points).astype(float)
    displacement = obs[:, None, :] - source_points[None, :, :]
    distance = np.linalg.norm(displacement, axis=2)
    distance_cubed = np.where(distance > 1e-12, distance**3, np.inf)
    cross_term = np.cross(dl[None, :, :], displacement, axis=2)
    return current * np.sum(cross_term / distance_cubed[:, :, None], axis=1)


def compute_helmholtz_profiles(
    radius: float,
    current: float,
    separation: float,
    axis_range: float,
    integration_steps: int,
    num_points: int = 181,
) -> dict[str, np.ndarray | float]:
    z_points = np.linspace(-axis_range, axis_range, num_points)
    x_points = np.linspace(-axis_range, axis_range, num_points)

    loop_1_z = -0.5 * separation
    loop_2_z = 0.5 * separation

    obs_z = np.column_stack((np.zeros_like(z_points), np.zeros_like(z_points), z_points))
    b_loop_1_axis = compute_single_loop_field(obs_z, radius, current, loop_1_z, integration_steps)
    b_loop_2_axis = compute_single_loop_field(obs_z, radius, current, loop_2_z, integration_steps)
    b_axis_vectors = b_loop_1_axis + b_loop_2_axis
    b_axis_numeric = b_axis_vectors[:, 2]

    b_axis_exact = compute_loop_axis_exact(z_points, radius, current, loop_1_z) + compute_loop_axis_exact(
        z_points, radius, current, loop_2_z
    )

    obs_x = np.column_stack((x_points, np.zeros_like(x_points), np.zeros_like(x_points)))
    b_loop_1_x = compute_single_loop_field(obs_x, radius, current, loop_1_z, integration_steps)
    b_loop_2_x = compute_single_loop_field(obs_x, radius, current, loop_2_z, integration_steps)
    b_x_vectors = b_loop_1_x + b_loop_2_x
    b_x_magnitude = np.linalg.norm(b_x_vectors, axis=1)
    b_x_z_component = b_x_vectors[:, 2]

    center_idx = int(np.argmin(np.abs(z_points)))
    center_value = float(abs(b_axis_numeric[center_idx]))
    if center_value > 1e-12:
        uniformity = np.abs(b_axis_numeric - b_axis_numeric[center_idx]) / center_value
    else:
        uniformity = np.zeros_like(b_axis_numeric)

    relative_axis_error = np.abs(b_axis_numeric - b_axis_exact) / np.maximum(np.abs(b_axis_exact), 1e-12)
    window_mask = np.abs(z_points) <= 0.5 * radius
    max_uniformity_center_window = float(np.max(uniformity[window_mask])) if np.any(window_mask) else 0.0

    return {
        "z_points": z_points,
        "b_axis_numeric": b_axis_numeric,
        "b_axis_exact": b_axis_exact,
        "x_points": x_points,
        "b_x_magnitude": b_x_magnitude,
        "b_x_z_component": b_x_z_component,
        "uniformity": uniformity,
        "mean_axis_relative_error": float(np.mean(relative_axis_error)),
        "max_axis_relative_error": float(np.max(relative_axis_error)),
        "max_uniformity_center_window": max_uniformity_center_window,
    }


def plot_helmholtz_geometry(radius: float, separation: float) -> plt.Figure:
    figure, axis = plt.subplots(figsize=(6.4, 3.0))
    loop_1_z = -0.5 * separation
    loop_2_z = 0.5 * separation

    axis.add_patch(plt.Circle((loop_1_z, 0.0), radius, fill=False, ec="#005f73", lw=2.3))
    axis.add_patch(plt.Circle((loop_2_z, 0.0), radius, fill=False, ec="#005f73", lw=2.3))
    axis.axvline(0.0, color="#374151", linestyle="--", linewidth=1.1, alpha=0.8)
    axis.plot([loop_1_z, loop_2_z], [radius + 0.18 * radius, radius + 0.18 * radius], color="#9b2226", linewidth=1.8)
    axis.text(0.0, radius + 0.23 * radius, "separation", ha="center", color="#9b2226", fontsize=10, weight="bold")
    axis.text(loop_1_z - 0.25 * radius, 0.0, "Coil 1", color="#005f73", fontsize=10, weight="bold")
    axis.text(loop_2_z - 0.25 * radius, 0.0, "Coil 2", color="#005f73", fontsize=10, weight="bold")
    axis.text(0.04 * radius, 0.08 * radius, "Center", color="#111827", fontsize=10)
    axis.set_xlim(-1.6 * radius, 1.6 * radius)
    axis.set_ylim(-1.35 * radius, 1.5 * radius)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("z-axis")
    axis.set_yticks([])
    axis.set_title("Helmholtz Coil Geometry (Cross Section)")
    axis.grid(True, alpha=0.2)
    figure.tight_layout()
    return figure


def plot_helmholtz_axis_comparison(
    z_points: np.ndarray,
    b_axis_numeric: np.ndarray,
    b_axis_exact: np.ndarray,
    radius: float,
) -> plt.Figure:
    figure, axis = plt.subplots(figsize=(6.4, 3.6))
    axis.plot(z_points, b_axis_numeric, linewidth=2.2, color="#0a9396", label="Numerical (Biot-Savart)")
    axis.plot(z_points, b_axis_exact, linewidth=2.0, color="#bb3e03", linestyle="--", label="Exact on-axis")
    axis.axvspan(-0.5 * radius, 0.5 * radius, color="#e9f5db", alpha=0.55)
    axis.set_title("Helmholtz Field on z-axis")
    axis.set_xlabel("z position")
    axis.set_ylabel("Bz (relative units)")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    return figure


def plot_helmholtz_x_profile(x_points: np.ndarray, b_x_magnitude: np.ndarray, b_x_z_component: np.ndarray) -> plt.Figure:
    figure, axis = plt.subplots(figsize=(6.4, 3.6))
    axis.plot(x_points, b_x_magnitude, linewidth=2.2, color="#005f73", label="|B| on x-axis")
    axis.plot(x_points, b_x_z_component, linewidth=1.8, color="#9b2226", linestyle="--", label="Bz on x-axis")
    axis.set_title("Helmholtz Field Along x-axis")
    axis.set_xlabel("x position")
    axis.set_ylabel("Field (relative units)")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    return figure


def plot_helmholtz_uniformity(z_points: np.ndarray, uniformity: np.ndarray, radius: float) -> plt.Figure:
    figure, axis = plt.subplots(figsize=(6.4, 3.4))
    axis.plot(z_points, uniformity, linewidth=2.0, color="#3a86ff")
    axis.axvspan(-0.5 * radius, 0.5 * radius, color="#edf6f9", alpha=0.55)
    axis.set_title("Relative Uniformity Error |B(z)-B(0)|/|B(0)|")
    axis.set_xlabel("z position")
    axis.set_ylabel("Relative deviation")
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    return figure


def plot_wire_geometry(wire_length: float) -> plt.Figure:
    figure, axis = plt.subplots(figsize=(6.4, 3.2))
    axis.plot([-wire_length / 2, wire_length / 2], [0, 0], color="black", linewidth=3.2, zorder=3)
    axis.annotate(
        "",
        xy=(0.42 * wire_length, 0.0),
        xytext=(-0.42 * wire_length, 0.0),
        arrowprops=dict(arrowstyle="->", lw=2.2, color="#1f2937"),
        zorder=4,
    )
    axis.text(0.02 * wire_length, 0.10, "Current (I)", fontsize=11, color="#1f2937", weight="bold")

    obs_x, obs_y = 0.0, 1.08
    axis.scatter([obs_x], [obs_y], s=135, c="#ee9b00", edgecolors="black", linewidths=1.0, zorder=6)
    axis.text(obs_x + 0.07, obs_y + 0.06, "Observation Point", color="#7c2d12", fontsize=11, weight="bold")
    axis.annotate(
        "",
        xy=(obs_x, obs_y - 0.06),
        xytext=(obs_x, 0.08),
        arrowprops=dict(arrowstyle="<->", lw=2.0, color="#0f766e"),
        zorder=5,
    )
    axis.text(obs_x + 0.08, 0.52, "Distance x from wire", color="#0f766e", fontsize=10.5, weight="bold")

    ring_center = (0.52 * wire_length, 0.18)
    for idx, ring_r in enumerate((0.10, 0.16, 0.23)):
        axis.add_patch(plt.Circle(ring_center, ring_r, fill=False, ec="#38bdf8", lw=1.6 - 0.25 * idx, alpha=0.8 - 0.18 * idx, zorder=2))

    axis.text(-wire_length / 2, -0.24, "-L", fontsize=11, weight="bold")
    axis.text(wire_length / 2 - 0.20, -0.24, "+L", fontsize=11, weight="bold")
    axis.text(0.0, -0.42, "Finite straight wire along z", ha="center", fontsize=10.5, color="#374151")
    axis.set_xlim(-wire_length * 0.67, wire_length * 0.67)
    axis.set_ylim(-0.54, 1.42)
    axis.set_yticks([])
    axis.set_xlabel("Wire coordinate", fontsize=11)
    axis.set_title("Finite Straight Wire Geometry", fontsize=12)
    axis.grid(True, alpha=0.18, linestyle=":")
    figure.tight_layout()
    return figure


def plot_wire_field_profile(distances: np.ndarray, field_values: np.ndarray) -> plt.Figure:
    figure, axis = plt.subplots(figsize=(6.4, 3.6))
    xmax = float(np.max(distances))
    ymax = float(np.max(field_values))
    ymin = float(np.min(field_values))

    # Near-wire emphasis region and wire marker at x = 0.
    axis.axvspan(0.0, 0.12 * xmax, color="#fee2e2", alpha=0.55, zorder=0)
    axis.axvline(0.0, color="black", linewidth=1.2, zorder=2)
    axis.text(
        0.012 * xmax,
        0.95 * ymax,
        "Wire located at x = 0",
        fontsize=10,
        color="#111827",
        weight="bold",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.2),
    )

    # Smooth prominent curve.
    axis.plot(
        distances,
        field_values,
        linewidth=3.3,
        color="#0f766e",
        solid_capstyle="round",
        zorder=3,
    )

    axis.set_title("Magnetic Field Strength vs Distance from a Straight Wire", fontsize=12.5)
    axis.set_xlabel("Distance from Wire (x)", fontsize=11.5)
    axis.set_ylabel("Relative Magnetic Field Strength (B)", fontsize=11.5)

    left_i = max(1, int(0.03 * len(distances)))
    right_i = min(len(distances) - 2, int(0.82 * len(distances)))
    axis.annotate(
        "Strong field near wire",
        xy=(distances[left_i], field_values[left_i]),
        xytext=(0.17 * xmax, 0.83 * ymax),
        fontsize=10,
        color="#7f1d1d",
        weight="bold",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=1.2),
        arrowprops=dict(arrowstyle="->", color="#7f1d1d", lw=1.0, shrinkA=3, shrinkB=3),
    )
    axis.annotate(
        "Weak field farther away",
        xy=(distances[right_i], field_values[right_i]),
        xytext=(0.70 * xmax, ymin + 0.15 * (ymax - ymin)),
        fontsize=10,
        color="#1f2937",
        weight="bold",
        arrowprops=dict(arrowstyle="->", color="#1f2937", lw=0.95),
    )

    axis.text(
        0.50 * xmax,
        ymin + 0.05 * (ymax - ymin),
        "Magnetic field weakens as distance increases",
        ha="center",
        fontsize=9.5,
        color="#334155",
    )
    axis.text(0.86 * xmax, 0.90 * ymax, r"$B \propto \frac{1}{x}$", fontsize=11, color="#0f172a", weight="bold")
    axis.text(0.09 * xmax, 0.76 * ymax, "Closer = Stronger", fontsize=9.5, color="#7f1d1d")
    axis.text(0.74 * xmax, ymin + 0.09 * (ymax - ymin), "Farther = Weaker", fontsize=9.5, color="#334155")

    axis.set_xlim(0.0, xmax * 1.02)
    tick_step = 0.5
    axis.set_xticks(np.arange(0.0, xmax + 0.5 * tick_step, tick_step))
    axis.grid(True, alpha=0.12, linestyle="-", linewidth=0.55, color="#94a3b8")
    axis.tick_params(labelsize=10.5)
    figure.tight_layout()
    return figure


def animate_wire_integration(
    wire_length: float,
    current: float,
    max_distance: float,
    integration_steps: int,
    frame_delay: float,
) -> None:
    plot_placeholder = st.empty()
    status_placeholder = st.empty()
    frame_steps = np.unique(np.linspace(max(4, integration_steps // 12), integration_steps, 8).astype(int))

    for index, partial_steps in enumerate(frame_steps, start=1):
        distances, field_values = compute_wire_field_profile(
            wire_length=wire_length,
            current=current,
            max_distance=max_distance,
            integration_steps=int(partial_steps),
        )
        plot_placeholder.pyplot(plot_wire_field_profile(distances, field_values), clear_figure=True)
        status_placeholder.caption(
            f"Integration buildup frame {index} of {len(frame_steps)} | using {int(partial_steps)} wire segments"
        )
        time.sleep(frame_delay)


def generate_wire_tracer_frames(
    num_particles: int,
    num_steps: int,
    inner_radius: float = 0.35,
    outer_radius: float = 1.35,
) -> list[np.ndarray]:
    ring_count = max(3, min(7, num_particles))
    particles_per_ring = 8
    base_radii = np.linspace(inner_radius, outer_radius, ring_count)
    theta0 = np.linspace(0.0, 2.0 * np.pi, particles_per_ring, endpoint=False)
    ring_ids = np.repeat(np.arange(ring_count), particles_per_ring)
    base_theta = np.tile(theta0, ring_count)
    radii = base_radii[ring_ids]
    frames = []
    phase = np.zeros_like(base_theta)

    for _ in range(num_steps):
        angles = base_theta + phase
        x_pos = radii * np.cos(angles)
        y_pos = radii * np.sin(angles)
        frames.append(np.column_stack((x_pos, y_pos)))

        # Counterclockwise advection for current out of page.
        phase += 0.22 / np.maximum(radii, 0.12) ** 1.35

    return frames


def plot_wire_field_motion(wire_length: float, tracer_points: np.ndarray) -> plt.Figure:
    del wire_length  # End-view schematic does not depend on axial wire length in this animation.
    figure, axis = plt.subplots(figsize=(6.0, 6.0))
    axis.set_facecolor("#ffffff")

    circle_radii = np.linspace(0.38, 1.32, 5)
    for idx, radius in enumerate(circle_radii):
        fade = 1.0 - idx / max(1, len(circle_radii) - 1)
        line_alpha = 0.96 - 0.72 * (1.0 - fade)
        line_width = 3.6 - 2.6 * (1.0 - fade)
        axis.add_patch(plt.Circle((0.0, 0.0), radius, fill=False, ec="#e03131", lw=line_width, alpha=line_alpha, zorder=1))

        # Counterclockwise tangent arrows on each circular field line.
        for angle in (0.35 * np.pi, 1.05 * np.pi):
            x0 = radius * np.cos(angle)
            y0 = radius * np.sin(angle)
            tx = -np.sin(angle)
            ty = np.cos(angle)
            step = 0.12
            axis.annotate(
                "",
                xy=(x0 + step * tx, y0 + step * ty),
                xytext=(x0, y0),
                arrowprops=dict(arrowstyle="->", lw=max(0.9, line_width - 0.7), color="#e03131", alpha=line_alpha),
                zorder=2,
            )

    # Central wire (out of page): black disk with center dot marker.
    axis.add_patch(plt.Circle((0.0, 0.0), 0.12, color="black", zorder=6))
    axis.add_patch(plt.Circle((0.0, 0.0), 0.03, color="#ffffff", zorder=7))
    axis.add_patch(plt.Circle((0.0, 0.0), 0.014, color="black", zorder=8))

    if tracer_points.size > 0:
        axis.scatter(
            tracer_points[:, 0],
            tracer_points[:, 1],
            s=28,
            c="#f77f00",
            alpha=0.82,
            edgecolors="none",
            zorder=5,
        )
        axis.scatter(
            tracer_points[:, 0],
            tracer_points[:, 1],
            s=10,
            c="#ffba08",
            alpha=0.96,
            edgecolors="none",
            zorder=6,
        )

    axis.text(0.0, 0.18, "Wire", ha="center", va="bottom", fontsize=10.5, color="#111111", weight="bold")
    axis.text(0.0, -1.58, "Current (I) out of page", ha="center", fontsize=10, color="#1f2937")
    axis.text(0.0, 1.54, "Magnetic field lines form circles around the wire", ha="center", fontsize=10, color="#c92a2a", weight="bold")
    axis.text(0.0, 1.38, "Direction from Right-Hand Rule", ha="center", fontsize=9.3, color="#495057")

    axis.set_xlim(-1.75, 1.75)
    axis.set_ylim(-1.75, 1.75)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_title("Magnetic Field Around a Straight Current-Carrying Wire", color="#111827")
    for spine in axis.spines.values():
        spine.set_visible(False)
    figure.tight_layout()
    return figure


def animate_wire_field_motion(wire_length: float, tracer_frames: list[np.ndarray], frame_delay: float) -> None:
    plot_placeholder = st.empty()
    status_placeholder = st.empty()
    for index, points in enumerate(tracer_frames, start=1):
        plot_placeholder.pyplot(
            plot_wire_field_motion(wire_length, points),
            clear_figure=True,
        )
        status_placeholder.caption(f"Wire field-motion frame {index} of {len(tracer_frames)}")
        time.sleep(frame_delay)


def compute_solenoid_axis_field(
    radius: float,
    solenoid_length: float,
    turns: int,
    current: float,
    axis_range: float,
    num_points: int = 160,
) -> tuple[np.ndarray, np.ndarray]:
    z_points = np.linspace(-axis_range, axis_range, num_points)
    loop_positions = np.linspace(-solenoid_length / 2, solenoid_length / 2, turns)
    field_values = np.zeros_like(z_points)

    for loop_z in loop_positions:
        field_values += current * radius**2 / (radius**2 + (z_points - loop_z) ** 2) ** 1.5

    return z_points, field_values


def estimate_solenoid_field_line_count(turns: int, solenoid_length: float, current: float) -> int:
    turn_density = turns / max(solenoid_length, 1e-9)
    strength_proxy = turn_density * current
    # Maps practical slider ranges to a readable 1..5 field-line count.
    normalized = np.clip((strength_proxy - 3.0) / 45.0, 0.0, 1.0)
    return int(np.clip(np.round(1 + 4 * normalized), 1, 5))


def plot_solenoid_geometry(radius: float, solenoid_length: float) -> plt.Figure:
    figure, axis = plt.subplots(figsize=(6.4, 3.0))
    axis.add_patch(plt.Rectangle((-solenoid_length / 2, -radius), solenoid_length, 2 * radius, fill=False, ec="#7b2cbf", lw=2.5))
    axis.plot([-solenoid_length / 2, solenoid_length / 2], [0, 0], color="#495057", linestyle="--", linewidth=1.5)
    axis.text(-solenoid_length / 2, radius + 0.12, "-L/2", fontsize=10)
    axis.text(solenoid_length / 2 - 0.25, radius + 0.12, "+L/2", fontsize=10)
    axis.text(0.05, 0.08, "Axis", color="#495057", fontsize=10, weight="bold")
    axis.text(solenoid_length / 2 + 0.12, 0.0, "z", fontsize=10, va="center")
    axis.text(0.1, radius + 0.28, "Finite solenoid", color="#7b2cbf", fontsize=10, weight="bold")
    axis.set_xlim(-solenoid_length * 0.8, solenoid_length * 0.8)
    axis.set_ylim(-radius * 1.7, radius * 1.9)
    axis.set_yticks([])
    axis.set_xlabel("Axis position")
    axis.set_title("Finite Solenoid Geometry")
    axis.grid(True, alpha=0.2)
    figure.tight_layout()
    return figure


def plot_solenoid_axis_field(
    z_points: np.ndarray,
    field_values: np.ndarray,
    solenoid_length: float,
    turns_used: int | None = None,
    radius_used: float | None = None,
    fixed_ymax: float | None = None,
    reference_curve: np.ndarray | None = None,
) -> plt.Figure:
    figure, axis = plt.subplots(figsize=(6.4, 3.6))
    if reference_curve is not None:
        axis.plot(
            z_points,
            reference_curve,
            linewidth=1.8,
            color="#94d2bd",
            linestyle="--",
            alpha=0.9,
            label="target curve",
        )
    axis.plot(z_points, field_values, linewidth=2.2, color="#7b2cbf")
    axis.axvspan(-solenoid_length / 2, solenoid_length / 2, color="#e9d8fd", alpha=0.45)
    if turns_used is None:
        axis.set_title("Magnetic Field Along the Solenoid Axis")
    else:
        if radius_used is None:
            axis.set_title(f"Magnetic Field Along the Solenoid Axis | turns used: {turns_used}")
        else:
            axis.set_title(
                f"Buildup | turns={turns_used}, radius={radius_used:.2f}, length={solenoid_length:.2f}"
            )
    axis.set_xlabel("Axis position z")
    axis.set_ylabel("Relative magnetic field")
    if fixed_ymax is not None:
        axis.set_ylim(0.0, max(1e-9, fixed_ymax))
    if reference_curve is not None:
        axis.legend(loc="upper right", framealpha=0.9)
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    return figure


def animate_solenoid_buildup(
    radius: float,
    solenoid_length: float,
    turns: int,
    current: float,
    axis_range: float,
    frame_delay: float,
) -> None:
    plot_placeholder = st.empty()
    status_placeholder = st.empty()
    frame_count = 20

    z_target, target_curve = compute_solenoid_axis_field(
        radius=radius,
        solenoid_length=solenoid_length,
        turns=turns,
        current=current,
        axis_range=axis_range,
    )
    target_peak = float(np.max(target_curve))

    start_turns = max(1, int(0.15 * turns))
    start_radius = max(0.2, 0.45 * radius)
    start_length = max(1.0, 1.6 * solenoid_length)

    frame_alphas = np.linspace(0.0, 1.0, frame_count)

    for index, alpha in enumerate(frame_alphas, start=1):
        partial_turns = int(round(start_turns + alpha * (turns - start_turns)))
        partial_turns = max(1, min(turns, partial_turns))
        partial_radius = start_radius + alpha * (radius - start_radius)
        partial_length = start_length + alpha * (solenoid_length - start_length)
        z_points, field_values = compute_solenoid_axis_field(
            radius=partial_radius,
            solenoid_length=partial_length,
            turns=int(partial_turns),
            current=current,
            axis_range=axis_range,
        )
        plot_placeholder.pyplot(
            plot_solenoid_axis_field(
                z_points,
                field_values,
                partial_length,
                turns_used=int(partial_turns),
                radius_used=partial_radius,
                fixed_ymax=1.15 * target_peak,
                reference_curve=target_curve,
            ),
            clear_figure=True,
        )
        status_placeholder.caption(
            "Frame "
            f"{index}/{len(frame_alphas)} | turns={partial_turns}, radius={partial_radius:.2f}, length={partial_length:.2f}"
        )
        time.sleep(frame_delay)


def generate_solenoid_tracer_frames(
    solenoid_length: float,
    radius: float,
    num_particles: int,
    num_steps: int,
) -> list[np.ndarray]:
    path_count = max(1, num_particles)
    phases = np.linspace(0.0, 2.0 * np.pi, path_count, endpoint=False)
    # Slightly different loop sizes keep paths distinct but deterministic.
    z_radii = np.linspace(0.55 * solenoid_length, 0.72 * solenoid_length, path_count)
    y_radii = np.linspace(0.75 * radius, 1.25 * radius, path_count)
    frames = []

    for _ in range(num_steps):
        # Parametric closed loops around the solenoid cross-section.
        z_pos = z_radii * np.cos(phases)
        y_pos = y_radii * np.sin(phases)
        frames.append(np.column_stack((z_pos, y_pos)))

        # Phase advance tuned for visibly faster circulation in the Streamlit animation.
        inside_band = (np.abs(y_pos) < 0.55 * radius) & (np.abs(z_pos) < 0.5 * solenoid_length)
        phase_step = np.where(inside_band, 0.34, 0.20)
        phases = (phases + phase_step) % (2.0 * np.pi)

    return frames


def plot_solenoid_field_motion(
    solenoid_length: float,
    radius: float,
    tracer_points: np.ndarray,
    tracer_trails: list[np.ndarray] | None = None,
    pulse_phase: float = 0.0,
) -> plt.Figure:
    figure, axis = plt.subplots(figsize=(6.4, 3.6))
    axis.set_facecolor("#0b132b")
    glow_alpha = 0.18 + 0.14 * (0.5 + 0.5 * np.sin(pulse_phase))
    axis.add_patch(
        plt.Rectangle(
            (-solenoid_length / 2, -radius),
            solenoid_length,
            2 * radius,
            facecolor="#7b2cbf",
            alpha=glow_alpha,
            edgecolor="none",
            zorder=1,
        )
    )
    axis.add_patch(
        plt.Rectangle(
            (-solenoid_length / 2, -radius),
            solenoid_length,
            2 * radius,
            fill=False,
            ec="#d8b4fe",
            lw=2.5,
            zorder=3,
        )
    )
    axis.axhline(0.0, color="#495057", linestyle="--", linewidth=1.2, alpha=0.8)
    axis.plot(
        [-solenoid_length / 2, solenoid_length / 2],
        [0.55 * radius, 0.55 * radius],
        color="#80ffdb",
        linewidth=2.0,
        alpha=0.95,
        zorder=2,
    )
    axis.plot(
        [-solenoid_length / 2, solenoid_length / 2],
        [-0.55 * radius, -0.55 * radius],
        color="#ff4d6d",
        linewidth=2.0,
        alpha=0.95,
        zorder=2,
    )
    # Moving arrows: positions advance with pulse_phase so direction is visible frame-to-frame.
    span = max(1e-9, solenoid_length)
    progress = (pulse_phase / (2.0 * np.pi)) % 1.0
    inside_base = -0.45 * span + progress * 0.90 * span
    outside_base = 0.45 * span - progress * 0.90 * span
    inside_len = 0.14 * span
    outside_len = 0.12 * span
    for offset in (-0.20 * span, 0.0, 0.20 * span):
        x_tip_inside = np.clip(inside_base + offset, -0.43 * span, 0.43 * span)
        axis.annotate(
            "",
            xy=(x_tip_inside, 0.55 * radius),
            xytext=(x_tip_inside - inside_len, 0.55 * radius),
            arrowprops=dict(arrowstyle="->", lw=2.0, color="#80ffdb"),
            zorder=6,
        )
        x_tip_outside = np.clip(outside_base + offset, -0.43 * span, 0.43 * span)
        axis.annotate(
            "",
            xy=(x_tip_outside - outside_len, -0.55 * radius),
            xytext=(x_tip_outside, -0.55 * radius),
            arrowprops=dict(arrowstyle="->", lw=2.0, color="#ff4d6d"),
            zorder=6,
        )
    if tracer_trails:
        tail_count = len(tracer_trails)
        for idx, trail in enumerate(tracer_trails):
            if trail.size == 0:
                continue
            alpha = 0.08 + 0.5 * ((idx + 1) / tail_count)
            size = 10 + 14 * ((idx + 1) / tail_count)
            axis.scatter(
                trail[:, 0],
                trail[:, 1],
                s=size,
                c="#ffd166",
                alpha=alpha,
                edgecolors="none",
                zorder=4,
            )
    if tracer_points.size > 0:
        axis.scatter(
            tracer_points[:, 0],
            tracer_points[:, 1],
            s=42 + 10 * (0.5 + 0.5 * np.sin(pulse_phase)),
            c="#ffd166",
            edgecolors="black",
            linewidths=0.5,
            zorder=5,
        )
    axis.text(-solenoid_length / 2, radius + 0.13, "-L/2", fontsize=10, color="#e9ecef")
    axis.text(solenoid_length / 2 - 0.2, radius + 0.13, "+L/2", fontsize=10, color="#e9ecef")
    axis.text(0.05, radius + 0.28, "Inside: strong axial flow | Outside: return loop", color="#e9d8fd", fontsize=10, weight="bold")
    axis.set_xlim(-solenoid_length * 0.8, solenoid_length * 0.8)
    axis.set_ylim(-radius * 1.7, radius * 1.9)
    axis.set_yticks([])
    axis.set_xlabel("Axis position z", color="#e9ecef")
    axis.tick_params(colors="#e9ecef")
    axis.set_title("Solenoid Magnetic Field Motion", color="#f8f9fa")
    axis.grid(True, alpha=0.2)
    figure.tight_layout()
    return figure


def animate_solenoid_field_motion(
    solenoid_length: float,
    radius: float,
    tracer_frames: list[np.ndarray],
    frame_delay: float,
) -> None:
    plot_placeholder = st.empty()
    status_placeholder = st.empty()
    tail_window = 10
    for index, points in enumerate(tracer_frames, start=1):
        trail_start = max(0, index - tail_window)
        plot_placeholder.pyplot(
            plot_solenoid_field_motion(
                solenoid_length,
                radius,
                points,
                tracer_trails=tracer_frames[trail_start:index],
                pulse_phase=0.8 * index,
            ),
            clear_figure=True,
        )
        status_placeholder.caption(f"Solenoid field-motion frame {index} of {len(tracer_frames)}")
        time.sleep(frame_delay)


def plot_solenoid_flux_animation_frame(
    solenoid_length: float,
    radius: float,
    phase: float,
    field_line_count: int = 1,
    inside_strength: float = 1.0,
    turns: int = 40,
    view_length: float | None = None,
) -> plt.Figure:
    figure, axis = plt.subplots(figsize=(7.6, 4.4))
    axis.set_facecolor("#ffffff")

    z_left = -0.5 * solenoid_length
    z_right = 0.5 * solenoid_length
    z_center = np.linspace(z_left, z_right, 700)

    # Solenoid coil: repeated helical-looking loops in side view.
    turns_visual = int(np.clip(np.round(0.35 * turns), 8, 42))
    coil_amplitude = 0.82 * radius
    coil_y = coil_amplitude * np.sin(2.0 * np.pi * turns_visual * (z_center - z_left) / max(1e-9, solenoid_length))
    axis.plot(z_center, coil_y, color="#b5651d", lw=2.8, alpha=0.98, zorder=5)
    axis.plot(z_center, coil_y, color="#8a4f16", lw=1.1, alpha=0.9, zorder=6)

    # Closed-loop magnetic field lines: strong inside, weaker outside return.
    z_inner = np.linspace(z_left + 0.04 * solenoid_length, z_right - 0.04 * solenoid_length, 260)
    y_inner = 0.0 * z_inner
    inner_lw = 3.0 + 1.2 * float(np.clip(inside_strength, 0.0, 1.0))
    inner_alpha = 0.88 + 0.1 * float(np.clip(inside_strength, 0.0, 1.0))
    axis.plot(z_inner, y_inner, color="#00c8ff", lw=inner_lw, alpha=inner_alpha, zorder=2)

    y_top_base = 1.33 * radius
    y_bottom_base = -1.33 * radius
    z_outer = np.linspace(z_right, z_left, 320)
    line_count = max(1, int(field_line_count))
    band_offsets = np.linspace(-0.22 * radius, 0.22 * radius, line_count)

    # Symmetric side connectors (top and bottom) to show closed loops.
    arc_rx = 0.14 * solenoid_length
    t_arc = np.linspace(0.0, 1.0, 140)

    def connector(z_edge: float, y_target: float, right_side: bool) -> tuple[np.ndarray, np.ndarray]:
        bulge = np.sin(np.pi * t_arc)
        x_vals = z_edge + (arc_rx * bulge if right_side else -arc_rx * bulge)
        y_vals = (0.5 - 0.5 * np.cos(np.pi * t_arc)) * y_target
        return x_vals, y_vals

    top_path_x: np.ndarray | None = None
    top_path_y: np.ndarray | None = None
    for idx, offset in enumerate(band_offsets):
        y_top = y_top_base + offset
        y_bottom = y_bottom_base - offset
        y_outer_top = y_top + 0.04 * radius * np.sin(2.0 * np.pi * (z_outer - z_left) / max(1e-9, solenoid_length))
        y_outer_bottom = y_bottom - 0.04 * radius * np.sin(2.0 * np.pi * (z_outer - z_left) / max(1e-9, solenoid_length))
        alpha = 0.45 if line_count > 1 else 0.72
        axis.plot(z_outer, y_outer_top, color="#ee6c4d", lw=1.2, alpha=alpha, zorder=1)
        axis.plot(z_outer, y_outer_bottom, color="#ee6c4d", lw=1.2, alpha=alpha, zorder=1)

        for y_target in (y_top, y_bottom):
            xr, yr = connector(z_right, y_target, right_side=True)
            xl, yl = connector(z_left, y_target, right_side=False)
            axis.plot(xr, yr, color="#ee6c4d", lw=1.2, alpha=alpha, zorder=1)
            axis.plot(xl[::-1], yl[::-1], color="#ee6c4d", lw=1.2, alpha=alpha, zorder=1)

        if idx == line_count // 2:
            xr_top, yr_top = connector(z_right, y_top, right_side=True)
            xl_top, yl_top = connector(z_left, y_top, right_side=False)
            top_path_x = np.concatenate((xr_top, z_outer, xl_top[::-1]))
            top_path_y = np.concatenate((yr_top, y_outer_top, yl_top[::-1]))

    # Arrow cues on connector arcs make outside flow visually continuous at both ends.
    for y_target in (y_top_base, y_bottom_base):
        xr, yr = connector(z_right, y_target, right_side=True)
        xl, yl = connector(z_left, y_target, right_side=False)
        right_i = int(0.62 * len(xr))
        left_i = int(0.38 * len(xl))
        axis.annotate(
            "",
            xy=(xr[right_i + 8], yr[right_i + 8]),
            xytext=(xr[right_i], yr[right_i]),
            arrowprops=dict(arrowstyle="->", lw=1.2, color="#ee6c4d", alpha=0.72),
            zorder=7,
        )
        axis.annotate(
            "",
            xy=(xl[left_i], yl[left_i]),
            xytext=(xl[left_i + 8], yl[left_i + 8]),
            arrowprops=dict(arrowstyle="->", lw=1.2, color="#ee6c4d", alpha=0.72),
            zorder=7,
        )

    # Smooth advection arrows.
    progress = (phase % (2.0 * np.pi)) / (2.0 * np.pi)

    def wrapped_points(left: float, right: float, count: int, forward: bool, shift: float) -> np.ndarray:
        base = np.linspace(left, right, count, endpoint=False)
        span = right - left
        if forward:
            return ((base - left + shift) % span) + left
        return ((base - left - shift) % span) + left

    inside_x = wrapped_points(z_left + 0.08 * solenoid_length, z_right - 0.08 * solenoid_length, 9, True, progress * 0.66 * solenoid_length)
    outside_x = wrapped_points(z_left, z_right, 8, False, progress * 0.54 * solenoid_length)
    if top_path_x is None or top_path_y is None:
        top_path_x = z_outer
        top_path_y = y_top_base + 0.04 * radius * np.sin(2.0 * np.pi * (z_outer - z_left) / max(1e-9, solenoid_length))
    top_start = int(progress * len(top_path_x))
    top_indices = (np.linspace(0, len(top_path_x) - 1, 8, endpoint=False).astype(int) + top_start) % len(top_path_x)

    for x0 in inside_x:
        axis.annotate(
            "",
            xy=(x0 + 0.075 * solenoid_length, 0.0),
            xytext=(x0, 0.0),
            arrowprops=dict(arrowstyle="->", lw=3.0, color="#00c8ff"),
            zorder=8,
        )
    for idx in top_indices:
        nxt = (idx + 10) % len(top_path_x)
        axis.annotate(
            "",
            xy=(top_path_x[nxt], top_path_y[nxt]),
            xytext=(top_path_x[idx], top_path_y[idx]),
            arrowprops=dict(arrowstyle="->", lw=1.35, color="#ee6c4d", alpha=0.76),
            zorder=7,
        )
    for x0 in outside_x:
        y_bottom0 = y_bottom_base - 0.04 * radius * np.sin(2.0 * np.pi * (x0 - z_left) / max(1e-9, solenoid_length))
        axis.annotate(
            "",
            xy=(x0 - 0.058 * solenoid_length, y_bottom0),
            xytext=(x0, y_bottom0),
            arrowprops=dict(arrowstyle="->", lw=1.35, color="#ee6c4d", alpha=0.76),
            zorder=7,
        )

    # Labels and poles.
    axis.text(0.0, 1.05 * radius, "Solenoid", ha="center", va="bottom", color="#1f2937", fontsize=12, weight="bold")
    axis.text(
        0.0,
        -1.82 * radius,
        "Strong Uniform Magnetic Field (Inside)",
        ha="center",
        color="#005f8f",
        fontsize=10.5,
        weight="bold",
        bbox=dict(facecolor="#ffffff", edgecolor="none", alpha=0.92, pad=2.2),
    )
    axis.text(
        0.0,
        -1.67 * radius,
        "Weaker Return Field (Outside)",
        ha="center",
        color="#a43c2a",
        fontsize=10.2,
        weight="bold",
        bbox=dict(facecolor="#ffffff", edgecolor="none", alpha=0.9, pad=2.0),
    )
    axis.text(z_left - 0.11 * solenoid_length, 0.0, "S", fontsize=16, color="#111827", weight="bold")
    axis.text(z_right + 0.07 * solenoid_length, 0.0, "N", fontsize=16, color="#111827", weight="bold")
    span_length = solenoid_length if view_length is None else max(view_length, solenoid_length)
    axis.set_xlim(-0.72 * span_length, 0.72 * span_length)
    axis.set_ylim(-2.18 * radius, 1.35 * radius)
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_title("")
    for spine in axis.spines.values():
        spine.set_visible(False)
    figure.tight_layout()
    return figure


def animate_solenoid_fluxwave(
    solenoid_length: float,
    radius: float,
    frame_delay: float,
    num_frames: int = 48,
    field_line_count: int = 1,
    inside_strength: float = 1.0,
    turns: int = 40,
) -> None:
    plot_placeholder = st.empty()
    status_placeholder = st.empty()
    for index in range(1, num_frames + 1):
        phase = 2.0 * np.pi * (index - 1) / max(1, num_frames)
        plot_placeholder.pyplot(
            plot_solenoid_flux_animation_frame(
                solenoid_length,
                radius,
                phase,
                field_line_count=field_line_count,
                inside_strength=inside_strength,
                turns=turns,
            ),
            clear_figure=True,
        )
        status_placeholder.caption(f"Solenoid circulation frame {index} of {num_frames}")
        time.sleep(frame_delay)


def animate_solenoid_length_change(
    base_length: float,
    radius: float,
    turns: int,
    current: float,
    frame_delay: float,
    num_frames: int = 24,
    auto_field_lines: bool = True,
    manual_field_line_count: int = 1,
) -> None:
    plot_placeholder = st.empty()
    status_placeholder = st.empty()
    min_length = max(1.0, 0.6 * base_length)
    max_length = min(8.0, 1.4 * base_length)
    view_length = max_length
    min_strength = (turns / max(max_length, 1e-9)) * current
    max_strength = (turns / max(min_length, 1e-9)) * current
    ramp = np.linspace(min_length, max_length, max(2, num_frames // 2))
    length_sequence = np.concatenate((ramp, ramp[::-1]))

    for index, current_length in enumerate(length_sequence, start=1):
        phase = 2.0 * np.pi * (index - 1) / max(1, len(length_sequence))
        current_strength = (turns / max(float(current_length), 1e-9)) * current
        if auto_field_lines:
            if max_strength > min_strength:
                normalized = (current_strength - min_strength) / (max_strength - min_strength)
            else:
                normalized = 0.0
            line_count = int(np.clip(np.round(1 + 4 * normalized), 1, 5))
        else:
            line_count = manual_field_line_count
        inside_strength = float(np.clip(current_strength / 35.0, 0.0, 1.0))
        plot_placeholder.pyplot(
            plot_solenoid_flux_animation_frame(
                solenoid_length=float(current_length),
                radius=radius,
                phase=phase,
                field_line_count=line_count,
                inside_strength=inside_strength,
                turns=turns,
                view_length=view_length,
            ),
            clear_figure=True,
        )
        status_placeholder.caption(
            f"Length-change frame {index}/{len(length_sequence)} | length={current_length:.2f}, turns={turns}"
        )
        time.sleep(frame_delay)


def show_summary(method_name: str, result: dict[str, np.ndarray | float | int | bool]) -> None:
    st.metric(f"{method_name} iterations", int(result["iterations"]))
    st.metric(f"{method_name} final residual", f"{result['final_residual']:.2e}")
    st.metric(f"{method_name} runtime", f"{result['runtime']:.3f} s")
    status = "Yes" if result["converged"] else "No"
    st.metric(f"{method_name} converged", status)


def compute_electrostatic_validation_metrics(
    potential: np.ndarray,
    initial_potential: np.ndarray,
    fixed_mask: np.ndarray,
    problem_name: str,
) -> dict[str, float | bool]:
    boundary_error = float(np.max(np.abs(potential[fixed_mask] - initial_potential[fixed_mask])))

    laplace_residual = (
        potential[:-2, 1:-1]
        + potential[2:, 1:-1]
        + potential[1:-1, :-2]
        + potential[1:-1, 2:]
        - 4.0 * potential[1:-1, 1:-1]
    )
    free_inner = ~fixed_mask[1:-1, 1:-1]
    if np.any(free_inner):
        max_residual = float(np.max(np.abs(laplace_residual[free_inner])))
        mean_residual = float(np.mean(np.abs(laplace_residual[free_inner])))
    else:
        max_residual = 0.0
        mean_residual = 0.0

    fixed_values = initial_potential[fixed_mask]
    expected_min = float(np.min(fixed_values))
    expected_max = float(np.max(fixed_values))
    potential_min = float(np.min(potential))
    potential_max = float(np.max(potential))
    bound_violation = max(0.0, expected_min - potential_min, potential_max - expected_max)

    metrics: dict[str, float | bool] = {
        "boundary_error": boundary_error,
        "max_residual": max_residual,
        "mean_residual": mean_residual,
        "bound_violation": float(bound_violation),
        "potential_min": potential_min,
        "potential_max": potential_max,
    }

    if problem_name == "Finite capacitor plates":
        anti_sym_error = float(np.max(np.abs(potential + np.flip(potential, axis=1))))
        metrics["symmetry_error"] = anti_sym_error
    else:
        x_sym_error = float(np.max(np.abs(potential - np.flip(potential, axis=1))))
        y_sym_error = float(np.max(np.abs(potential - np.flip(potential, axis=0))))
        metrics["symmetry_error"] = max(x_sym_error, y_sym_error)

    return metrics


def render_electrostatic_validation_panel(
    potential: np.ndarray,
    initial_potential: np.ndarray,
    fixed_mask: np.ndarray,
    problem_name: str,
    tolerance: float,
) -> None:
    metrics = compute_electrostatic_validation_metrics(
        potential=potential,
        initial_potential=initial_potential,
        fixed_mask=fixed_mask,
        problem_name=problem_name,
    )

    residual_target = max(5.0 * tolerance, 1e-8)
    boundary_target = 1e-10
    bound_target = 1e-6
    symmetry_target = max(5e-3, 40.0 * tolerance)

    checks = [
        ("Boundary condition hold", bool(metrics["boundary_error"] <= boundary_target), metrics["boundary_error"], boundary_target),
        ("Discrete Laplace residual", bool(metrics["max_residual"] <= residual_target), metrics["max_residual"], residual_target),
        ("Potential range principle", bool(metrics["bound_violation"] <= bound_target), metrics["bound_violation"], bound_target),
        ("Geometry symmetry", bool(metrics["symmetry_error"] <= symmetry_target), metrics["symmetry_error"], symmetry_target),
    ]

    st.subheader("Validation panel")
    col1, col2, col3, col4 = st.columns(4)
    for col, (name, passed, value, target) in zip((col1, col2, col3, col4), checks):
        with col:
            st.metric(name, "PASS" if passed else "CHECK", f"value={value:.2e} | target<={target:.2e}")

    if all(item[1] for item in checks):
        st.success("Validation checks passed for this run.")
    else:
        st.warning(
            "One or more validation checks need attention. Increase iterations, tighten tolerance, "
            "or tune omega (for SOR) and rerun."
        )


st.set_page_config(page_title="Potentials and Fields Lab", layout="wide")

st.title("Interactive Potentials and Fields Lab")
st.write(
    "Explore numerical electrostatics, charge-based field models, "
    "and magnetic-field calculations for wires, Helmholtz coils, and solenoids."
)

with st.sidebar:
    st.header("Controls")
    section_name = st.selectbox(
        "Section",
        [
            "Electrostatic Potentials",
            "Fields Near Charges",
            "Magnetic Field from Current",
            "Helmholtz Coils",
            "Solenoid Field",
        ],
    )

    if section_name == "Electrostatic Potentials":
        problem_name = st.selectbox("Physical problem", ["Finite capacitor plates", "Square prism"])
        method_name = st.selectbox("Numerical method", ["Jacobi", "Gauss-Seidel", "SOR"])
        compare_methods = st.checkbox("Compare methods", value=True)
        grid_size = st.slider("Grid size", min_value=21, max_value=81, value=41, step=2)
        max_iterations = st.slider("Max iterations", min_value=100, max_value=5000, value=1500, step=100)
        tolerance = st.select_slider(
            "Tolerance",
            options=[1e-1, 5e-2, 1e-2, 5e-3, 1e-3, 5e-4, 1e-4, 5e-5, 1e-5, 5e-6, 1e-6],
            value=1e-6,
        )
        omega = st.slider("SOR relaxation factor (omega)", min_value=1.0, max_value=1.95, value=1.70, step=0.05)
        plate_separation = 1 / 3
        plate_length = 1 / 2
        if problem_name == "Finite capacitor plates":
            plate_separation = st.slider(
                "Plate separation / box size",
                min_value=0.12,
                max_value=0.70,
                value=1 / 3,
                step=0.02,
            )
            plate_length = st.slider(
                "Plate length / box size",
                min_value=0.20,
                max_value=0.80,
                value=1 / 2,
                step=0.02,
            )
        field_stride = st.slider("Field arrow spacing", min_value=2, max_value=8, value=4, step=1)
        animate_solver_steps = st.checkbox("Animate solver iterations", value=False)
        animate_field_motion = st.checkbox("Animate field-motion tracers", value=False)
        show_scaling_study = st.checkbox("Show method scaling study", value=False)
        animation_delay = st.slider("Animation delay (seconds)", min_value=0.05, max_value=0.40, value=0.12, step=0.01)
        run_button = st.button("Run simulation", type="primary")
    elif section_name == "Fields Near Charges":
        method_name = st.selectbox("Numerical method", ["Jacobi", "Gauss-Seidel", "SOR"])
        grid_size = st.slider("Grid size", min_value=21, max_value=81, value=41, step=2)
        max_iterations = st.slider("Max iterations", min_value=100, max_value=5000, value=1800, step=100)
        tolerance = st.select_slider(
            "Tolerance",
            options=[1e-1, 5e-2, 1e-2, 5e-3, 1e-3, 5e-4, 1e-4, 5e-5, 1e-5, 5e-6, 1e-6],
            value=1e-5,
        )
        omega = st.slider("SOR relaxation factor (omega)", min_value=1.0, max_value=1.95, value=1.70, step=0.05)
        field_stride = st.slider("Field arrow spacing", min_value=2, max_value=8, value=4, step=1)
        charge_strength = st.slider("Charge strength", min_value=0.5, max_value=4.0, value=1.0, step=0.5)
        charge_radius = st.slider("Charge radius (grid cells)", min_value=1, max_value=4, value=1, step=1)
        animate_charge_motion = st.checkbox("Animate field-motion tracers", value=False)
        animation_delay = st.slider("Animation delay (seconds)", min_value=0.05, max_value=0.40, value=0.12, step=0.01)
        run_button = st.button("Run simulation", type="primary")
    elif section_name == "Magnetic Field from Current":
        wire_length = st.slider("Wire length", min_value=1.0, max_value=8.0, value=4.0, step=0.5)
        current = st.slider("Current (relative units)", min_value=0.5, max_value=5.0, value=1.0, step=0.5)
        max_distance = st.slider("Maximum observation distance", min_value=0.5, max_value=5.0, value=2.0, step=0.25)
        integration_steps = st.slider("Integration steps", min_value=50, max_value=1000, value=300, step=50)
        animate_wire_steps = st.checkbox("Animate integration buildup", value=False)
        animate_wire_motion = st.checkbox("Animate magnetic field motion", value=False)
        animation_delay = st.slider("Animation delay (seconds)", min_value=0.05, max_value=0.40, value=0.12, step=0.01)
        run_button = st.button("Run simulation", type="primary")
    elif section_name == "Helmholtz Coils":
        radius = st.slider("Coil radius r", min_value=0.2, max_value=3.0, value=1.0, step=0.1)
        current = st.slider("Current (relative units)", min_value=0.5, max_value=5.0, value=1.0, step=0.5)
        separation = st.slider("Coil separation", min_value=0.2, max_value=4.0, value=1.0, step=0.1)
        axis_range = st.slider("Axis range for sampling", min_value=0.5, max_value=5.0, value=2.5, step=0.25)
        integration_steps = st.slider("Loop integration steps", min_value=80, max_value=2000, value=600, step=40)
        run_button = st.button("Run simulation", type="primary")
    else:
        radius = st.slider("Solenoid radius", min_value=0.2, max_value=2.0, value=0.8, step=0.1)
        solenoid_length = st.slider("Solenoid length", min_value=1.0, max_value=8.0, value=4.0, step=0.5)
        turns = st.slider("Number of turns", min_value=8, max_value=120, value=40, step=4)
        current = st.slider("Current (relative units)", min_value=0.5, max_value=5.0, value=1.0, step=0.5)
        axis_range = st.slider("Axis range", min_value=1.0, max_value=8.0, value=5.0, step=0.5)
        auto_solenoid_field_lines = st.checkbox("Auto field lines from N/L and current", value=True)
        solenoid_field_lines = st.slider("Number of field lines", min_value=1, max_value=5, value=1, step=1)
        animate_solenoid_steps = st.checkbox("Animate loop buildup", value=False)
        animate_solenoid_motion = st.checkbox("Animate magnetic field motion", value=False)
        animate_solenoid_length_mode = st.checkbox("Animate length change (turns fixed)", value=False)
        animation_delay = st.slider("Animation delay (seconds)", min_value=0.05, max_value=0.40, value=0.12, step=0.01)
        run_button = st.button("Run simulation", type="primary")


if section_name == "Electrostatic Potentials" and run_button:
    initial_potential, fixed_mask = create_problem(
        problem_name,
        grid_size,
        plate_separation=plate_separation,
        plate_length=plate_length,
    )

    primary_result = solve_laplace(
        initial_potential=initial_potential,
        fixed_mask=fixed_mask,
        method=method_name,
        max_iterations=max_iterations,
        tolerance=tolerance,
        omega=omega,
    )

    st.subheader("Potential and Electric Field")
    potential_col, summary_col = st.columns([2.4, 1.1])

    with potential_col:
        st.pyplot(
            plot_potential_and_field(
                primary_result["potential"],
                field_stride=field_stride,
                title=f"{problem_name}: {method_name}",
                problem_name=problem_name,
                plate_separation=plate_separation,
                plate_length=plate_length,
            ),
            clear_figure=True,
        )

    with summary_col:
        st.markdown("**Primary run**")
        show_summary(method_name, primary_result)
        st.caption(
            "Potential is shown as a heatmap. White arrows represent the electric field "
            "computed from E = -grad(V)."
        )
        st.info(
            """
            **Legend and guide**

            `Red region` -> higher electric potential

            `Blue region` -> lower electric potential

            `Contour lines` -> equipotential lines

            `White arrows` -> electric field direction, computed from `E = -grad(V)`

            `Yellow dots` -> tracer particles used only to visualize field motion

            `Iterations` -> number of solver update steps taken

            `Final residual` -> the last maximum change in the grid; smaller means closer to convergence

            `Convergence plot` -> shows how the numerical update error decreases with iteration

            `Grid size` -> number of numerical points in the 2D domain

            `Tolerance` -> stopping condition for the solver

            `Omega` -> SOR relaxation factor controlling how aggressively SOR updates values
            """
        )
        if animate_solver_steps or animate_field_motion:
            st.caption(
                "Animations below are for presentation: solver motion shows numerical convergence, "
                "and tracer motion visualizes how a test particle would follow the field direction."
            )

    render_electrostatic_validation_panel(
        potential=primary_result["potential"],
        initial_potential=initial_potential,
        fixed_mask=fixed_mask,
        problem_name=problem_name,
        tolerance=tolerance,
    )

    tracer_frames = []
    if animate_field_motion:
        tracer_frames = generate_tracer_paths(
            primary_result["potential"],
            problem_name=problem_name,
            num_particles=20,
            num_steps=60,
            plate_separation=plate_separation,
            plate_length=plate_length,
            step_size=0.4,
        )

    if animate_solver_steps and animate_field_motion:
        st.subheader("Combined Solver + Field-Motion Animation")
        animate_solver_and_tracers(
            snapshots=primary_result["snapshots"],
            history=primary_result["history"],
            tracer_frames=tracer_frames,
            field_stride=field_stride,
            title=f"{problem_name}: {method_name}",
            problem_name=problem_name,
            plate_separation=plate_separation,
            plate_length=plate_length,
            frame_delay=animation_delay,
        )
    elif animate_field_motion:
        st.subheader("Field-motion animation")
        animate_tracers(
            primary_result["potential"],
            field_stride=field_stride,
            title=f"{problem_name}: {method_name}",
            problem_name=problem_name,
            tracer_frames=tracer_frames,
            plate_separation=plate_separation,
            plate_length=plate_length,
            frame_delay=animation_delay,
        )
    elif animate_solver_steps:
        st.subheader("Solver iteration animation")
        animate_solver(
            primary_result["snapshots"],
            primary_result["history"],
            field_stride=field_stride,
            title=f"{problem_name}: {method_name}",
            plate_separation=plate_separation,
            plate_length=plate_length,
            frame_delay=animation_delay,
        )

    histories = {method_name: primary_result["history"]}

    if compare_methods:
        jacobi_result = solve_laplace(
            initial_potential=initial_potential,
            fixed_mask=fixed_mask,
            method="Jacobi",
            max_iterations=max_iterations,
            tolerance=tolerance,
            omega=omega,
        )
        sor_result = solve_laplace(
            initial_potential=initial_potential,
            fixed_mask=fixed_mask,
            method="SOR",
            max_iterations=max_iterations,
            tolerance=tolerance,
            omega=omega,
        )
        gauss_seidel_result = solve_laplace(
            initial_potential=initial_potential,
            fixed_mask=fixed_mask,
            method="Gauss-Seidel",
            max_iterations=max_iterations,
            tolerance=tolerance,
            omega=omega,
        )
        histories = {
            "Jacobi": jacobi_result["history"],
            "Gauss-Seidel": gauss_seidel_result["history"],
            "SOR": sor_result["history"],
        }

        st.subheader("Method comparison")
        stats_col_1, stats_col_2, stats_col_3 = st.columns(3)
        with stats_col_1:
            show_summary("Jacobi", jacobi_result)
        with stats_col_2:
            show_summary("Gauss-Seidel", gauss_seidel_result)
        with stats_col_3:
            show_summary("SOR", sor_result)

        method_iterations = {
            "Jacobi": int(jacobi_result["iterations"]),
            "Gauss-Seidel": int(gauss_seidel_result["iterations"]),
            "SOR": int(sor_result["iterations"]),
        }
        min_iterations = min(method_iterations.values())
        fastest_methods = [name for name, count in method_iterations.items() if count == min_iterations]
        if len(fastest_methods) == 1:
            st.info(f"{fastest_methods[0]} converged in fewer iterations")
        else:
            st.info(f"Tie: {', '.join(fastest_methods)} needed the same minimum iterations")

    st.subheader("Convergence plot")
    st.pyplot(plot_convergence(histories), clear_figure=True)
    if problem_name == "Finite capacitor plates":
        st.subheader("Fringing Field Study")
        st.pyplot(
            plot_fringing_study(
                grid_size=grid_size,
                method_name=method_name,
                max_iterations=max_iterations,
                tolerance=tolerance,
                omega=omega,
                plate_length=plate_length,
            ),
            clear_figure=True,
        )
        st.caption(
            "This graph estimates how strong the electric field is outside the central gap between the plates. "
            "Higher values indicate stronger fringing fields, meaning more field lines bend outward near the plate edges."
        )
    if show_scaling_study:
        st.subheader("Method Scaling Study")
        st.pyplot(
            plot_method_scaling_study(
                problem_name=problem_name,
                max_grid_size=grid_size,
                tolerance=tolerance,
                omega=omega,
                max_iterations=max_iterations,
                plate_separation=plate_separation,
                plate_length=plate_length,
            ),
            clear_figure=True,
        )
        st.caption(
            "This study reruns the same electrostatic problem on several grid sizes and compares how the Jacobi and SOR iteration counts grow."
        )
elif section_name == "Electrostatic Potentials":
    st.info("Set the electrostatic model parameters in the sidebar and click 'Run simulation'.")
    st.markdown(
        """
        **Suggested start**

        - Problem: `Finite capacitor plates`
        - Grid size: `41`
        - Tolerance: `1e-4`
        - Method comparison: enabled
        - SOR `omega`: `1.70`
        """
    )
elif section_name == "Fields Near Charges" and run_button:
    initial_potential, fixed_mask, source_term = create_charge_problem(grid_size, charge_strength, charge_radius)
    charge_result = solve_poisson(
        initial_potential=initial_potential,
        fixed_mask=fixed_mask,
        source_term=source_term,
        method=method_name,
        max_iterations=max_iterations,
        tolerance=tolerance,
        omega=omega,
    )

    st.subheader("Point Charge in a Grounded Box")
    charge_plot_col, charge_summary_col = st.columns([2.4, 1.1])
    with charge_plot_col:
        st.pyplot(
            plot_charge_problem(
                charge_result["potential"],
                field_stride=field_stride,
                title=f"Point charge in box: {method_name}",
            ),
            clear_figure=True,
        )
    with charge_summary_col:
        show_summary(method_name, charge_result)
        st.caption(
            "This section follows the book's move from Laplace's equation to Poisson's equation "
            "by adding a localized source term inside a grounded box."
        )

    compare_col, convergence_col = st.columns(2)
    with compare_col:
        st.pyplot(plot_charge_centerline(charge_result["potential"], charge_strength), clear_figure=True)
    with convergence_col:
        st.pyplot(plot_convergence({method_name: charge_result["history"]}), clear_figure=True)
    if animate_charge_motion:
        st.subheader("Charge Field-Motion Animation")
        tracer_frames = generate_charge_tracer_paths(
            charge_result["potential"],
            num_particles=24,
            num_steps=10,
            step_size=0.75,
        )
        animate_charge_tracers(
            charge_result["potential"],
            field_stride=field_stride,
            title=f"Point charge in box: {method_name}",
            tracer_frames=tracer_frames,
            frame_delay=animation_delay,
        )
elif section_name == "Fields Near Charges":
    st.info("Set the charge-model parameters in the sidebar and click 'Run simulation' to solve a point charge problem in a grounded box.")
elif section_name == "Magnetic Field from Current" and run_button:
    distances, field_values = compute_wire_field_profile(
        wire_length=wire_length,
        current=current,
        max_distance=max_distance,
        integration_steps=integration_steps,
    )
    st.subheader("Finite Straight Wire")
    geometry_col, field_col = st.columns(2)
    with geometry_col:
        st.pyplot(plot_wire_geometry(wire_length), clear_figure=True)
        st.caption(
            "This follows the wire geometry: the magnetic field is sampled at points a distance x "
            "from a finite straight wire of length 2L."
        )
    with field_col:
        st.pyplot(plot_wire_field_profile(distances, field_values), clear_figure=True)
        st.caption(
            "The curve is obtained by numerical integration along the wire, following the Biot-Savart style setup "
            "for this model."
        )
    if animate_wire_steps:
        st.subheader("Wire Integration Animation")
        animate_wire_integration(
            wire_length=wire_length,
            current=current,
            max_distance=max_distance,
            integration_steps=integration_steps,
            frame_delay=animation_delay,
        )
    if animate_wire_motion:
        st.subheader("Wire Field-Motion Animation")
        tracer_frames = generate_wire_tracer_frames(num_particles=4, num_steps=40)
        animate_wire_field_motion(
            wire_length=wire_length,
            tracer_frames=tracer_frames,
            frame_delay=animation_delay,
        )
elif section_name == "Magnetic Field from Current":
    st.info("Set the wire parameters in the sidebar and click 'Run simulation' to compute the magnetic field of a finite straight wire.")
elif section_name == "Helmholtz Coils" and run_button:
    helmholtz_result = compute_helmholtz_profiles(
        radius=radius,
        current=current,
        separation=separation,
        axis_range=axis_range,
        integration_steps=integration_steps,
    )
    st.subheader("Helmholtz Coils")
    geometry_col, axis_col = st.columns(2)
    with geometry_col:
        st.pyplot(plot_helmholtz_geometry(radius, separation), clear_figure=True)
        st.caption(
            "Two identical circular coils are centered on the z-axis and parallel to the x-y plane. "
            "The default Helmholtz condition is separation = radius."
        )
    with axis_col:
        st.pyplot(
            plot_helmholtz_axis_comparison(
                helmholtz_result["z_points"],
                helmholtz_result["b_axis_numeric"],
                helmholtz_result["b_axis_exact"],
                radius,
            ),
            clear_figure=True,
        )
        st.caption(
            "Numerical Biot-Savart integration is compared with the exact on-axis result for each loop and their sum."
        )

    profile_col, uniform_col = st.columns(2)
    with profile_col:
        st.pyplot(
            plot_helmholtz_x_profile(
                helmholtz_result["x_points"],
                helmholtz_result["b_x_magnitude"],
                helmholtz_result["b_x_z_component"],
            ),
            clear_figure=True,
        )
    with uniform_col:
        st.pyplot(
            plot_helmholtz_uniformity(
                helmholtz_result["z_points"],
                helmholtz_result["uniformity"],
                radius,
            ),
            clear_figure=True,
        )

    metric_col_1, metric_col_2, metric_col_3 = st.columns(3)
    with metric_col_1:
        st.metric("Mean on-axis relative error", f"{100.0 * float(helmholtz_result['mean_axis_relative_error']):.3f}%")
    with metric_col_2:
        st.metric("Max on-axis relative error", f"{100.0 * float(helmholtz_result['max_axis_relative_error']):.3f}%")
    with metric_col_3:
        st.metric(
            "Max center-window nonuniformity",
            f"{100.0 * float(helmholtz_result['max_uniformity_center_window']):.3f}%",
        )
elif section_name == "Helmholtz Coils":
    st.info(
        "Set the coil parameters in the sidebar and click 'Run simulation' to compare numerical and exact "
        "Helmholtz-coil fields on the z-axis and inspect the x-axis profile."
    )
elif section_name == "Solenoid Field" and run_button:
    z_points, field_values = compute_solenoid_axis_field(
        radius=radius,
        solenoid_length=solenoid_length,
        turns=turns,
        current=current,
        axis_range=axis_range,
    )
    st.subheader("Finite Solenoid")
    geometry_col, field_col = st.columns(2)
    with geometry_col:
        st.pyplot(plot_solenoid_geometry(radius, solenoid_length), clear_figure=True)
        st.caption(
            "The solenoid is modeled as a stack of circular current loops. The dashed line marks the axis where the field is sampled."
        )
    with field_col:
        st.pyplot(plot_solenoid_axis_field(z_points, field_values, solenoid_length), clear_figure=True)
        st.caption(
            "The shaded axial region lies inside the solenoid. The field is strongest and more nearly uniform there, "
            "while it drops outside the coil."
        )
    if animate_solenoid_steps:
        st.subheader("Solenoid Buildup Animation")
        animate_solenoid_buildup(
            radius=radius,
            solenoid_length=solenoid_length,
            turns=turns,
            current=current,
            axis_range=axis_range,
            frame_delay=animation_delay,
        )
    if animate_solenoid_motion:
        st.subheader("Solenoid Field-Circulation Animation")
        if auto_solenoid_field_lines:
            display_field_lines = estimate_solenoid_field_line_count(turns, solenoid_length, current)
        else:
            display_field_lines = solenoid_field_lines
        tracer_frames = generate_solenoid_tracer_frames(
            solenoid_length=solenoid_length,
            radius=radius,
            num_particles=max(4, 3 * display_field_lines),
            num_steps=22,
        )
        animate_solenoid_field_motion(
            solenoid_length=solenoid_length,
            radius=radius,
            tracer_frames=tracer_frames,
            frame_delay=animation_delay,
        )
        if auto_solenoid_field_lines:
            st.caption(
                f"Auto mode active: showing {display_field_lines} field lines from turn density (N/L) and current."
            )
    if animate_solenoid_length_mode:
        st.subheader("Solenoid Length-Change Animation (Turns Fixed)")
        animate_solenoid_length_change(
            base_length=solenoid_length,
            radius=radius,
            turns=turns,
            current=current,
            frame_delay=animation_delay,
            num_frames=20,
            auto_field_lines=auto_solenoid_field_lines,
            manual_field_line_count=solenoid_field_lines,
        )
        st.caption("Turns stay fixed while length changes; N/L and field strength update frame-by-frame.")
elif section_name == "Solenoid Field":
    st.info("Set the solenoid parameters in the sidebar and click 'Run simulation' to compute the field along the axis of a finite solenoid.")
else:
    st.info("Set the parameters in the sidebar and click 'Run simulation'.")
