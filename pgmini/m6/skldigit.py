from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import pairwise_distances
import numpy as np
import math
import matplotlib.pyplot as plt
from collections import namedtuple
from pgmini.m1 import OutcomeSpace
from pgmini.m3 import MarkovNetwork
from pgmini.m6 import TabularLogFactor
from scipy.ndimage import gaussian_filter1d


Config = namedtuple('Config', ['height', 'width', 'base_name'])
config = Config(8, 8, "X")

def get_binarized_digits_splits(
    dev_size=0.1,
    test_size=0.1,
    threshold=8,
    random_state=42,
):
    """
    dev_size: percentage of total data size
    test_size: percentage of total data size
    threshold: for binarization
    random_state: for sklearn `train_test_split`
    
    Return (x_train, y_train), (x_dev, y_dev), (x_test, y_test)
        x_train has shape [train_size, 8, 8], these are the images;
        y_train has shape [train_size], these are the labels;
        it's similar for the dev and test
    """
    if dev_size <= 0 or test_size <= 0 or dev_size + test_size >= 1:
        raise ValueError("dev_size and test_size must be positive and sum to less than 1.")

    digits = load_digits()
    X = (digits.images > threshold).astype(np.uint8)
    y = digits.target

    # First set aside dev + test data
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=dev_size + test_size,
        stratify=y,
        random_state=random_state,
    )

    # Split the held-out data into dev and test at the requested proportions
    test_fraction_of_temp = test_size / (dev_size + test_size)
    X_dev, X_test, y_dev, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=test_fraction_of_temp,
        stratify=y_temp,
        random_state=random_state,
    )

    return (X_train, y_train), (X_dev, y_test), (X_test, y_test)

def show_samples(images, labels=None, n=16, cols=4, seed=0):
    """
    Display up to n randomly selected images in a grid.
    images: [data_size, height, width]
    labels: optional [data_size]
    n: number of images to draw from the dataset    
    """
    images = np.asarray(images)

    if images.ndim != 3:
        raise ValueError("images must have shape (N, height, width)")
    if len(images) == 0:
        raise ValueError("images is empty")
    if n < 1 or cols < 1:
        raise ValueError("n and cols must be positive")
    if labels is not None and len(labels) != len(images):
        raise ValueError("labels must have one entry per image")

    n_show = min(n, len(images))
    indices = np.random.default_rng(seed).choice(len(images), size=n_show, replace=False)
    rows = math.ceil(n_show / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(2 * cols, 2 * rows))
    axes = np.atleast_1d(axes).ravel()

    for ax, idx in zip(axes, indices):
        ax.imshow(images[idx], cmap="gray", vmin=0, vmax=1)
        if labels is not None:
            ax.set_title(f"Label: {labels[idx]}")
        ax.set_xticks([])
        ax.set_yticks([])

    for ax in axes[n_show:]:
        ax.axis("off")

    fig.tight_layout()
    plt.show()
    return fig, axes    

def make_rv_name(row: int, col: int, base_name=config.base_name):
    """Return a string lke X[i,j]"""
    return f"{base_name}[{row},{col}]"
    
def image_to_assignment(image, height=config.height, width=config.width, base_name=config.base_name):
    """
    Convert one binarized image or a batch of images to pgmini assignments (assignments are dictionaries mapping rv_name to outcome).

    image: accepts shape (height, width) or (N, height, width).
    
    Returns a dict for one image or a list of dicts for a batch.
    """
    images = np.asarray(image)
    single_image = images.ndim == 2

    if single_image:
        images = images[None, :, :]

    if images.ndim != 3 or images.shape[1:] != (height, width):
        raise ValueError(
            f"Expected an image with shape ({height}, {width}) "
            f"or a batch with shape (N, {height}, {width})."
        )
    if not np.all((images == 0) | (images == 1)):
        raise ValueError("Expected binarized images with values 0 or 1.")

    assignments = [
        {
            make_rv_name(i, j, base_name=base_name): int(images[n, i, j])
            for i in range(height)
            for j in range(width)
        }
        for n in range(images.shape[0])
    ]

    return assignments[0] if single_image else assignments

def assignment_to_image(assignment, height=config.height, width=config.width, base_name=config.base_name):
    """
    Convert one pgmini assignment or a list of pgmini assignments to feature vectors.

    assignment: one dict or a list of dicts
    
    Variable names are expected to have the form ``X[i,j]`` (or use
    ``base_name`` in place of ``X``), with zero-based indices.

    Returns shape (D,) for one assignment or (N, D) for a batch.
    """
    single_assignment = isinstance(assignment, dict)

    if single_assignment:
        assignment_list = [assignment]
    elif isinstance(assignment, list) and all(
        isinstance(a, dict) for a in assignment
    ):
        if not assignment:
            raise ValueError("Pass at least one assignment.")
        assignment_list = assignment
    else:
        raise TypeError("Pass one assignment dict or a list of assignment dicts.")

    if height <= 0 or width <= 0:
        raise ValueError("height and width must be positive.")

    images = np.empty((len(assignment_list), height, width), dtype=np.uint8)

    for n, a in enumerate(assignment_list):
        for i in range(height):
            for j in range(width):
                rv_name = f"{base_name}[{i},{j}]"
                if rv_name not in a:
                    raise KeyError(f"Assignment is missing variable {rv_name!r}.")

                value = a[rv_name]
                if value not in (0, 1):
                    raise ValueError(
                        f"Variable {rv_name!r} must have outcome 0 or 1; "
                        f"got {value!r}."
                    )
                images[n, i, j] = value

    return images[0] if single_assignment else images        


def image_to_incomplete_assignment(
    image,
    height=config.height,
    width=config.width,
    base_name=config.base_name,
    top_k=None,
    dropout_rate=0.0,
    random_state=None,
):
    """
    Like image_to_assignment but allows to discard some pixel assignments, for 
    example to be used in a reconstruction experiment.

    image: accepts shape (height, width) or (N, height, width). 
    top_k: includes only the top `top_k` rows. 
    dropout_rate: each key is independently
        omitted with probability `dropout_rate`

    Returns a dict for
        one image or a list of dicts for a batch.
    """
    images = np.asarray(image)
    single_image = images.ndim == 2

    if single_image:
        images = images[None, :, :]

    if images.ndim != 3 or images.shape[1:] != (height, width):
        raise ValueError(
            f"Expected an image with shape ({height}, {width}) "
            f"or a batch with shape (N, {height}, {width})."
        )
    if not np.all((images == 0) | (images == 1)):
        raise ValueError("Expected binarized images with values 0 or 1.")

    if top_k is None:
        top_k = height
    if not isinstance(top_k, (int, np.integer)) or not 0 <= top_k <= height:
        raise ValueError(f"top_k must be an integer between 0 and {height}.")
    if not 0.0 <= dropout_rate <= 1.0:
        raise ValueError("dropout_rate must be between 0 and 1.")

    rng = np.random.default_rng(random_state)
    keep = rng.random((images.shape[0], top_k, width)) >= dropout_rate

    assignments = [
        {
            make_rv_name(i, j, base_name=base_name): int(images[n, i, j])
            for i in range(top_k)
            for j in range(width)
            if keep[n, i, j]
        }
        for n in range(images.shape[0])
    ]

    return assignments[0] if single_image else assignments    


def plot_assignment(assignment, height=config.height, width=config.width, base_name=config.base_name):
    """Plot an assignment as an image"""
    image = np.array([
        [assignment.get(make_rv_name(i, j, base_name=base_name), 0.5)
         for j in range(width)]
        for i in range(height)
    ])

    fig, ax = plt.subplots()
    ax.imshow(image, cmap="gray", vmin=0, vmax=1)
    ax.set_xticks([])
    ax.set_yticks([])
    plt.show()

    return fig, ax


# def plot_five_assignments(assignments, labels=None, height=config.height, width=config.width, base_name=config.base_name):
#     """Plot 5 assignments as an image"""
#     if len(assignments) != 5:
#         raise ValueError("Pass exactly five assignments.")
#     if labels is not None and len(labels) != 5:
#         raise ValueError("Pass exactly five labels, or leave labels=None.")

#     fig, axes = plt.subplots(1, 5, figsize=(10, 2.5))

#     for k, (ax, assignment) in enumerate(zip(axes, assignments)):
#         image = np.array([
#             [assignment.get(make_rv_name(i, j, base_name=base_name), 0.5)
#              for j in range(width)]
#             for i in range(height)
#         ])
#         ax.imshow(image, cmap="gray", vmin=0, vmax=1)
#         ax.set_xticks([])
#         ax.set_yticks([])
#         if labels is not None:
#             ax.set_title(str(labels[k]))

#     fig.tight_layout()
#     plt.show()
#     return fig, axes

def plot_assignments(
    assignments,
    num_rows,
    num_cols,
    labels=None,
    height=config.height,
    width=config.width,
    base_name=config.base_name,
):
    """Plot the first num_rows * num_cols assignments as images."""
    if num_rows <= 0 or num_cols <= 0:
        raise ValueError("num_rows and num_cols must be positive.")

    n_samples = num_rows * num_cols
    if len(assignments) < n_samples:
        raise ValueError(f"Need at least {n_samples} assignments.")
    if labels is not None and len(labels) < n_samples:
        raise ValueError(f"Provide at least {n_samples} labels, or leave labels=None.")

    fig, axes = plt.subplots(
        num_rows,
        num_cols,
        figsize=(2.5 * num_cols, 2.5 * num_rows),
        squeeze=False,
    )

    for k, ax in enumerate(axes.flat):
        assignment = assignments[k]
        image = np.array([
            [
                assignment.get(make_rv_name(i, j, base_name=base_name), 0.5)
                for j in range(width)
            ]
            for i in range(height)
        ])

        ax.imshow(image, cmap="gray", vmin=0, vmax=1)
        ax.set_xticks([])
        ax.set_yticks([])
        if labels is not None:
            ax.set_title(str(labels[k]))

    fig.tight_layout()
    plt.show()
    return fig, axes        

def initialize_mn_parameters(height=config.height, width=config.width, base_name=config.base_name, seed=0, scale=0.01, rng = np.random.RandomState(42)):
    """
    Initialize log-linear parameters 
    and return a dict mapping the scope (tuple of rvs) to the parameter table that will 
    be used to parameterise the factor in the MN.
    """

    if height < 1 or width < 1:
        raise ValueError("height and width must be positive")

    parameter_tables = dict()    

    # Unary tables: shape (2,)
    for i in range(height):
        for j in range(width):
            scope = (make_rv_name(i, j, base_name=base_name),)
            parameter_tables[scope] = rng.normal(0.0, scale, size=2)

    # Horizontal pairwise tables: shape (2, 2)
    for i in range(height):
        for j in range(width - 1):
            scope = (make_rv_name(i, j, base_name=base_name), make_rv_name(i, j + 1, base_name=base_name))
            parameter_tables[scope] = rng.normal(0.0, scale, size=[2,2])

    # Vertical pairwise tables: shape (2, 2)
    for i in range(height - 1):
        for j in range(width):
            scope = (make_rv_name(i, j, base_name=base_name), make_rv_name(i + 1, j, base_name=base_name))
            parameter_tables[scope] = rng.normal(0.0, scale, size=[2,2])

    return parameter_tables

def make_mn(parameters: dict) -> MarkovNetwork:
    """
    parameters: dict mapping the scope of a factor (tuple of rv names) to the table of real-valued parameters 
     used to parameterise the factor.
    return MarkovNetwork
    """
    factors = []
    for scope, table in parameters.items():
        outcome_spaces = {rv_name: OutcomeSpace([0, 1]) for rv_name in scope}
        factors.append(TabularLogFactor(scope, outcome_spaces=outcome_spaces, values=table))
    return MarkovNetwork(factors)    

def ve_order(height=config.height, width=config.width, base_name=config.base_name):
    """Return a simple sweep elimination order for a grid MN."""
    if width <= height:
        coordinates = (
            (i, j)
            for i in range(height)
            for j in range(width)
        )
    else:
        coordinates = (
            (i, j)
            for j in range(width)
            for i in range(height)
        )

    return [make_rv_name(i, j, base_name=base_name) for i, j in coordinates]    

def feature_vectors(images):
    """Return unary and adjacent-pair indicator features.

    Accepts one image of shape (H, W) or a batch of shape (N, H, W).
    Returns one feature vector for a single image, or a feature matrix
    for a batch.

    Pair-state order is 00, 01, 10, 11, encoded as 2 * left + right.
    """
    images = np.asarray(images)

    single_image = images.ndim == 2
    if single_image:
        images = images[None, :, :]

    if images.ndim != 3:
        raise ValueError("Expected an image (H, W) or batch (N, H, W).")

    batch_size, height, width = images.shape
    if height == 0 or width == 0:
        raise ValueError("Images must have positive height and width.")

    if not np.all((images == 0) | (images == 1)):
        raise ValueError("Images must be binarized, with pixel values 0 or 1.")

    images = images.astype(np.uint8, copy=False)

    # Unary features: one of two active features per pixel.
    unary = np.eye(2, dtype=np.float32)[images].reshape(batch_size, -1)

    # Pair-state codes for horizontal and vertical neighboring pixels.
    horizontal = (
        2 * images[:, :, :-1] + images[:, :, 1:]
    ).reshape(batch_size, -1)

    vertical = (
        2 * images[:, :-1, :] + images[:, 1:, :]
    ).reshape(batch_size, -1)

    pair_codes = np.concatenate([horizontal, vertical], axis=1)

    # Pairwise features: one of four active features per grid edge.
    pairwise = np.eye(4, dtype=np.float32)[pair_codes].reshape(batch_size, -1)

    features = np.concatenate([unary, pairwise], axis=1)
    return features[0] if single_image else features    

def parameter_tables_to_vector(
    parameter_tables, height=config.height, width=config.width, base_name=config.base_name):
    """Flatten parameter tables in the same order as feature_vectors."""
    if height < 1 or width < 1:
        raise ValueError("height and width must be positive.")

    ordered_scopes = []

    # Unary tables, row-major pixel order.
    for i in range(height):
        for j in range(width):
            scope = (make_rv_name(i, j, base_name=base_name),)
            ordered_scopes.append((scope, (2,)))

    # Horizontal pair tables, row-major edge order.
    for i in range(height):
        for j in range(width - 1):
            scope = (
                make_rv_name(i, j, base_name=base_name),
                make_rv_name(i, j + 1, base_name=base_name),
            )
            ordered_scopes.append((scope, (2, 2)))

    # Vertical pair tables, row-major edge order.
    # The first variable is the upper pixel, matching the initializer
    # and feature_vectors' vertical pair-state ordering.
    for i in range(height - 1):
        for j in range(width):
            scope = (
                make_rv_name(i, j, base_name=base_name),
                make_rv_name(i + 1, j, base_name=base_name),
            )
            ordered_scopes.append((scope, (2, 2)))

    expected_scopes = {scope for scope, _ in ordered_scopes}
    actual_scopes = set(parameter_tables)

    missing = expected_scopes - actual_scopes
    extra = actual_scopes - expected_scopes
    if missing:
        raise KeyError(f"Missing parameter tables for scopes: {sorted(missing)}")
    if extra:
        raise ValueError(f"Unexpected parameter-table scopes: {sorted(extra)}")

    vectors = []
    for scope, expected_shape in ordered_scopes:
        table = np.asarray(parameter_tables[scope])
        if table.shape != expected_shape:
            raise ValueError(
                f"Table for scope {scope} has shape {table.shape}; "
                f"expected {expected_shape}."
            )
        vectors.append(table.reshape(-1))

    return np.concatenate(vectors)    

def vector_to_parameter_tables(vector, height=config.height, width=config.width, base_name=config.base_name):
    """Convert a flat parameter vector to a dict of parameter tables."""
    if height < 1 or width < 1:
        raise ValueError("height and width must be positive.")

    vector = np.asarray(vector)
    if vector.ndim != 1:
        raise ValueError("Expected a one-dimensional parameter vector.")

    expected_size = (
        2 * height * width
        + 4 * (height * (width - 1) + (height - 1) * width)
    )
    if vector.size != expected_size:
        raise ValueError(
            f"Expected a vector of length {expected_size}; got {vector.size}."
        )

    parameter_tables = {}
    offset = 0

    def add_table(scope, shape):
        nonlocal offset
        size = int(np.prod(shape))
        parameter_tables[scope] = vector[offset : offset + size].reshape(shape).copy()
        offset += size

    # Unary tables, row-major pixel order.
    for i in range(height):
        for j in range(width):
            scope = (make_rv_name(i, j, base_name=base_name),)
            add_table(scope, (2,))

    # Horizontal pair tables, row-major edge order.
    for i in range(height):
        for j in range(width - 1):
            scope = (
                make_rv_name(i, j, base_name=base_name),
                make_rv_name(i, j + 1, base_name=base_name),
            )
            add_table(scope, (2, 2))

    # Vertical pair tables, row-major edge order.
    for i in range(height - 1):
        for j in range(width):
            scope = (
                make_rv_name(i, j, base_name=base_name),
                make_rv_name(i + 1, j, base_name=base_name),
            )
            add_table(scope, (2, 2))

    return parameter_tables    

def plot_training_log(training_log, skip=1):
    
    records = training_log[skip:]
    steps = np.array([rec["step"] for rec in records])
    dev_log_likelihood = np.array([rec["dev_log_likelihood"] for rec in records])
    dev_ppl = np.array([rec["dev_ppl"] for rec in records])
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    plots = [
        (axes[0], dev_log_likelihood, "log-likelihood"),
        (axes[1], dev_ppl, "perplexity"),
    ]
    
    for ax, values, ylabel in plots:
        smoothed = gaussian_filter1d(values, sigma=2)
        ax.plot(steps, values, linestyle="None", marker="D", label="Measurement")
        ax.plot(steps, smoothed, linestyle="--", label="Smoothed")
        ax.set_xlabel("Step")
        ax.set_ylabel(ylabel)
        ax.legend()
    
    fig.tight_layout()
    return fig, axes


def mmd2_hamming(real_samples, model_samples, gamma=5.0):
    """
    Biased MMD^2 between two batches of binary samples.
    Inputs should have shapes (N, 8, 8) or (N, 64).
    """
    real = np.asarray(real_samples)
    model = np.asarray(model_samples)

    if real.ndim < 2 or model.ndim < 2:
        raise ValueError("Pass batches of samples, e.g. shape (N, 8, 8).")

    real = real.reshape(real.shape[0], -1)
    model = model.reshape(model.shape[0], -1)

    if len(real) == 0 or len(model) == 0:
        raise ValueError("Both sample batches must be non-empty.")
    if not np.all((real == 0) | (real == 1)) or not np.all((model == 0) | (model == 1)):
        raise ValueError("Samples must contain only 0s and 1s.")
    if gamma <= 0:
        raise ValueError("gamma must be positive.")

    def kernel(a, b):
        distances = pairwise_distances(a, b, metric="hamming")
        return np.exp(-gamma * distances)

    score = (
        kernel(real, real).mean()
        + kernel(model, model).mean()
        - 2 * kernel(real, model).mean()
    )
    return float(max(score, 0.0))  # clamp tiny numerical negatives

    