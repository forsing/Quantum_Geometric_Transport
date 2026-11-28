# Quantum_Geometric_Transport



from pathlib import Path
from itertools import combinations
from math import comb, fsum
import csv
import random
import time

import numpy as np
from numba import njit, prange, set_num_threads
from scipy.optimize import minimize
from qiskit import QuantumCircuit
from qiskit.circuit.library import StatePreparation
from qiskit.quantum_info import Statevector


random.seed(39)
np.random.seed(39)
set_num_threads(4)

 

FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4728_k95.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4728_k95_loto_2986.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4728_k95_loto_plus_1742.csv"),
)



N = 39
K = 7

METRIC_STRENGTHS = (0.5, 2.0)
REGULARIZATIONS = (0.01, 0.001)

NEIGHBOURS = 12
STATE_HALF_LIFE = 8.0
AMPLITUDE_SCALE = 0.55

GRAD_TOL = 2e-5
MAX_ITER = 400
DETAILS = False


def read_csv(path):
    rows = []

    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        sample = stream.read(8192)
        stream.seek(0)

        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t ")
        except csv.Error:
            dialect = csv.excel

        for line_number, row in enumerate(csv.reader(stream, dialect), 1):
            row = [cell.strip() for cell in row if cell.strip()]
            if not row:
                continue

            if len(row) != K:
                raise ValueError(
                    f"Red {line_number}: potrebno je sedam brojeva."
                )

            try:
                values = [int(cell) for cell in row]
            except ValueError as exc:
                raise ValueError(
                    f"Red {line_number}: CSV mora biti bez zaglavlja."
                ) from exc

            if (
                len(set(values)) != K
                or min(values) < 1
                or max(values) > N
            ):
                raise ValueError(
                    f"Red {line_number}: neispravna kombinacija."
                )

            rows.append(sorted(value - 1 for value in values))

    draws = np.asarray(rows, dtype=np.int64)
    if len(draws) < 150:
        raise ValueError("Potrebno je najmanje 150 istorijskih kola.")

    return draws


def history_states(draws):
    """
    Stanje posle kola t zavisi samo od kola 0,...,t.
    Pozitivna regularizacija sluzi stabilnom korenovanju.
    """
    observations = np.zeros((len(draws), N), dtype=np.float64)
    observations[np.arange(len(draws))[:, None], draws] = 1.0 / K

    rate = 1.0 - np.exp(-np.log(2.0) / STATE_HALF_LIFE)
    memory = observations[0].copy()
    states = np.empty_like(observations)

    for t, observed in enumerate(observations):
        memory += rate * (observed - memory)
        state = np.sqrt(memory + 1e-6)
        states[t] = state / np.linalg.norm(state)

    return np.ascontiguousarray(states)


def learn_metric(training_states, strength):
    """
    Regularizovana Mahalanobisova geometrija promena.

    L preslikava istorijsko stanje na jedinicnu sferu:
        psi = L*x / ||L*x||.

    Metrika se procenjuje iskljucivo iz trening dela.
    """
    n = training_states.shape[1]
    differences = np.diff(training_states, axis=0)
    covariance = differences.T @ differences / max(1, len(differences))

    values, vectors = np.linalg.eigh(covariance)
    values = np.maximum(values, 0.0)
    largest = float(values.max())

    if largest <= 1e-14:
        return np.eye(n), np.eye(n)

    eigen_scales = 1.0 / np.sqrt(1.0 + strength * values / largest)

    transform = (vectors * eigen_scales[None, :]) @ vectors.T
    inverse = (vectors * (1.0 / eigen_scales)[None, :]) @ vectors.T

    return np.ascontiguousarray(transform), np.ascontiguousarray(inverse)


@njit
def sphere_log(source, destination):
    cosine = 0.0
    for i in range(len(source)):
        cosine += source[i] * destination[i]
    cosine = min(1.0, max(-1.0, cosine))

    if cosine <= -1.0 + 1e-10:
        raise ValueError("Logaritamska mapa nije jednoznacna kod antipoda.")

    sine = np.sqrt(max(0.0, 1.0 - cosine * cosine))
    factor = np.arccos(cosine) / sine if sine > 1e-10 else 1.0

    result = factor * (destination - cosine * source)

    # Uklanjanje numericke komponente normalne na tangentni prostor.
    projection = 0.0
    for i in range(len(source)):
        projection += source[i] * result[i]
    result -= projection * source

    return result


@njit
def parallel_transport(source, destination, tangent):
    cosine = 0.0
    projection = 0.0

    for i in range(len(source)):
        cosine += source[i] * destination[i]
        projection += tangent[i] * destination[i]

    denominator = 1.0 + cosine
    if denominator <= 1e-10:
        raise ValueError("Paralelni transport je neodredjen kod antipoda.")

    return tangent - (projection / denominator) * (source + destination)


@njit
def sphere_exp(source, tangent):
    length = np.sqrt(np.sum(tangent * tangent))
    if length <= 1e-12:
        result = source + tangent
    else:
        result = (
            np.cos(length) * source
            + (np.sin(length) / length) * tangent
        )

    return result / np.sqrt(np.sum(result * result))


@njit
def pullback_tangent(tangent, original_state, inverse, inverse_norm):
    raw = inverse @ tangent
    projection = np.sum(original_state * raw)
    return (raw - projection * original_state) / inverse_norm


@njit
def original_state_from_sphere(state, inverse):
    raw = inverse @ state
    return raw / np.sqrt(np.sum(raw * raw))


@njit(parallel=True)
def history_tangents(states):
    result = np.empty((len(states) - 1, states.shape[1]), dtype=np.float64)

    for index in prange(len(states) - 1):
        result[index] = sphere_log(states[index], states[index + 1])

    return result


@njit(parallel=True)
def transport_feature_chunk(
    original, states, tangents, inverse, inverse_norms,
    neighbours, start, stop
):
    n = states.shape[1]
    result = np.zeros((stop - start, n, 4), dtype=np.float64)

    for row in prange(stop - start):
        t = start + row
        if t == 0:
            continue

        count = min(neighbours, t)
        best_similarity = np.full(count, -np.inf)
        best_index = np.full(count, -1, dtype=np.int64)

        # Kandidat j koristi prelaz j -> j+1.
        # U trenutku t dozvoljeni su samo j < t.
        for j in range(t):
            similarity = 0.0
            for coordinate in range(n):
                similarity += states[t, coordinate] * states[j, coordinate]

            similarity = min(1.0, max(-1.0, similarity))

            if similarity <= best_similarity[count - 1]:
                continue

            position = count - 1
            while (
                position > 0
                and similarity > best_similarity[position - 1]
            ):
                best_similarity[position] = best_similarity[position - 1]
                best_index[position] = best_index[position - 1]
                position -= 1

            best_similarity[position] = similarity
            best_index[position] = j

        distances_squared = np.empty(count, dtype=np.float64)
        for j in range(count):
            angle = np.arccos(best_similarity[j])
            distances_squared[j] = angle * angle

        bandwidth = max(distances_squared[count - 1], 1e-12)
        weights = np.exp(-distances_squared / bandwidth)
        weights /= weights.sum()

        mean_tangent = np.zeros(n)
        mean_original = np.zeros(n)
        second_original = np.zeros(n)

        for neighbour in range(count):
            index = best_index[neighbour]
            transported = parallel_transport(
                states[index], states[t], tangents[index]
            )
            pulled = pullback_tangent(
                transported, original[t], inverse, inverse_norms[t]
            )

            weight = weights[neighbour]
            mean_tangent += weight * transported
            mean_original += weight * pulled
            second_original += weight * pulled * pulled

        variance = np.maximum(
            second_original - mean_original * mean_original, 0.0
        )

        forecast = original_state_from_sphere(
            sphere_exp(states[t], mean_tangent), inverse
        )

        last_tangent = parallel_transport(
            states[t - 1], states[t], tangents[t - 1]
        )
        persistence_forecast = original_state_from_sphere(
            sphere_exp(states[t], last_tangent), inverse
        )

        root_n = np.sqrt(float(n))
        for coordinate in range(n):
            current_probability = original[t, coordinate] ** 2
            deviation = np.sqrt(variance[coordinate])

            result[row, coordinate, 0] = np.tanh(
                n * (forecast[coordinate] ** 2 - current_probability)
            )
            result[row, coordinate, 1] = np.tanh(
                n * (
                    persistence_forecast[coordinate] ** 2
                    - current_probability
                )
            )
            result[row, coordinate, 2] = np.tanh(
                4.0 * root_n * deviation
            )
            result[row, coordinate, 3] = np.tanh(
                mean_original[coordinate]
                / (deviation + 0.02 / root_n)
            )

        for feature in range(4):
            mean = 0.0
            for coordinate in range(n):
                mean += result[row, coordinate, feature]
            mean /= n

            for coordinate in range(n):
                result[row, coordinate, feature] -= mean

    return result


def geometric_features(original, transform, inverse, verbose=True):
    states = original @ transform.T
    states /= np.linalg.norm(states, axis=1, keepdims=True)
    states = np.ascontiguousarray(states)

    inverse_norms = np.linalg.norm(states @ inverse.T, axis=1)
    tangents = history_tangents(states)

    result = np.empty((len(states), states.shape[1], 4), dtype=np.float64)
    last_report = time.monotonic()

    for start in range(0, len(states), 256):
        stop = min(len(states), start + 256)
        result[start:stop] = transport_feature_chunk(
            original, states, tangents, inverse, inverse_norms,
            NEIGHBOURS, start, stop,
        )

        now = time.monotonic()
        if verbose and now - last_report >= 30.0:
            print(
                f"Transport istorije: {stop}/{len(states)}.",
                flush=True,
            )
            last_report = now

    if not np.all(np.isfinite(result)):
        raise FloatingPointError("Geometrijske karakteristike nisu finitne.")

    return np.ascontiguousarray(result)


def prepare_features(states, training_pairs, strength):
    transform, inverse = learn_metric(
        states[:training_pairs + 1], strength
    )
    return geometric_features(states, transform, inverse)


@njit
def amplitude_fields(theta, features, k):
    """
    Zajednicka amplituda:
        A(S) = 1 + suma_{i u S} b_i.

    Ovo je koherentan zbir doprinosa, ne proizvod pojedinacnih
    verovatnoca. Njegov Bornov kvadrat sadrzi parne interakcije.
    """
    n = len(features)
    scale = AMPLITUDE_SCALE / max(k, 1)

    b = np.empty(n, dtype=np.complex128)
    derivative = np.zeros((n, 4), dtype=np.complex128)

    for i in range(n):
        real_part = np.tanh(
            theta[0] * features[i, 0] + theta[1] * features[i, 1]
        )
        imaginary_part = np.tanh(
            theta[2] * features[i, 2] + theta[3] * features[i, 3]
        )

        b[i] = scale * (real_part + 1j * imaginary_part)

        derivative[i, 0] = (
            scale * (1.0 - real_part * real_part) * features[i, 0]
        )
        derivative[i, 1] = (
            scale * (1.0 - real_part * real_part) * features[i, 1]
        )
        derivative[i, 2] = (
            1j * scale
            * (1.0 - imaginary_part * imaginary_part) * features[i, 2]
        )
        derivative[i, 3] = (
            1j * scale
            * (1.0 - imaginary_part * imaginary_part) * features[i, 3]
        )

    return b, derivative


@njit
def sample_statistics(theta, features, target, k, log_count):
    """
    Tacna normalizacija po svim k-podskupovima.

    Za B=sum b_i, D=sum |b_i|^2:
      Z/C(n,k) =
          1 + 2*p1*Re(B) + p2*|B|^2 + (p1-p2)*D,
      p1=k/n, p2=k(k-1)/(n(n-1)).
    """
    b, db = amplitude_fields(theta, features, k)
    n = len(b)

    p1 = k / n
    p2 = k * (k - 1) / (n * (n - 1)) if n > 1 else 0.0

    total = 0.0j
    diagonal = 0.0
    d_total = np.zeros(4, dtype=np.complex128)
    d_diagonal = np.zeros(4, dtype=np.float64)

    for i in range(n):
        total += b[i]
        diagonal += b[i].real ** 2 + b[i].imag ** 2

        for j in range(4):
            d_total[j] += db[i, j]
            d_diagonal[j] += (
                2.0 * (np.conjugate(b[i]) * db[i, j]).real
            )

    mean_power = (
        1.0
        + 2.0 * p1 * total.real
        + p2 * (total.real ** 2 + total.imag ** 2)
        + (p1 - p2) * diagonal
    )

    amplitude = 1.0 + 0.0j
    d_amplitude = np.zeros(4, dtype=np.complex128)

    for index in target:
        amplitude += b[index]
        for j in range(4):
            d_amplitude[j] += db[index, j]

    numerator = amplitude.real ** 2 + amplitude.imag ** 2
    gradient = np.empty(4, dtype=np.float64)

    for j in range(4):
        d_mean = (
            2.0 * p1 * d_total[j].real
            + 2.0 * p2 * (np.conjugate(total) * d_total[j]).real
            + (p1 - p2) * d_diagonal[j]
        )
        d_numerator = (
            2.0 * (np.conjugate(amplitude) * d_amplitude[j]).real
        )
        gradient[j] = (
            d_mean / mean_power - d_numerator / numerator
        )

    loss = log_count + np.log(mean_power) - np.log(numerator)
    return loss, gradient, mean_power


@njit(parallel=True)
def batch_statistics(theta, features, targets, k, log_count):
    losses = np.empty(len(targets), dtype=np.float64)
    gradients = np.empty((len(targets), 4), dtype=np.float64)

    for row in prange(len(targets)):
        loss, gradient, _ = sample_statistics(
            theta, features[row], targets[row], k, log_count
        )
        losses[row] = loss
        gradients[row] = gradient

    return losses, gradients


def objective(theta, features, targets, regularization):
    losses, gradients = batch_statistics(
        theta, features, targets, K, np.log(comb(N, K))
    )
    value = (
        float(losses.mean())
        + 0.5 * regularization * float(theta @ theta) / 4.0
    )
    gradient = (
        gradients.mean(axis=0) + regularization * theta / 4.0
    )

    if not np.isfinite(value) or not np.all(np.isfinite(gradient)):
        raise FloatingPointError("Nefinitan cilj ili gradijent.")

    return value, gradient


def fit_parameters(features, targets, regularization):
    theta = np.array([0.15, -0.10, 0.10, 0.15], dtype=np.float64)
    last_report = [time.monotonic()]
    iterations = [0]

    def callback(current):
        iterations[0] += 1
        now = time.monotonic()
        if now - last_report[0] >= 30.0:
            _, gradient = objective(
                current, features, targets, regularization
            )
            print(
                f"Ucenje: iteracija {iterations[0]} | "
                f"gradijent: {np.max(np.abs(gradient)):.6g}",
                flush=True,
            )
            last_report[0] = now

    for attempt in range(2):
        result = minimize(
            objective,
            theta,
            args=(features, targets, regularization),
            jac=True,
            method="BFGS",
            callback=callback,
            options={"gtol": GRAD_TOL, "maxiter": MAX_ITER},
        )

        theta = np.asarray(result.x, dtype=np.float64)
        _, gradient = objective(
            theta, features, targets, regularization
        )
        norm = float(np.max(np.abs(gradient)))

        if norm <= GRAD_TOL:
            return theta

        if attempt == 0:
            print(
                f"Nastavak optimizacije: gradijent={norm:.6g}.",
                flush=True,
            )

    raise RuntimeError(
        f"Optimizacija nije konvergirala; gradijent={norm:.6g}."
    )


def evaluate(theta, features, draws, start, stop):
    losses, _ = batch_statistics(
        theta,
        features[start:stop],
        np.ascontiguousarray(draws[start + 1:stop + 1]),
        K,
        np.log(comb(N, K)),
    )
    return float(losses.mean())


def cross_product(origin, first, second):
    return fsum((
        (first[0] - origin[0]) * (second[1] - origin[1]),
        -(first[1] - origin[1]) * (second[0] - origin[0]),
    ))


def convex_hull(points):
    """
    Svaka tacka sadrzi realni deo, imaginarni deo i masku kombinacije.
    Unutrasnje tacke nisu potrebne za maksimum konveksnog Bornovog
    kvadrata posle buducih translacija.
    """
    points = sorted(points, key=lambda value: (value[0], value[1], value[2]))

    unique = []
    for point in points:
        if (
            unique
            and point[0] == unique[-1][0]
            and point[1] == unique[-1][1]
        ):
            continue
        unique.append(point)

    if len(unique) <= 2:
        return unique

    lower = []
    for point in unique:
        while (
            len(lower) >= 2
            and cross_product(lower[-2], lower[-1], point) <= 0.0
        ):
            lower.pop()
        lower.append(point)

    upper = []
    for point in reversed(unique):
        while (
            len(upper) >= 2
            and cross_product(upper[-2], upper[-1], point) <= 0.0
        ):
            upper.pop()
        upper.append(point)

    return lower[:-1] + upper[:-1]


def geometric_maximum(b, k, max_run=4, verbose=True):
    """
    Tacno geometrijsko dekodiranje do numericke preciznosti.

    Stanje pamti:
      - broj izabranih brojeva;
      - duzinu zavrsnog uzastopnog niza;
      - konveksni omotac njihovih kompleksnih suma.

    Svi buduci dodaci predstavljaju translacije. Zato odbacivanje
    unutrasnjih tacaka cuva krajnji maksimum |1 + suma b_i|^2.
    """
    states = {(0, 0): [(0.0, 0.0, 0)]}
    last_report = time.monotonic()

    for index, value in enumerate(b):
        buckets = {}
        remaining = len(b) - index - 1

        for (count, run), points in states.items():
            if count + remaining >= k:
                buckets.setdefault((count, 0), []).extend(points)

            if count < k and run < max_run and count + 1 + remaining >= k:
                target = buckets.setdefault((count + 1, run + 1), [])
                bit = 1 << index

                target.extend(
                    (
                        real + float(value.real),
                        imaginary + float(value.imag),
                        mask | bit,
                    )
                    for real, imaginary, mask in points
                )

        states = {
            key: convex_hull(points)
            for key, points in buckets.items()
        }

        now = time.monotonic()
        if verbose and now - last_report >= 30.0:
            vertices = sum(len(points) for points in states.values())
            print(
                f"NEXT geometrija: {index + 1}/{len(b)} | "
                f"temena: {vertices}.",
                flush=True,
            )
            last_report = now

    finalists = []
    for (count, _), points in states.items():
        if count == k:
            finalists.extend(points)

    if not finalists:
        raise RuntimeError("Nema dozvoljene NEXT kombinacije.")

    finalists = convex_hull(finalists)
    best_score = -np.inf
    best_mask = 0

    for real, imaginary, mask in finalists:
        score = (1.0 + real) ** 2 + imaginary ** 2
        if score > best_score:
            best_score = score
            best_mask = mask

    return best_mask, best_score


def has_five_consecutive(candidate):
    run = 1
    for previous, current in zip(candidate[:-1], candidate[1:]):
        run = run + 1 if current == previous + 1 else 1
        if run >= 5:
            return True
    return False


def qiskit_transport_check():
    coordinates = np.arange(N, dtype=np.float64)
    source = 1.0 + 0.3 * np.sin(0.21 * coordinates)
    destination = 1.0 + 0.3 * np.cos(0.17 * coordinates)
    source /= np.linalg.norm(source)
    destination /= np.linalg.norm(destination)

    tangent = np.sin(0.37 * coordinates)
    tangent -= source * (source @ tangent)
    tangent /= np.linalg.norm(tangent)

    cosine = float(source @ destination)
    sine = np.sqrt(1.0 - cosine * cosine)
    plane = (destination - cosine * source) / sine

    rotation = (
        np.eye(N)
        + (cosine - 1.0)
        * (np.outer(source, source) + np.outer(plane, plane))
        + sine * (np.outer(plane, source) - np.outer(source, plane))
    )

    if not np.allclose(rotation.T @ rotation, np.eye(N), atol=2e-11):
        raise AssertionError("Transportna rotacija nije unitarna.")

    extended = np.eye(64, dtype=np.complex128)
    extended[:N, :N] = rotation

    for initial_vector, expected_vector in (
        (source, destination),
        (tangent, parallel_transport(source, destination, tangent)),
    ):
        initial = np.zeros(64, dtype=np.complex128)
        expected = np.zeros(64, dtype=np.complex128)
        initial[:N] = initial_vector
        expected[:N] = expected_vector

        circuit = QuantumCircuit(6)
        circuit.append(StatePreparation(initial), list(range(6)))
        circuit.unitary(extended, list(range(6)))

        actual = Statevector.from_instruction(circuit).data
        if not np.allclose(actual, expected, atol=3e-10, rtol=3e-10):
            raise AssertionError("Qiskit paralelni transport nije prosao.")


def qiskit_sum_check():
    """
    Mala nezavisna provera koherentnog zbira I + D_1 + D_2.

    U modelu sedmorke postoje referentni put i sedam registarskih
    doprinosa. Njihova zajednicka amplituda racuna se analiticki,
    bez alokacije punog 42-qubitnog statevector-a.
    """
    b = np.array(
        [0.08 + 0.03j, -0.07 + 0.04j, 0.02 - 0.05j, 0.0j],
        dtype=np.complex128,
    )
    register_state = np.array(
        [1.0, 1.0, 1.0, 0.0], dtype=np.complex128
    ) / np.sqrt(3.0)
    path_state = register_state.copy()

    # Donja cetiri qubita: dva registra.
    # Qubit 4: pomocni qubit dilatacije.
    # Qubiti 5,6: tri koherentna puta.
    unitary = np.eye(128, dtype=np.complex128)

    for path in (1, 2):
        diagonal = np.array([
            b[index & 3] if path == 1 else b[(index >> 2) & 3]
            for index in range(16)
        ])
        complement = np.sqrt(1.0 - np.abs(diagonal) ** 2)

        dilation = np.zeros((32, 32), dtype=np.complex128)
        dilation[:16, :16] = np.diag(diagonal)
        dilation[:16, 16:] = -np.diag(complement)
        dilation[16:, :16] = np.diag(complement)
        dilation[16:, 16:] = np.diag(np.conjugate(diagonal))

        begin = path * 32
        unitary[begin:begin + 32, begin:begin + 32] = dilation

    circuit = QuantumCircuit(7)
    circuit.append(StatePreparation(register_state), [0, 1])
    circuit.append(StatePreparation(register_state), [2, 3])
    circuit.append(StatePreparation(path_state), [5, 6])
    circuit.unitary(unitary, list(range(7)))
    circuit.append(StatePreparation(path_state).inverse(), [5, 6])

    actual = Statevector.from_instruction(circuit).data[:16]
    expected = np.empty(16, dtype=np.complex128)

    for index in range(16):
        first = index & 3
        second = (index >> 2) & 3
        expected[index] = (
            register_state[first]
            * register_state[second]
            * (1.0 + b[first] + b[second]) / 3.0
        )

    if not np.allclose(actual, expected, atol=3e-10, rtol=3e-10):
        raise AssertionError("Qiskit koherentni zbir nije prosao.")


def internal_checks():
    n = 9
    k = 3
    theta = np.array([0.24, -0.18, 0.21, 0.13])
    features = np.sin(
        np.arange(n * 4, dtype=np.float64).reshape(n, 4) * 0.23
    )
    target = np.array([0, 3, 8], dtype=np.int64)
    log_count = np.log(comb(n, k))

    loss, gradient, mean_power = sample_statistics(
        theta, features, target, k, log_count
    )
    b, _ = amplitude_fields(theta, features, k)

    candidates = list(combinations(range(n), k))
    powers = np.array([
        abs(1.0 + b[list(candidate)].sum()) ** 2
        for candidate in candidates
    ])

    if not np.isclose(
        mean_power * comb(n, k), powers.sum(), rtol=2e-12
    ):
        raise AssertionError("Normalizacija nije tacna.")

    expected_loss = (
        np.log(powers.sum()) - np.log(abs(1.0 + b[target].sum()) ** 2)
    )
    if not np.isclose(loss, expected_loss, atol=2e-12):
        raise AssertionError("NLL nije tacan.")

    epsilon = 1e-5
    for parameter in range(4):
        plus = theta.copy()
        minus = theta.copy()
        plus[parameter] += epsilon
        minus[parameter] -= epsilon

        lp = sample_statistics(
            plus, features, target, k, log_count
        )[0]
        lm = sample_statistics(
            minus, features, target, k, log_count
        )[0]

        if not np.isclose(
            (lp - lm) / (2.0 * epsilon),
            gradient[parameter],
            atol=2e-7,
            rtol=2e-5,
        ):
            raise AssertionError(
                f"Neispravan gradijent: parametar {parameter}."
            )

    for boundary_k in (0, n):
        boundary_target = np.arange(boundary_k, dtype=np.int64)
        boundary_loss, boundary_gradient, _ = sample_statistics(
            theta,
            features,
            boundary_target,
            boundary_k,
            np.log(comb(n, boundary_k)),
        )
        if (
            abs(boundary_loss) > 2e-11
            or np.max(np.abs(boundary_gradient)) > 2e-11
        ):
            raise AssertionError("Granicni slucaj nije prosao.")

    permutation = np.array([6, 0, 8, 2, 1, 7, 4, 3, 5])
    inverse_permutation = np.argsort(permutation)
    permuted_loss = sample_statistics(
        theta,
        np.ascontiguousarray(features[permutation]),
        np.ascontiguousarray(inverse_permutation[target]),
        k,
        log_count,
    )[0]
    if not np.isclose(loss, permuted_loss, atol=2e-12):
        raise AssertionError("Raspodela zavisi od numerickih oznaka.")

    _, maximum = geometric_maximum(b, k, verbose=False)
    if not np.isclose(maximum, powers.max(), atol=2e-11):
        raise AssertionError("Geometrijski maksimum nije tacan.")

    # Neoptereceni maksimum ovog primera ima pet uzastopnih.
    restricted_b = np.array(
        [0.08] * 5 + [-0.04] * 4, dtype=np.complex128
    )
    allowed = [
        abs(1.0 + restricted_b[list(candidate)].sum()) ** 2
        for candidate in combinations(range(n), 5)
        if not has_five_consecutive(candidate)
    ]
    mask, maximum = geometric_maximum(
        restricted_b, 5, verbose=False
    )
    chosen = [i for i in range(n) if mask & (1 << i)]

    if (
        has_five_consecutive(chosen)
        or not np.isclose(maximum, max(allowed), atol=2e-11)
    ):
        raise AssertionError("Ograniceni geometrijski maksimum nije tacan.")

    source = np.array([0.3, 0.4, 0.5], dtype=np.float64)
    destination = np.array([0.6, 0.2, 0.4], dtype=np.float64)
    source /= np.linalg.norm(source)
    destination /= np.linalg.norm(destination)

    tangent = np.array([0.2, -0.3, 0.1])
    tangent -= source * (source @ tangent)

    transported = parallel_transport(source, destination, tangent)
    returned = parallel_transport(destination, source, transported)

    if (
        not np.isclose(transported @ destination, 0.0, atol=2e-12)
        or not np.isclose(
            np.linalg.norm(tangent),
            np.linalg.norm(transported),
            atol=2e-12,
        )
        or not np.allclose(returned, tangent, atol=2e-12)
        or not np.allclose(
            sphere_exp(source, sphere_log(source, destination)),
            destination,
            atol=2e-12,
        )
    ):
        raise AssertionError("Sferna geometrija nije prosla provere.")

    toy_draws = np.array([
        sorted((t + 5 * j) % N for j in range(K))
        for t in range(60)
    ], dtype=np.int64)
    states = history_states(toy_draws)
    transform, inverse = learn_metric(states[:30], 1.0)

    full = geometric_features(states, transform, inverse, verbose=False)
    prefix = geometric_features(
        np.ascontiguousarray(states[:45]),
        transform,
        inverse,
        verbose=False,
    )

    if not np.allclose(full[:45], prefix, atol=1e-10, rtol=1e-9):
        raise AssertionError("Transport koristi buduce prelaze.")

    qiskit_transport_check()
    qiskit_sum_check()


def process_csv(path):
    draws = read_csv(path)
    states = history_states(draws)

    pair_count = len(draws) - 1
    training_end = int(0.70 * pair_count)
    validation_end = int(0.85 * pair_count)
    candidates = []

    print()
    print(f"CSV: {path.name}", flush=True)

    for strength in METRIC_STRENGTHS:
        print(
            f"Ucenje geometrije: metrika={strength:g}.",
            flush=True,
        )
        features = prepare_features(states, training_end, strength)

        for regularization in REGULARIZATIONS:
            print(
                f"Ucenje amplituda: reg={regularization:g}.",
                flush=True,
            )
            try:
                theta = fit_parameters(
                    features[:training_end],
                    np.ascontiguousarray(draws[1:training_end + 1]),
                    regularization,
                )
                validation_nll = evaluate(
                    theta, features, draws, training_end, validation_end
                )
                candidates.append(
                    (validation_nll, strength, regularization)
                )
            except (RuntimeError, FloatingPointError) as exc:
                print(f"PROVERA: kandidat odbacen: {exc}", flush=True)

    if not candidates:
        raise RuntimeError("Nijedan validacioni kandidat nije prosao.")

    validation_nll, strength, regularization = min(candidates)
    print(
        f"Validacija NLL: {validation_nll:.6f} | "
        f"metrika: {strength:g} | reg: {regularization:g}",
        flush=True,
    )

    print("Ucenje modela za test.", flush=True)
    features = prepare_features(states, validation_end, strength)
    theta = fit_parameters(
        features[:validation_end],
        np.ascontiguousarray(draws[1:validation_end + 1]),
        regularization,
    )
    test_nll = evaluate(
        theta, features, draws, validation_end, pair_count
    )
    print(f"Test NLL: {test_nll:.6f}", flush=True)

    print("Zavrsno ucenje: svi istorijski prelazi.", flush=True)
    features = prepare_features(states, pair_count, strength)
    theta = fit_parameters(
        features[:pair_count],
        np.ascontiguousarray(draws[1:]),
        regularization,
    )
    b, _ = amplitude_fields(theta, features[-1], K)

    if np.max(np.abs(b - b.mean())) <= 1e-12:
        raise RuntimeError(
            "NEXT amplitude ne razdvajaju kombinacije."
        )

    print("NEXT: maksimum preko konveksnih omotaca.", flush=True)
    mask, maximum = geometric_maximum(b, K)

    selected = np.array(
        [i for i in range(N) if mask & (1 << i)],
        dtype=np.int64,
    )
    if len(selected) != K:
        raise RuntimeError("NEXT nema sedam razlicitih brojeva.")

    result = (selected + 1).tolist()
    print(f"NEXT: {result}", flush=True)

    if np.array_equal(selected, draws[-1]):
        print("PROVERA: NEXT se poklapa sa poslednjim kolom.", flush=True)

    lower = sum(value <= 19 for value in result)
    if lower >= 6 or lower <= 1:
        print(
            "PROVERA: najmanje sest brojeva je u istoj polovini.",
            flush=True,
        )

    if DETAILS:
        print(f"Parametri: {theta.tolist()}")
        print(f"NEXT Bornov skor: {maximum:.10f}")

    return {
        "path": path,
        "draws": draws,
        "next": tuple(result),
        "b": b,
        "theta": theta,
    }


def main():
    print("Quantum Geometric Transport V1.")
    print("Ucena metrika, sferne amplitude i paralelni transport promena.")
    print("Sedam 6-qubitnih registara; koherentan zbir registarskih doprinosa.")
    print("Lokalna analiticka simulacija; Qiskit proverava transport i zbir.")
    print("Metrika, optimizacija i konveksni omotaci racunaju se klasicno.")
    print("Tacan NLL cele sedmorke; NEXT maksimum do numericke preciznosti.")
    print("NEXT: najvise cetiri uzastopna broja.")
    print("Pokretanje internih provera.", flush=True)

    try:
        internal_checks()
    except KeyboardInterrupt:
        print()
        print("Provera prekinuta korisnickim zahtevom.")
        return 130
    except Exception as exc:
        print(f"STOP: interna provera nije prosla: {exc}", flush=True)
        return 1

    print("Interne provere: prosle.", flush=True)

    results = []
    failed = False

    for path in FILES:
        try:
            results.append(process_csv(path))
        except KeyboardInterrupt:
            print()
            print("Obrada prekinuta korisnickim zahtevom.", flush=True)
            return 130
        except Exception as exc:
            failed = True
            print(f"STOP za ovaj CSV: {exc}", flush=True)

    for i in range(len(results)):
        for j in range(i + 1, len(results)):
            left = results[i]
            right = results[j]

            if left["next"] != right["next"]:
                continue

            same_input = np.array_equal(left["draws"], right["draws"])
            amplitude_difference = np.linalg.norm(
                left["b"] - right["b"]
            )

            print()
            print(
                f"PROVERA: isti NEXT za {left['path'].name} "
                f"i {right['path'].name}.",
                flush=True,
            )
            print(
                f"Isti CSV sadrzaj: {same_input} | "
                f"razlika amplituda: {amplitude_difference:.6g}",
                flush=True,
            )

    if failed:
        print()
        print("Obrada nije kompletna: neki CSV-ovi nisu prosli provere.")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())



"""
Quantum Geometric Transport V1.
Ucena metrika, sferne amplitude i paralelni transport promena.
Sedam 6-qubitnih registara; koherentan zbir registarskih doprinosa.
Lokalna analiticka simulacija; Qiskit proverava transport i zbir.
Metrika, optimizacija i konveksni omotaci racunaju se klasicno.
Tacan NLL cele sedmorke; NEXT maksimum do numericke preciznosti.
NEXT: najvise cetiri uzastopna broja.
Pokretanje internih provera.
Interne provere: prosle.

CSV: loto7_4728_k95.csv
Ucenje geometrije: metrika=0.5.
Ucenje amplituda: reg=0.01.
Ucenje amplituda: reg=0.001.
Ucenje geometrije: metrika=2.
Ucenje amplituda: reg=0.01.
Ucenje amplituda: reg=0.001.
Validacija NLL: 16.548146 | metrika: 0.5 | reg: 0.001
Ucenje modela za test.
Test NLL: 16.548879
Zavrsno ucenje: svi istorijski prelazi.
NEXT: maksimum preko konveksnih omotaca.
NEXT: [1, 4, 6, 21, 25, 28, 29]

CSV: loto7_4728_k95_loto_2986.csv
Ucenje geometrije: metrika=0.5.
Ucenje amplituda: reg=0.01.
Ucenje amplituda: reg=0.001.
Ucenje geometrije: metrika=2.
Ucenje amplituda: reg=0.01.
Ucenje amplituda: reg=0.001.
Validacija NLL: 16.548350 | metrika: 0.5 | reg: 0.001
Ucenje modela za test.
Test NLL: 16.549206
Zavrsno ucenje: svi istorijski prelazi.
NEXT: maksimum preko konveksnih omotaca.
NEXT: [4, 11, 23, 26, 30, 34, 39]

CSV: loto7_4728_k95_loto_plus_1742.csv
Ucenje geometrije: metrika=0.5.
Ucenje amplituda: reg=0.01.
Ucenje amplituda: reg=0.001.
Ucenje geometrije: metrika=2.
Ucenje amplituda: reg=0.01.
Ucenje amplituda: reg=0.001.
Validacija NLL: 16.548426 | metrika: 0.5 | reg: 0.001
Ucenje modela za test.
Test NLL: 16.549406
Zavrsno ucenje: svi istorijski prelazi.
NEXT: maksimum preko konveksnih omotaca.
NEXT: [4, 6, 11, 25, 28, 29, 33]
"""



"""
Geometrija koristi sferne kvantne amplitude, metriku procenjenu iz trening istorije i paralelni transport ranijih promena u trenutno stanje. Za izlaz sam postavio novu zajedničku amplitudu sedmorke. Njen maksimum može da se nađe preko konveksnih omotača, bez iscrpnog obilaska kombinacija.

V1 uči metriku istorijskih stanja, prenosi ranije promene paralelnim transportom i gradi zajedničku amplitudu sedmorke. NEXT se računa preko konveksnih omotača, uz najviše četiri uzastopna broja.

Provere geometrije, gradijenta, normalizacije, dekodiranja i Qiskit blokova ugrađene su u fajl.
"""
