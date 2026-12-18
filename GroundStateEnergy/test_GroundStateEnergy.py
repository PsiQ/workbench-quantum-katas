from dataclasses import dataclass
from functools import partial
from itertools import product
import matplotlib.pyplot as plt
import numpy as np
from numpy.linalg import matrix_power
from psiqdk.workbench import QPU, Qubits, QUFixed
from pytest import mark, approx
from random import randint, seed, random
from scipy.linalg import expm
from warnings import catch_warnings


@dataclass(frozen=True)
class HamiltonianTerm:
    c: float
    x_mask: int
    z_mask: int

try:
    from importnb import Notebook
    with catch_warnings(action="ignore", category=SyntaxWarning):
        with Notebook():
            import Workbook_GroundStateEnergy as ref
    ref_available = True
except ImportError as e:
    ref_available = False
    # Skip all tests in this file at once instead of one by one
    message = "importnb not installed" if "importnb" in str(e) else "workbook file not available"
    pytestmark = mark.skip(message)

# Run pytest in the folder to run all the tests on reference solutions 
# from the respective file instead of solutions in the Jupyter Notebook.

log_message = ""

# "problem" decorator: specifies that executing this cell tests this function using a test with a fixed name
def problem(fun):
    try:
        # Build test name
        test_name = "test_" + fun.__name__
        # Find test function; if none found, raise an exception
        test_func = globals()[test_name]
    except KeyError:
        print(f"Test {test_name} not found")
    else:
        # Run the test on this function
        try:
            test_func(fun)
        except Exception as e:
            print("Incorrect")
            if log_message != "":
                print(log_message)
            print(str(e))
        else:
            print("Correct!")

    return fun

####################################################################################################

# Hamiltonian coefficients format: bond length: [I, Z0, Z1, Z0Z1, X0X1, Y0Y1]
# Data from "Scalable Quantum Simulation of Molecular Energies" by O’Malley et al, https://arxiv.org/pdf/1512.06860, table 1.
h2_hamiltonian_coefficients = {
    0.20: [2.8489, 0.5678, -1.4508, 0.6799, 0.0791, 0.0791],
    0.25: [2.1868, 0.5449, -1.2870, 0.6719, 0.0798, 0.0798],
    0.30: [1.7252, 0.5215, -1.1458, 0.6631, 0.0806, 0.0806],
    0.35: [1.3827, 0.4982, -1.0226, 0.6537, 0.0815, 0.0815],
    0.40: [1.1182, 0.4754, -0.9145, 0.6438, 0.0825, 0.0825],
    0.45: [0.9083, 0.4534, -0.8194, 0.6336, 0.0835, 0.0835],
    0.50: [0.7381, 0.4325, -0.7355, 0.6233, 0.0846, 0.0846],
    0.55: [0.5979, 0.4125, -0.6612, 0.6129, 0.0858, 0.0858],
    0.60: [0.4808, 0.3937, -0.5950, 0.6025, 0.0870, 0.0870],
    0.65: [0.3819, 0.3760, -0.5358, 0.5921, 0.0883, 0.0883],
    0.70: [0.2976, 0.3593, -0.4826, 0.5818, 0.0896, 0.0896],
    0.75: [0.2252, 0.3435, -0.4347, 0.5716, 0.0910, 0.0910],
    0.80: [0.1626, 0.3288, -0.3915, 0.5616, 0.0925, 0.0925],
    0.85: [0.1083, 0.3149, -0.3523, 0.5518, 0.0939, 0.0939],
    0.90: [0.0609, 0.3018, -0.3168, 0.5421, 0.0954, 0.0954],
    0.95: [0.0193, 0.2895, -0.2845, 0.5327, 0.0970, 0.0970],
    1.00: [-0.0172, 0.2779, -0.2550, 0.5235, 0.0986, 0.0986],
    1.05: [-0.0493, 0.2669, -0.2282, 0.5146, 0.1002, 0.1002],
    1.10: [-0.0778, 0.2565, -0.2036, 0.5059, 0.1018, 0.1018],
    1.15: [-0.1029, 0.2467, -0.1810, 0.4974, 0.1034, 0.1034],
    1.20: [-0.1253, 0.2374, -0.1603, 0.4892, 0.1050, 0.1050],
    1.25: [-0.1452, 0.2286, -0.1413, 0.4812, 0.1067, 0.1067],
    1.30: [-0.1629, 0.2203, -0.1238, 0.4735, 0.1083, 0.1083],
    1.35: [-0.1786, 0.2123, -0.1077, 0.4660, 0.1100, 0.1100],
    1.40: [-0.1927, 0.2048, -0.0929, 0.4588, 0.1116, 0.1116],
    1.45: [-0.2053, 0.1976, -0.0792, 0.4518, 0.1133, 0.1133],
    1.50: [-0.2165, 0.1908, -0.0666, 0.4451, 0.1149, 0.1149]
}


def plot_energies(bond_lengths, actual, estimated):
    plt.figure()
    plt.plot(bond_lengths, actual, 'o', mfc='none', mec='red', label='Actual')
    plt.plot(bond_lengths, estimated, 'x', mec='black', label='Estimated')
    plt.title('Ground state energy of H₂ as a function of bond length')
    plt.xlabel('Bond length R (Angstrom)')
    plt.ylabel('Ground state energy (Hartree)')
    plt.legend()
    plt.show()


def get_most_probable_phase(phase_qubits: QUFixed):
    """Get the most probable phase from a qubit register."""
    most_probable_phase_index = np.argmax(
        [phase_qubits.peek_read_probability(i) for i in range(1 << phase_qubits.radix)]
    )
    return most_probable_phase_index / (1 << phase_qubits.radix)


####################################################################################################

def format_matrix(a) -> str:
    return '\n'.join(f"{elem}" for elem in a)


def check_unitary_matrix(
    n_qubits: int,
    quantum_op: callable,
    expected_matrix: list[list[complex]]
) -> None:
    qpu = QPU(num_qubits=n_qubits, filters=['>>buffer>>', '>>unitary>>'])
    x = Qubits(n_qubits, "x", qpu)
    # Explicitly apply an identity gate to each qubit
    # to make Workbench return a matrix of the right size even when the solution is empty.
    x.identity()

    # Apply the unitary
    quantum_op(x)

    # Get the actual matrix of the unitary
    ufilter = qpu.get_filter_by_name('>>unitary>>')
    actual_matrix = ufilter.get()

    for actual_row, expected_row in zip(actual_matrix, expected_matrix):
        assert actual_row == approx(expected_row), f"""Unitary implemented by your solution:
{format_matrix(actual_matrix)}
Expected matrix:
{format_matrix(expected_matrix)}
"""

####################################################################################################

@dataclass(frozen=True)
class Pauli:
    name: str
    matrix: np.array
    is_x: bool
    is_z: bool

pauli_i = Pauli("I", np.array([[1, 0], [0, 1]]), False, False)
pauli_x = Pauli("X", np.array([[0, 1], [1, 0]]), True, False)
pauli_y = Pauli("Y", np.array([[0, -1j], [1j, 0]]), True, True)
pauli_z = Pauli("Z", np.array([[1, 0], [0, -1]]), False, True)

####################################################################################################

@mark.parametrize("fun", [ref.single_qubit_ppr_1, ref.single_qubit_ppr_2] if ref_available else [])
def test_single_qubit_ppr(fun):
    global log_message
    for pauli in [pauli_x, pauli_y, pauli_z]:
        log_message = f"Testing Pauli {pauli.name}..."
        for theta in range(5):
            expected_matrix = expm(1j * theta * pauli.matrix)
            fun_args = partial(fun, theta=theta, is_x=pauli.is_x, is_z=pauli.is_z)
            check_unitary_matrix(1, fun_args, expected_matrix)


####################################################################################################

@mark.parametrize("fun", [ref.two_qubit_ppr] if ref_available else [])
def test_two_qubit_ppr(fun):
    global log_message
    for pauli0 in [pauli_i, pauli_x, pauli_y, pauli_z]:
        for pauli1 in [pauli_i, pauli_x, pauli_y, pauli_z]:
            if pauli0.name == "I" and pauli1.name == "I":
                continue
            log_message = f"Testing P0 = {pauli0.name}, P1 = {pauli1.name}..."
            tensor = np.kron(pauli1.matrix, pauli0.matrix)
            for theta in range(5):
                expected_matrix = expm(1j * theta * tensor)
                x_mask = int(pauli0.is_x) + (int(pauli1.is_x) << 1)
                z_mask = int(pauli0.is_z) + (int(pauli1.is_z) << 1)
                fun_args = partial(fun, theta=theta, x_mask=x_mask, z_mask=z_mask)
                check_unitary_matrix(2, fun_args, expected_matrix)


####################################################################################################

def masks_as_pauli(x_mask: int, z_mask: int, pos: int) -> Pauli:
    is_x = (x_mask & (1 << pos)) > 0
    is_z = (z_mask & (1 << pos)) > 0
    for pauli in [pauli_i, pauli_x, pauli_y, pauli_z]:
        if pauli.is_x == is_x and pauli.is_z == is_z:
            return pauli


def terms_as_matrix(t: float, terms: list[HamiltonianTerm]) -> list[list[complex]]:
    '''Convert two-qubit Hamiltonian terms to an expected matrix.'''
    expected_matrix = np.eye(4)
    for term in terms:
        p0 = masks_as_pauli(term.x_mask, term.z_mask, 0)
        p1 = masks_as_pauli(term.x_mask, term.z_mask, 1)
        tensor = np.kron(p1.matrix, p0.matrix)
        matrix = expm(-1j * t * term.c * tensor)
        # Do matrix multiplication in reverse order (first term to be applied is last in the product)
        expected_matrix = matrix @ expected_matrix
    return expected_matrix


@mark.parametrize("fun", [ref.trotter_step] if ref_available else [])
def test_trotter_step(fun):
    seed(42)
    for t in range(10):
        # Generate a random Hamiltonian
        m = randint(1, 4)
        terms = []
        for _ in range(m):
            term = HamiltonianTerm(random(), randint(1, 4), randint(1, 4))
            terms.append(term)

        expected_matrix = terms_as_matrix(t, terms)

        fun_args = partial(fun, t=t, terms=terms)
        check_unitary_matrix(2, fun_args, expected_matrix)


####################################################################################################

@mark.parametrize("fun", [ref.trotter_approximation] if ref_available else [])
def test_trotter_approximation(fun):
    seed(42)
    for t in range(10):
        # Generate a random Hamiltonian
        m = randint(1, 4)
        terms = []
        for _ in range(m):
            term = HamiltonianTerm(random(), randint(1, 4), randint(1, 4))
            terms.append(term)
        n = randint(2, 10)

        expected_step_matrix = terms_as_matrix(t / n, terms)
        expected_matrix = matrix_power(expected_step_matrix, n)

        fun_args = partial(fun, t=t, terms=terms, n=n)
        check_unitary_matrix(2, fun_args, expected_matrix)


####################################################################################################


@mark.parametrize("fun", [ref.single_qubit_pauli] if ref_available else [])
def test_single_qubit_pauli(fun):
    global log_message
    for pauli in [pauli_i, pauli_x, pauli_y, pauli_z]:
        log_message = f"Testing Pauli {pauli.name}..."
        expected_matrix = pauli.matrix
        fun_args = partial(fun, is_x=pauli.is_x, is_z=pauli.is_z)
        check_unitary_matrix(1, fun_args, expected_matrix)

        log_message = f"Testing controlled Pauli {pauli.name}..."
        expected_matrix = [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0] + pauli.matrix[0].tolist(),
            [0, 0] + pauli.matrix[1].tolist(),
        ]
        def fun_ctrl(reg: Qubits):
            fun(reg[:-1], is_x=pauli.is_x, is_z=pauli.is_z, ctrl=reg[-1])
        check_unitary_matrix(2, fun_ctrl, expected_matrix)


####################################################################################################

@mark.parametrize("fun", [ref.two_qubit_pauli] if ref_available else [])
def test_two_qubit_pauli(fun):
    global log_message
    for pauli0 in [pauli_i, pauli_x, pauli_y, pauli_z]:
        for pauli1 in [pauli_i, pauli_x, pauli_y, pauli_z]:
            log_message = f"Testing P0 = {pauli0.name}, P1 = {pauli1.name}..."
            tensor = np.kron(pauli1.matrix, pauli0.matrix)
            x_mask = int(pauli0.is_x) + (int(pauli1.is_x) << 1)
            z_mask = int(pauli0.is_z) + (int(pauli1.is_z) << 1)
            fun_args = partial(fun, x_mask=x_mask, z_mask=z_mask)
            check_unitary_matrix(2, fun_args, tensor)

            log_message = f"Testing controlled P0 = {pauli0.name}, P1 = {pauli1.name}..."
            expected_matrix = [
                [1, 0, 0, 0] + [0] * 4,
                [0, 1, 0, 0] + [0] * 4,
                [0, 0, 1, 0] + [0] * 4,
                [0, 0, 0, 1] + [0] * 4
            ]
            for ind in range(4):
                expected_matrix.append([0] * 4 + tensor[ind].tolist())

            def fun_ctrl(reg: Qubits):
                fun(reg[:-1], x_mask=x_mask, z_mask=z_mask, ctrl=reg[-1])
            check_unitary_matrix(3, fun_ctrl, expected_matrix)


####################################################################################################

@mark.parametrize("fun", [ref.select_two_qubit_paulis] if ref_available else [])
def test_select_two_qubit_paulis(fun):
    global log_message

    seed(42)
    for M, _ in product(range(1, 9), range(3)):
        # Generate random Pauli terms (m <= 8, cj = 0) and convert them to test matrices
        # Masks don't have to be unique, just valid masks for 2-qubit targets
        terms = [HamiltonianTerm(0, randint(0, 3), randint(0, 3)) for _ in range(M)]
        log_message = f"Testing {terms}"
        index_len = (M - 1).bit_length() if M > 1 else 1

        def apply_select(reg: Qubits):
            # index (index_len qubits) goes AFTER target (2 qubits), so it is most significant
            target = reg[:2]
            index = reg[2:]
            fun(index, target, terms)

        # Expected matrix is a 5-qubit identity matrix
        # with each 4x4 block applied on target for each term replaces one of the blocks on the main diagonal
        expected_matrix = np.eye(1 << (2 + index_len), dtype=complex)
        for ind in range(M):
            # Construct matrix for each term
            p0 = masks_as_pauli(terms[ind].x_mask, terms[ind].z_mask, 0)
            p1 = masks_as_pauli(terms[ind].x_mask, terms[ind].z_mask, 1)
            tensor = np.kron(p1.matrix, p0.matrix) # 4x4 block
            expected_matrix[ind * 4:ind * 4 + 4, ind * 4:ind * 4 + 4] = tensor

        check_unitary_matrix(2 + index_len, apply_select, expected_matrix)


####################################################################################################

@mark.parametrize("fun", [ref.select_signed_two_qubit_paulis] if ref_available else [])
def test_select_signed_two_qubit_paulis(fun):
    global log_message

    seed(42)
    for M, _ in product(range(1, 9), range(3)):
        # Generate random Pauli terms (m <= 8, cj in [-0.5, 0.5)) and convert them to test matrices
        # Masks don't have to be unique, just valid masks for 2-qubit targets
        terms = [HamiltonianTerm(random() - 0.5, randint(0, 3), randint(0, 3)) for _ in range(M)]
        log_message = f"Testing {terms}"
        index_len = (M - 1).bit_length() if M > 1 else 1
        print(terms)

        def apply_select(reg: Qubits):
            # index (index_len qubits) goes AFTER target (2 qubits), so it is most significant
            target = reg[:2]
            index = reg[2:]
            fun(index, target, terms)

        # Expected matrix is a 5-qubit identity matrix
        # with each 4x4 block applied on target for each term replaces one of the blocks on the main diagonal
        expected_matrix = np.eye(1 << (2 + index_len), dtype=complex)
        for ind in range(M):
            # Construct matrix for each term
            p0 = masks_as_pauli(terms[ind].x_mask, terms[ind].z_mask, 0)
            p1 = masks_as_pauli(terms[ind].x_mask, terms[ind].z_mask, 1)
            tensor = np.kron(p1.matrix, p0.matrix) # 4x4 block
            if terms[ind].c < 0:
                tensor *= -1
            expected_matrix[ind * 4:ind * 4 + 4, ind * 4:ind * 4 + 4] = tensor

        check_unitary_matrix(2 + index_len, apply_select, expected_matrix)
