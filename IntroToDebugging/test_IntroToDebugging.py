from collections.abc import Callable
from functools import partial
from itertools import product
from math import pi, sin, cos
import contextlib
import os
import numpy as np
from random import randint, seed, random
from psiqdk.workbench import QPU, Qubits
from psiqdk.workbench.filter_presets import BIT_DEFAULT
from pytest import mark, approx
from warnings import catch_warnings

try:
    from importnb import Notebook
    # Ignore warnings about invalid syntax when importing LaTeX cells
    with catch_warnings(action="ignore", category=SyntaxWarning):
        with Notebook():
            import Workbook_IntroToDebugging as ref
    ref_available = True
except ImportError:
    ref_available = False
    # Skip all tests in this file - pytest checks reference solutions and that won't work without these imports
    pytestmark = mark.skip("No importnb/reference file available")

log_message = ""

def problem(arg):
    try:
        # Build test name
        test_name = "test_" + arg.__name__.lower()
        # Find test function; if none found, raise an exception
        test_func = globals()[test_name]
    except KeyError:
        print(f"Test {test_name} not found")
    else:
        try:
            test_func(arg)
        except Exception as e:
            print("Incorrect")
            if log_message != "":
                print(log_message)
            print(str(e))
        else:
            print("Correct!")
    
    return arg


####################################################################################################

@mark.parametrize("fun", [ref.get_qubit_state] if ref_available else [])
def test_get_qubit_state(fun):
    global log_message
    seed(42)
    for n in range(1, 10):
        qpu = QPU(num_qubits=n)
        reg = Qubits(n, "reg", qpu)
        ind = randint(0, n - 1)
        log_message = f"Testing qubit {ind} of {n}"
        theta = random() * pi / 2
        expected_state = [cos(theta), sin(theta)]
        reg[ind].push_state(expected_state)
        actual_state = fun(reg[ind])
        assert actual_state == approx(expected_state), f"""Returned amplitudes: 
{actual_state}
Expected amplitudes:
{expected_state}
"""


####################################################################################################

def get_random_real_state(n_qubits: int) -> list[float]:
    random_array = np.random.random(1 << n_qubits)
    normalized = random_array / np.linalg.norm(random_array)
    return normalized.tolist()


@mark.parametrize("fun", [ref.get_basis_state_amplitude] if ref_available else [])
def test_get_basis_state_amplitude(fun):
    global log_message
    seed(42)
    for n in range(1, 10):
        qpu = QPU(num_qubits=n)
        reg = Qubits(n, "reg", qpu)
        amplitudes = get_random_real_state(n)
        qpu.push_state(amplitudes)
        ind = randint(0, (1 << n) - 1)
        log_message = f"Testing basis state {ind} of {n}-qubit register"
        expected_amp = amplitudes[ind]
        actual_amp = fun(reg, ind)
        assert actual_amp == approx(expected_amp), f"Incorrect amplitude: returned {actual_amp}, expected {expected_amp}"


####################################################################################################

@mark.parametrize("fun", [ref.get_most_probable_basis_state] if ref_available else [])
def test_get_most_probable_basis_state(fun):
    global log_message
    seed(42)
    for n in range(1, 10):
        qpu = QPU(num_qubits=n)
        reg = Qubits(n, "reg", qpu)
        amplitudes = get_random_real_state(n)
        qpu.push_state(amplitudes)
        log_message = f"Testing {n}-qubit register with state vector\n{amplitudes}"
        expected_ind = np.argmax(amplitudes)
        actual_ind = fun(reg)
        assert actual_ind == approx(expected_ind), f"Incorrect index: returned {actual_ind}, expected {expected_ind}"


####################################################################################################

def format_matrix(a) -> str:
    return '\n'.join(f"{elem}" for elem in a)


def increment(reg: Qubits, addend: int) -> None:
    """Test function that increments a quantum register by a classical constant."""
    reg += addend


@mark.parametrize("fun", [ref.get_unitary_matrix] if ref_available else [])
def test_get_unitary_matrix(fun):
    global log_message
    for n, addend in product(range(1, 5), range(1, 5)):
        # Use increment Qubrick as the test Qubrick, for simplicity
        log_message = f"Testing {n}-qubit Qubrick"
        dim = 1 << n
        expected_matrix = [[0] * dim for _ in range(dim)]
        for ind in range(dim):
            expected_matrix[(ind + addend) % dim][ind] = 1

        increment_addend = partial(increment, addend=addend)
        actual_matrix = fun(increment_addend, n)
        assert len(actual_matrix) == dim, f"The matrix you returned had length {len(actual_matrix)}, expected {dim}"
        for actual_row, expected_row in zip(actual_matrix, expected_matrix):
            assert actual_row == approx(expected_row), f"""Unitary implemented by your solution:
{format_matrix(actual_matrix)}
Expected matrix:
{format_matrix(expected_matrix)}
"""


####################################################################################################

@mark.parametrize("fun", [ref.get_first_qubit_state] if ref_available else [])
def test_get_first_qubit_state(fun):
    global log_message
    seed(42)
    for n in range(1, 5):
        log_message = f"Testing {n}-qubit register"
        qpu = QPU(num_qubits=2 * n)
        _ = Qubits(n, "unused", qpu)  # Unused register entangled with the main one
        reg = Qubits(n, "reg", qpu)
        # Set the entire QPU to a random (likely entangled) state
        qpu.set_random()

        # Set the first qubit of reg to a random state, unentangling it from others
        theta = random() * pi / 2
        expected_state = [cos(theta), sin(theta)]
        reg[0].push_state(expected_state)
        
        actual_state = fun(reg)
        assert actual_state == approx(expected_state), f"""Returned amplitudes: 
{actual_state}
Expected amplitudes:
{expected_state}
"""


####################################################################################################

@mark.parametrize("fun", [ref.get_basis_states_above_threshold] if ref_available else [])
def test_get_basis_states_above_threshold(fun):
    global log_message

    test_cases = [
        (1, [0, 1]),
        (1, [1, 1]),
        (2, [1, 0, 1, 0]),
        (2, [1] * 4),
        (3, [1] * 8),
        (3, [0, 1] * 4),
        (4, [0] * 2 + [1] * 10 + [0] * 4),
        (4, [1] * 16),           # All below 0.1 after normalization
    ]
    seed(42)
    for ind in range(15):
        if ind < len(test_cases):
            n, amps = test_cases[ind]
            # Normalize amplitudes in hardcoded test cases
            norm = np.linalg.norm(amps)
            amps = [float(a / norm) for a in amps]
        else:
            n = randint(3, 6)
            amps = get_random_real_state(n)
        log_message = f"Testing {n=} qubits in the state={amps}"
        qpu = QPU(num_qubits=n)
        reg = Qubits(n, "reg", qpu)
        qpu.push_state(amps)

        basis_states = fun(reg)

        if not type(basis_states) is set:
            raise TypeError(f"Your solution returned {basis_states}, expected set")

        for state in range(1 << n):
            prob = qpu.peek_read_probability(state)
            # Check that all returned states have probability > 0.1...
            if prob < 0.1 and state in basis_states:
                raise ValueError(f"State {state} in the list and has probability {prob:.4} < 0.1")
            # ...and that none of states with probability > 0.1 were missed
            if prob >= 0.1 and state not in basis_states:
                raise ValueError(f"State {state} not in the list and has probability {prob:.4} >= 0.1")


####################################################################################################

def apply_phases(reg: Qubits, angles: list[int]) -> None:
    """Test function that applies phases to individual basis states of a quantum register."""
    for basis_state, angle in enumerate(angles):
        # angles can have more angles than basis states, ignore the extra elements
        if basis_state >= (1 << len(reg)):
            break
        (reg == basis_state).reflect(theta=angle)


@mark.parametrize("fun", [ref.is_unitary_matrix_diagonal] if ref_available else [])
def test_is_unitary_matrix_diagonal(fun):
    global log_message
    log_message = ""

    test_cases = [(False, "increment", partial(increment, addend=addend)) for addend in range(1, 5)] + \
                 [(False, "all H gates", lambda reg: reg.had()),
                  (True, "identity", lambda reg: None),
                  (True, "all Z gates", lambda reg: reg.z()),
                  (True, "all S gates", lambda reg: reg.s()),
                  (True, "phase gates", partial(apply_phases, angles=[randint(0, 180) for _ in range(1 << 5)]))]

    for expected, name, unitary in test_cases:
        actual = fun(unitary)
        assert actual == expected, f"Incorrect result for function '{name}': expected {expected}, got {actual}"


####################################################################################################

@mark.parametrize("fun", [ref.is_unitary_matrix_permutation] if ref_available else [])
def test_is_unitary_matrix_permutation(fun):
    global log_message
    log_message = ""

    test_cases = [(True, "increment", partial(increment, addend=addend)) for addend in range(1, 5)] + \
                 [(True, "identity", lambda reg: None),
                  (True, "all X gates", lambda reg: reg.x()),
                  (False, "all H gates", lambda reg: reg.had()),
                  (False, "all Z gates", lambda reg: reg.z()),
                  (False, "all S gates", lambda reg: reg.s()),
                  (False, "phase gates", partial(apply_phases, angles=[randint(0, 180) for _ in range(1 << 5)]))]

    for expected, name, unitary in test_cases:
        actual = fun(unitary)
        assert actual == expected, f"Incorrect result for function '{name}': expected {expected}, got {actual}"


####################################################################################################

@mark.parametrize("fun", [ref.is_controlled_correct] if ref_available else [])
def test_is_controlled_correct(fun):
    global log_message
    log_message = ""

    test_cases = [
        (True, "identity", 2, lambda reg, ctrl: None),
        (True, "CX gates", 2, lambda reg, ctrl: reg.x(cond=ctrl)),
        (True, "CH gates", 2, lambda reg, ctrl: reg.had(cond=ctrl)),
        (False, "X gates on target", 2, lambda reg, ctrl: reg.x()),
        (False, "X gates on target + control", 2, lambda reg, ctrl: (reg | ctrl).x()),
        (False, "X gates on ctrl", 2, lambda reg, ctrl: ctrl.x() if ctrl is not None else None),
    ]

    for expected, name, n, unitary in test_cases:
        actual = fun(unitary, n)
        assert actual == expected, f"Incorrect result for function '{name}' for {n=}: expected {expected}, got {actual}"


####################################################################################################

@mark.parametrize("fun", [ref.prepare_single_qubit_state_1, 
                          ref.prepare_single_qubit_state_2, 
                          ref.prepare_single_qubit_state_3] if ref_available else [])
def test_prepare_single_qubit_state(fun):
    global log_message
    log_message = ""

    expected_vector = [1 / 2, np.sqrt(3) / 2]
    qpu = QPU(num_qubits=1)
    reg = Qubits(1, 'reg', qpu)
    fun(reg)
    actual_vector = qpu.pull_state()
    # Do not produce a useful error message - the learner has to debug this one themselves
    assert actual_vector == approx(expected_vector)


####################################################################################################

@mark.parametrize("fun", [ref.prepare_parameterized_single_qubit_state] if ref_available else [])
def test_prepare_parameterized_single_qubit_state(fun):
    global log_message
    log_message = ""

    for a, b in [
        [1, 0],
        [0, 1],
        [-1, 0],
        [0, -1],
        [0.6, 0.8],
        [0.6, -0.8],
        [-0.6, 0.8],
        [-0.6, -0.8]
    ]:
        expected_vector = [a, b]
        qpu = QPU(num_qubits=1)
        reg = Qubits(1, 'reg', qpu)
        fun(reg, a, b)
        actual_vector = qpu.pull_state()
        # Do not produce a useful error message - the learner has to debug this one themselves
        assert actual_vector == approx(expected_vector)
        

####################################################################################################

@mark.parametrize("fun", [ref.prepare_ghz_state] if ref_available else [])
def test_prepare_ghz_state(fun):
    global log_message
    log_message = ""

    # Test that the function prepares the right GHZ state no matter what starting state of the input qubits
    for n in range(2, 6):
        expected_vector = [1 / np.sqrt(2)] + [0] * (2 ** n - 2) + [1 / np.sqrt(2)]
        qpu = QPU(num_qubits=n)
        reg = Qubits(n, 'reg', qpu)
        # Initialize input register to a random state (unlike in state prep GHZ tasks)
        qpu.set_random()
        # We don't want the learner to get information from what the testing harness runs, only from their own debugging!
        with open(os.devnull, "w", encoding="utf-8") as devnull:
            with contextlib.redirect_stdout(devnull):
                fun(reg)
        actual_vector = qpu.pull_state()
        # Do not produce a useful error message - the learner has to debug this one themselves
        assert actual_vector == approx(expected_vector)


####################################################################################################

@mark.parametrize("fun", [ref.multiply_by_minus_one] if ref_available else [])
def test_multiply_by_minus_one(fun):
    global log_message
    log_message = ""

    for n_target, n_ctrl in product(range(1, 3), range(0, 3)):
        qpu = QPU(num_qubits=n_target + n_ctrl, filters=['>>buffer>>', '>>unitary>>'])
        target = Qubits(n_target, "target", qpu)
        ctrl = Qubits(n_ctrl, "ctrl", qpu)
        # Explicitly apply an identity gate to each qubit
        # to make Workbench return a matrix of the right size even when the solution is empty.
        (target | ctrl).identity()

        fun(target, ctrl if n_ctrl > 0 else None)

        # Get the actual matrix of the unitary
        ufilter = qpu.get_filter_by_name('>>unitary>>')
        actual_matrix = ufilter.get()

        # Construct the expected matrix
        dim = 1 << (n_target + n_ctrl)
        expected_matrix = np.eye(dim)
        # ctrl is most significant bits, so the last (2 ^ n_target) diagonal elements are supposed to be -1
        for ind in range(1 << n_target):
            expected_matrix[dim - 1 - ind][dim - 1 - ind] = -1

        # Do not produce a useful error message - the learner has to debug this one themselves
        for actual_row, expected_row in zip(actual_matrix, expected_matrix):
            assert actual_row == approx(expected_row)        


####################################################################################################

def check_distinguish_states(
    state_amps: list[list[float]],  # Amplitudes of each state
    fun: Callable                   # Callable that is being tested
):
    n_shots = 100
    for expected_result in range(2):
        counts = {}
        for _ in range(n_shots):
            qpu = QPU(num_qubits=2)
            reg = Qubits(2, 'reg', qpu)

            reg.push_state(state_amps[expected_result])
            actual_result = fun(reg)

            if actual_result in counts:
                counts[actual_result] += 1
            else:
                counts[actual_result] = 1
        assert len(counts) == 1 and expected_result in counts


@mark.parametrize("fun", [ref.measure_bell_states] if ref_available else [])
def test_measure_bell_states(fun):
    global log_message
    log_message = ""

    amps = [[1., 0., 0., 1.],
            [1., 0., 0., -1.],
            [0., 1., 1., 0.],
            [0., -1., 1., 0.]]
    check_distinguish_states(amps, fun)


####################################################################################################

@mark.parametrize("fun", [ref.increment] if ref_available else [])
def test_increment(fun):
    global log_message
    log_message = ""

    for n in range(1, 5):
        # Run solution on a QPU and fetch the list of gate instructions produced for later replay.
        qpu = QPU(num_qubits=n, filters=BIT_DEFAULT)
        a = Qubits(n, "a", qpu)
        fun(a)

        # The first two instructions
        # are going to be reset and qubit allocation - skip them
        instructions = qpu.get_instructions(format='cpp')[2:]

        # Now, run the actual test
        qpu = QPU(filters=BIT_DEFAULT)
        bit_sim = qpu.get_filter_by_name('>>bit-sim>>')
        qpu.enable_qubit_allocation_debugging()

        for input in range(1 << n):
            # Reset QPU and allocate the registers of the required type
            qpu.reset(n)
            a = Qubits(n, "a", qpu)
            a.write(input)

            # Flush the whole QPU before adding instructions to a specific filter
            qpu.flush()

            # Run the reversible computation as instructions replay
            bit_sim._put_native(instructions)

            # Evaluate classical function on the classical input
            res_expected = (input + 1) % (1 << n)

            # Compare the results of classical and quantum computations
            res_a = a.read()

            # Do not produce a useful error message - the learner has to debug this one themselves
            assert res_a == res_expected

