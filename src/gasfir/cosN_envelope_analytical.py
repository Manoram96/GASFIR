import numpy as np
import numpy.typing as npt
from numba import njit
from scipy.integrate import cumulative_simpson


@njit(fastmath=True, cache=True)
def cosN_int_A(
    tt: npt.NDArray[np.float64],
    A0: float,
    w0: float,
    tau: float,
    cep: float,
    N: int = 8,
) -> npt.NDArray[np.float64]:
    match N:
        case 8:
            func = cos8_int_A
        case _:
            raise ValueError("N must be 8")
    result = func(tt, A0, w0, tau, cep)
    fin = func(tau, A0, w0, tau, cep)
    for i in range(tt.size):
        if tt[i] >= tau:
            result[i] = fin
        elif tt[i] < -tau:
            result[i] = 0.0
    return result


@njit(fastmath=True, cache=True)
def cosN_int_A2(
    tt: npt.NDArray[np.float64],
    A0: float,
    w0: float,
    tau: float,
    cep: float,
    N: int = 8,
) -> npt.NDArray[np.float64]:
    result = np.zeros_like(tt, dtype=np.float64)
    match N:
        case 8:
            func = cos8_int_A2
        case _:
            raise ValueError("N must be 8")
    result = func(tt, A0, w0, tau, cep)
    fin = func(tau, A0, w0, tau, cep)[0]
    for i in range(tt.size):
        if tt[i] >= tau:
            result[i] = fin
        elif tt[i] < -tau:
            result[i] = 0
    return result


@njit(fastmath=True, cache=True)
def cosN_int_E2(
    tt: npt.NDArray[np.float64],
    A0: float,
    w0: float,
    tau: float,
    cep: float,
    N: int = 8,
) -> npt.NDArray[np.float64]:
    result = np.zeros_like(tt, dtype=np.float64)
    match N:
        case 8:
            func = cos8_int_E2
        case _:
            raise ValueError("N must be  8")
    result = func(tt, A0, w0, tau, cep)
    fin = func(tau, A0, w0, tau, cep)[0]
    for i in range(tt.size):
        if tt[i] >= tau:
            result[i] = fin
        elif tt[i] < -tau:
            result[i] = 0
    return result


#### specific analytical integrals for cosN envelope pulses ####
### cos8 ###


@njit(fastmath=True, cache=True)
def cos8_int_A(
    t: float | npt.NDArray[np.float64], A0: float, w0: float, tau: float, cep: float
):
    "calculate the cumulative integral of A(t) for the cos8 envelope"
    x = w0 * t - cep
    theta = w0 * tau
    theta2 = theta**2
    result = (
        A0
        * (
            (-20160 * np.pi**8 * np.cos(cep + theta))
            / (
                576 * np.pi**8 * w0
                + theta2
                * (
                    -820 * np.pi**6 * w0
                    + theta2
                    * (
                        273 * np.pi**4 * w0
                        + theta2 * (-30 * np.pi**2 * w0 + theta2 * w0)
                    )
                )
            )
            + np.cos(x)
            * (
                35 / w0
                + theta
                * tau
                * (
                    (-56 * np.cos((np.pi * t) / tau)) / (np.pi**2 - theta2)
                    + (28 * np.cos((2 * np.pi * t) / tau)) / (-4 * np.pi**2 + theta2)
                    + (8 * np.cos((3 * np.pi * t) / tau)) / (-9 * np.pi**2 + theta2)
                    + np.cos((4 * np.pi * t) / tau) / (-16 * np.pi**2 + theta2)
                )
            )
            - 4
            * np.pi
            * tau
            * np.sin(x)
            * (
                (14 * np.sin((np.pi * t) / tau)) / (np.pi**2 - theta2)
                + (14 * np.sin((2 * np.pi * t) / tau)) / (4 * np.pi**2 - theta2)
                + (6 * np.sin((3 * np.pi * t) / tau)) / (9 * np.pi**2 - theta2)
                + np.sin((4 * np.pi * t) / tau) / (16 * np.pi**2 - theta2)
            )
        )
    ) / 128.0
    return result


@njit(fastmath=True, cache=True)
def cos8_int_A2(
    t: float | npt.NDArray[np.float64], A0: float, w0: float, tau: float, cep: float
) -> float | npt.NDArray[np.float64]:
    """Calculate the cumulative integral of A^2(t) for the cos8 envelope.

    Optimized version for Numba compilation.

    Args:
        t: Time point(s)
        A0: Peak vector potential amplitude
        w0: Central frequency
        tau: Pulse duration
        cep: Carrier-envelope phase

    Returns:
        Integrated value of A^2
    """
    t = np.asarray(t)
    x = w0 * t - cep
    theta = w0 * tau
    thetaOverPi = theta / np.pi

    # Pre-calculate common terms
    denominator = (
        (-4 + thetaOverPi)
        * (-3 + thetaOverPi)
        * (-2 + thetaOverPi)
        * (-1 + thetaOverPi)
        * (1 + thetaOverPi)
        * (2 + thetaOverPi)
        * (3 + thetaOverPi)
        * (4 + thetaOverPi)
        * (-7 + 2 * thetaOverPi)
        * (-5 + 2 * thetaOverPi)
        * (-3 + 2 * thetaOverPi)
        * (-1 + 2 * thetaOverPi)
        * (1 + 2 * thetaOverPi)
        * (3 + 2 * thetaOverPi)
        * (5 + 2 * thetaOverPi)
        * (7 + 2 * thetaOverPi)
        * w0
    )
    c = np.zeros((18, t.size))
    c[0, :] = (
        -638512875 * (-2 * (cep + x) + np.sin(2 * (cep + theta)) + np.sin(2 * x))
    ) / 2048.0
    c[1, :] = (
        14175
        * (
            720720 * np.pi
            + 7 * np.sin(2 * x - (8 * np.pi * t) / tau)
            + 128 * np.sin(2 * x - (7 * np.pi * t) / tau)
            + 1120 * np.sin(2 * x - (6 * np.pi * t) / tau)
            + 6272 * np.sin(2 * x - (5 * np.pi * t) / tau)
            + 25480 * np.sin(2 * x - (4 * np.pi * t) / tau)
            + 81536 * np.sin(2 * x - (3 * np.pi * t) / tau)
            + 224224 * np.sin(2 * x - (2 * np.pi * t) / tau)
            + 640640 * np.sin(2 * x - (np.pi * t) / tau)
            - 224224 * np.sin(2 * (x + (np.pi * t) / tau))
            - 640640 * np.sin(2 * x + (np.pi * t) / tau)
            - 81536 * np.sin(2 * x + (3 * np.pi * t) / tau)
            - 25480 * np.sin(2 * x + (4 * np.pi * t) / tau)
            - 6272 * np.sin(2 * x + (5 * np.pi * t) / tau)
            - 1120 * np.sin(2 * x + (6 * np.pi * t) / tau)
            - 128 * np.sin(2 * x + (7 * np.pi * t) / tau)
            - 7 * np.sin(2 * x + (8 * np.pi * t) / tau)
            + 1281280 * np.sin((np.pi * t) / tau)
            + 448448 * np.sin((2 * np.pi * t) / tau)
            + 163072 * np.sin((3 * np.pi * t) / tau)
            + 50960 * np.sin((4 * np.pi * t) / tau)
            + 12544 * np.sin((5 * np.pi * t) / tau)
            + 2240 * np.sin((6 * np.pi * t) / tau)
            + 256 * np.sin((7 * np.pi * t) / tau)
            + 14 * np.sin((8 * np.pi * t) / tau)
        )
    ) / (16384.0 * np.pi)
    c[2, :] = (
        135
        * (
            -1849417284 * t * w0
            + 924708642 * np.sin(2 * x)
            + 735 * np.sin(2 * x - (8 * np.pi * t) / tau)
            + 15360 * np.sin(2 * x - (7 * np.pi * t) / tau)
            + 156800 * np.sin(2 * x - (6 * np.pi * t) / tau)
            + 1053696 * np.sin(2 * x - (5 * np.pi * t) / tau)
            + 5350800 * np.sin(2 * x - (4 * np.pi * t) / tau)
            + 22830080 * np.sin(2 * x - (3 * np.pi * t) / tau)
            + 94174080 * np.sin(2 * x - (2 * np.pi * t) / tau)
            + 538137600 * np.sin(2 * x - (np.pi * t) / tau)
            + 94174080 * np.sin(2 * (x + (np.pi * t) / tau))
            + 538137600 * np.sin(2 * x + (np.pi * t) / tau)
            + 22830080 * np.sin(2 * x + (3 * np.pi * t) / tau)
            + 5350800 * np.sin(2 * x + (4 * np.pi * t) / tau)
            + 1053696 * np.sin(2 * x + (5 * np.pi * t) / tau)
            + 156800 * np.sin(2 * x + (6 * np.pi * t) / tau)
            + 15360 * np.sin(2 * x + (7 * np.pi * t) / tau)
            + 735 * np.sin(2 * x + (8 * np.pi * t) / tau)
        )
    ) / (65536.0 * np.pi**2)
    c[3, :] = (
        -9
        * (
            388377629640 * np.pi
            + 3733534 * np.sin(2 * x - (8 * np.pi * t) / tau)
            + 68054336 * np.sin(2 * x - (7 * np.pi * t) / tau)
            + 592563440 * np.sin(2 * x - (6 * np.pi * t) / tau)
            + 3291310400 * np.sin(2 * x - (5 * np.pi * t) / tau)
            + 13168688260 * np.sin(2 * x - (4 * np.pi * t) / tau)
            + 40741460032 * np.sin(2 * x - (3 * np.pi * t) / tau)
            + 101052039088 * np.sin(2 * x - (2 * np.pi * t) / tau)
            + 119206767680 * np.sin(2 * x - (np.pi * t) / tau)
            - 101052039088 * np.sin(2 * (x + (np.pi * t) / tau))
            - 119206767680 * np.sin(2 * x + (np.pi * t) / tau)
            - 40741460032 * np.sin(2 * x + (3 * np.pi * t) / tau)
            - 13168688260 * np.sin(2 * x + (4 * np.pi * t) / tau)
            - 3291310400 * np.sin(2 * x + (5 * np.pi * t) / tau)
            - 592563440 * np.sin(2 * x + (6 * np.pi * t) / tau)
            - 68054336 * np.sin(2 * x + (7 * np.pi * t) / tau)
            - 3733534 * np.sin(2 * x + (8 * np.pi * t) / tau)
            + 690449119360 * np.sin((np.pi * t) / tau)
            + 241657191776 * np.sin((2 * np.pi * t) / tau)
            + 87875342464 * np.sin((3 * np.pi * t) / tau)
            + 27461044520 * np.sin((4 * np.pi * t) / tau)
            + 6759641728 * np.sin((5 * np.pi * t) / tau)
            + 1207078880 * np.sin((6 * np.pi * t) / tau)
            + 137951872 * np.sin((7 * np.pi * t) / tau)
            + 7544243 * np.sin((8 * np.pi * t) / tau)
        )
    ) / (917504.0 * np.pi**3)
    c[4, :] = (
        -3
        * (
            -545402191620 * t * w0
            + 272701095810 * np.sin(2 * x)
            + 800043 * np.sin(2 * x - (8 * np.pi * t) / tau)
            + 16666368 * np.sin(2 * x - (7 * np.pi * t) / tau)
            + 169303840 * np.sin(2 * x - (6 * np.pi * t) / tau)
            + 1128449280 * np.sin(2 * x - (5 * np.pi * t) / tau)
            + 5643723540 * np.sin(2 * x - (4 * np.pi * t) / tau)
            + 23280834304 * np.sin(2 * x - (3 * np.pi * t) / tau)
            + 86616033504 * np.sin(2 * x - (2 * np.pi * t) / tau)
            + 204354458880 * np.sin(2 * x - (np.pi * t) / tau)
            + 86616033504 * np.sin(2 * (x + (np.pi * t) / tau))
            + 204354458880 * np.sin(2 * x + (np.pi * t) / tau)
            + 23280834304 * np.sin(2 * x + (3 * np.pi * t) / tau)
            + 5643723540 * np.sin(2 * x + (4 * np.pi * t) / tau)
            + 1128449280 * np.sin(2 * x + (5 * np.pi * t) / tau)
            + 169303840 * np.sin(2 * x + (6 * np.pi * t) / tau)
            + 16666368 * np.sin(2 * x + (7 * np.pi * t) / tau)
            + 800043 * np.sin(2 * x + (8 * np.pi * t) / tau)
        )
    ) / (262144.0 * np.pi**4)
    c[5, :] = (
        22906892048040 * np.pi
        + 214082960 * np.sin(2 * x - (8 * np.pi * t) / tau)
        + 3868271680 * np.sin(2 * x - (7 * np.pi * t) / tau)
        + 33227092080 * np.sin(2 * x - (6 * np.pi * t) / tau)
        + 180387188800 * np.sin(2 * x - (5 * np.pi * t) / tau)
        + 691321423520 * np.sin(2 * x - (4 * np.pi * t) / tau)
        + 1939623416640 * np.sin(2 * x - (3 * np.pi * t) / tau)
        + 3488715230000 * np.sin(2 * x - (2 * np.pi * t) / tau)
        + 3195907274560 * np.sin(2 * x - (np.pi * t) / tau)
        - 3488715230000 * np.sin(2 * (x + (np.pi * t) / tau))
        - 3195907274560 * np.sin(2 * x + (np.pi * t) / tau)
        - 1939623416640 * np.sin(2 * x + (3 * np.pi * t) / tau)
        - 691321423520 * np.sin(2 * x + (4 * np.pi * t) / tau)
        - 180387188800 * np.sin(2 * x + (5 * np.pi * t) / tau)
        - 33227092080 * np.sin(2 * x + (6 * np.pi * t) / tau)
        - 3868271680 * np.sin(2 * x + (7 * np.pi * t) / tau)
        - 214082960 * np.sin(2 * x + (8 * np.pi * t) / tau)
        + 40723363640960 * np.sin((np.pi * t) / tau)
        + 14253177274336 * np.sin((2 * np.pi * t) / tau)
        + 5182973554304 * np.sin((3 * np.pi * t) / tau)
        + 1619679235720 * np.sin((4 * np.pi * t) / tau)
        + 398690273408 * np.sin((5 * np.pi * t) / tau)
        + 71194691680 * np.sin((6 * np.pi * t) / tau)
        + 8136536192 * np.sin((7 * np.pi * t) / tau)
        + 444966823 * np.sin((8 * np.pi * t) / tau)
    ) / (3.670016e6 * np.pi**5)
    c[6, :] = (
        455
        * (
            -1228462092 * t * w0
            + 614231046 * np.sin(2 * x)
            + 4201 * np.sin(2 * x - (8 * np.pi * t) / tau)
            + 86752 * np.sin(2 * x - (7 * np.pi * t) / tau)
            + 869364 * np.sin(2 * x - (6 * np.pi * t) / tau)
            + 5663648 * np.sin(2 * x - (5 * np.pi * t) / tau)
            + 27131924 * np.sin(2 * x - (4 * np.pi * t) / tau)
            + 101497824 * np.sin(2 * x - (3 * np.pi * t) / tau)
            + 273839500 * np.sin(2 * x - (2 * np.pi * t) / tau)
            + 501712288 * np.sin(2 * x - (np.pi * t) / tau)
            + 273839500 * np.sin(2 * (x + (np.pi * t) / tau))
            + 501712288 * np.sin(2 * x + (np.pi * t) / tau)
            + 101497824 * np.sin(2 * x + (3 * np.pi * t) / tau)
            + 27131924 * np.sin(2 * x + (4 * np.pi * t) / tau)
            + 5663648 * np.sin(2 * x + (5 * np.pi * t) / tau)
            + 869364 * np.sin(2 * x + (6 * np.pi * t) / tau)
            + 86752 * np.sin(2 * x + (7 * np.pi * t) / tau)
            + 4201 * np.sin(2 * x + (8 * np.pi * t) / tau)
        )
    ) / (131072.0 * np.pi**6)
    c[7, :] = (
        -13
        * (
            85992346440 * np.pi
            + 761684 * np.sin(2 * x - (8 * np.pi * t) / tau)
            + 13537216 * np.sin(2 * x - (7 * np.pi * t) / tau)
            + 113347080 * np.sin(2 * x - (6 * np.pi * t) / tau)
            + 589758400 * np.sin(2 * x - (5 * np.pi * t) / tau)
            + 2090516120 * np.sin(2 * x - (4 * np.pi * t) / tau)
            + 4991861952 * np.sin(2 * x - (3 * np.pi * t) / tau)
            + 7584409448 * np.sin(2 * x - (2 * np.pi * t) / tau)
            + 6197920960 * np.sin(2 * x - (np.pi * t) / tau)
            - 7584409448 * np.sin(2 * (x + (np.pi * t) / tau))
            - 6197920960 * np.sin(2 * x + (np.pi * t) / tau)
            - 4991861952 * np.sin(2 * x + (3 * np.pi * t) / tau)
            - 2090516120 * np.sin(2 * x + (4 * np.pi * t) / tau)
            - 589758400 * np.sin(2 * x + (5 * np.pi * t) / tau)
            - 113347080 * np.sin(2 * x + (6 * np.pi * t) / tau)
            - 13537216 * np.sin(2 * x + (7 * np.pi * t) / tau)
            - 761684 * np.sin(2 * x + (8 * np.pi * t) / tau)
            + 152875282560 * np.sin((np.pi * t) / tau)
            + 53506348896 * np.sin((2 * np.pi * t) / tau)
            + 19456854144 * np.sin((3 * np.pi * t) / tau)
            + 6080266920 * np.sin((4 * np.pi * t) / tau)
            + 1496681088 * np.sin((5 * np.pi * t) / tau)
            + 267264480 * np.sin((6 * np.pi * t) / tau)
            + 30544512 * np.sin((7 * np.pi * t) / tau)
            + 1670403 * np.sin((8 * np.pi * t) / tau)
        )
    ) / (262144.0 * np.pi**7)
    c[8, :] = (
        -143
        * (
            -2653047540 * t * w0
            + 1326523770 * np.sin(2 * x)
            + 17311 * np.sin(2 * x - (8 * np.pi * t) / tau)
            + 351616 * np.sin(2 * x - (7 * np.pi * t) / tau)
            + 3434760 * np.sin(2 * x - (6 * np.pi * t) / tau)
            + 21445760 * np.sin(2 * x - (5 * np.pi * t) / tau)
            + 95023460 * np.sin(2 * x - (4 * np.pi * t) / tau)
            + 302537088 * np.sin(2 * x - (3 * np.pi * t) / tau)
            + 689491768 * np.sin(2 * x - (2 * np.pi * t) / tau)
            + 1126894720 * np.sin(2 * x - (np.pi * t) / tau)
            + 689491768 * np.sin(2 * (x + (np.pi * t) / tau))
            + 1126894720 * np.sin(2 * x + (np.pi * t) / tau)
            + 302537088 * np.sin(2 * x + (3 * np.pi * t) / tau)
            + 95023460 * np.sin(2 * x + (4 * np.pi * t) / tau)
            + 21445760 * np.sin(2 * x + (5 * np.pi * t) / tau)
            + 3434760 * np.sin(2 * x + (6 * np.pi * t) / tau)
            + 351616 * np.sin(2 * x + (7 * np.pi * t) / tau)
            + 17311 * np.sin(2 * x + (8 * np.pi * t) / tau)
        )
    ) / (262144.0 * np.pi**8)
    c[9, :] = (
        143
        * (
            37142665560 * np.pi
            + 300160 * np.sin(2 * x - (8 * np.pi * t) / tau)
            + 5190080 * np.sin(2 * x - (7 * np.pi * t) / tau)
            + 41690880 * np.sin(2 * x - (6 * np.pi * t) / tau)
            + 203134400 * np.sin(2 * x - (5 * np.pi * t) / tau)
            + 647960320 * np.sin(2 * x - (4 * np.pi * t) / tau)
            + 1378319040 * np.sin(2 * x - (3 * np.pi * t) / tau)
            + 1902611200 * np.sin(2 * x - (2 * np.pi * t) / tau)
            + 1462650560 * np.sin(2 * x - (np.pi * t) / tau)
            - 1902611200 * np.sin(2 * (x + (np.pi * t) / tau))
            - 1462650560 * np.sin(2 * x + (np.pi * t) / tau)
            - 1378319040 * np.sin(2 * x + (3 * np.pi * t) / tau)
            - 647960320 * np.sin(2 * x + (4 * np.pi * t) / tau)
            - 203134400 * np.sin(2 * x + (5 * np.pi * t) / tau)
            - 41690880 * np.sin(2 * x + (6 * np.pi * t) / tau)
            - 5190080 * np.sin(2 * x + (7 * np.pi * t) / tau)
            - 300160 * np.sin(2 * x + (8 * np.pi * t) / tau)
            + 66031405440 * np.sin((np.pi * t) / tau)
            + 23110991904 * np.sin((2 * np.pi * t) / tau)
            + 8403997056 * np.sin((3 * np.pi * t) / tau)
            + 2626249080 * np.sin((4 * np.pi * t) / tau)
            + 646461312 * np.sin((5 * np.pi * t) / tau)
            + 115439520 * np.sin((6 * np.pi * t) / tau)
            + 13193088 * np.sin((7 * np.pi * t) / tau)
            + 721497 * np.sin((8 * np.pi * t) / tau)
        )
    ) / (3.670016e6 * np.pi**9)
    c[10, :] = (
        715
        * (
            -6022692 * t * w0
            + 3011346 * np.sin(2 * x)
            + 67 * np.sin(2 * x - (8 * np.pi * t) / tau)
            + 1324 * np.sin(2 * x - (7 * np.pi * t) / tau)
            + 12408 * np.sin(2 * x - (6 * np.pi * t) / tau)
            + 72548 * np.sin(2 * x - (5 * np.pi * t) / tau)
            + 289268 * np.sin(2 * x - (4 * np.pi * t) / tau)
            + 820428 * np.sin(2 * x - (3 * np.pi * t) / tau)
            + 1698760 * np.sin(2 * x - (2 * np.pi * t) / tau)
            + 2611876 * np.sin(2 * x - (np.pi * t) / tau)
            + 1698760 * np.sin(2 * (x + (np.pi * t) / tau))
            + 2611876 * np.sin(2 * x + (np.pi * t) / tau)
            + 820428 * np.sin(2 * x + (3 * np.pi * t) / tau)
            + 289268 * np.sin(2 * x + (4 * np.pi * t) / tau)
            + 72548 * np.sin(2 * x + (5 * np.pi * t) / tau)
            + 12408 * np.sin(2 * x + (6 * np.pi * t) / tau)
            + 1324 * np.sin(2 * x + (7 * np.pi * t) / tau)
            + 67 * np.sin(2 * x + (8 * np.pi * t) / tau)
        )
    ) / (16384.0 * np.pi**10)
    c[11, :] = (
        -13
        * (
            4637472840 * np.pi
            + 32144 * np.sin(2 * x - (8 * np.pi * t) / tau)
            + 532336 * np.sin(2 * x - (7 * np.pi * t) / tau)
            + 4021920 * np.sin(2 * x - (6 * np.pi * t) / tau)
            + 18012400 * np.sin(2 * x - (5 * np.pi * t) / tau)
            + 52582880 * np.sin(2 * x - (4 * np.pi * t) / tau)
            + 103490352 * np.sin(2 * x - (3 * np.pi * t) / tau)
            + 134724128 * np.sin(2 * x - (2 * np.pi * t) / tau)
            + 99909040 * np.sin(2 * x - (np.pi * t) / tau)
            - 134724128 * np.sin(2 * (x + (np.pi * t) / tau))
            - 99909040 * np.sin(2 * x + (np.pi * t) / tau)
            - 103490352 * np.sin(2 * x + (3 * np.pi * t) / tau)
            - 52582880 * np.sin(2 * x + (4 * np.pi * t) / tau)
            - 18012400 * np.sin(2 * x + (5 * np.pi * t) / tau)
            - 4021920 * np.sin(2 * x + (6 * np.pi * t) / tau)
            - 532336 * np.sin(2 * x + (7 * np.pi * t) / tau)
            - 32144 * np.sin(2 * x + (8 * np.pi * t) / tau)
            + 8244396160 * np.sin((np.pi * t) / tau)
            + 2885538656 * np.sin((2 * np.pi * t) / tau)
            + 1049286784 * np.sin((3 * np.pi * t) / tau)
            + 327902120 * np.sin((4 * np.pi * t) / tau)
            + 80714368 * np.sin((5 * np.pi * t) / tau)
            + 14413280 * np.sin((6 * np.pi * t) / tau)
            + 1647232 * np.sin((7 * np.pi * t) / tau)
            + 90083 * np.sin((8 * np.pi * t) / tau)
        )
    ) / (229376.0 * np.pi**11)
    c[12, :] = (
        -91
        * (
            -2322540 * t * w0
            + 1161270 * np.sin(2 * x)
            + 41 * np.sin(2 * x - (8 * np.pi * t) / tau)
            + 776 * np.sin(2 * x - (7 * np.pi * t) / tau)
            + 6840 * np.sin(2 * x - (6 * np.pi * t) / tau)
            + 36760 * np.sin(2 * x - (5 * np.pi * t) / tau)
            + 134140 * np.sin(2 * x - (4 * np.pi * t) / tau)
            + 352008 * np.sin(2 * x - (3 * np.pi * t) / tau)
            + 687368 * np.sin(2 * x - (2 * np.pi * t) / tau)
            + 1019480 * np.sin(2 * x - (np.pi * t) / tau)
            + 687368 * np.sin(2 * (x + (np.pi * t) / tau))
            + 1019480 * np.sin(2 * x + (np.pi * t) / tau)
            + 352008 * np.sin(2 * x + (3 * np.pi * t) / tau)
            + 134140 * np.sin(2 * x + (4 * np.pi * t) / tau)
            + 36760 * np.sin(2 * x + (5 * np.pi * t) / tau)
            + 6840 * np.sin(2 * x + (6 * np.pi * t) / tau)
            + 776 * np.sin(2 * x + (7 * np.pi * t) / tau)
            + 41 * np.sin(2 * x + (8 * np.pi * t) / tau)
        )
    ) / (8192.0 * np.pi**12)
    c[13, :] = (
        422702280 * np.pi
        + 2240 * np.sin(2 * x - (8 * np.pi * t) / tau)
        + 34720 * np.sin(2 * x - (7 * np.pi * t) / tau)
        + 241920 * np.sin(2 * x - (6 * np.pi * t) / tau)
        + 1002400 * np.sin(2 * x - (5 * np.pi * t) / tau)
        + 2737280 * np.sin(2 * x - (4 * np.pi * t) / tau)
        + 5110560 * np.sin(2 * x - (3 * np.pi * t) / tau)
        + 6406400 * np.sin(2 * x - (2 * np.pi * t) / tau)
        + 4644640 * np.sin(2 * x - (np.pi * t) / tau)
        - 6406400 * np.sin(2 * (x + (np.pi * t) / tau))
        - 4644640 * np.sin(2 * x + (np.pi * t) / tau)
        - 5110560 * np.sin(2 * x + (3 * np.pi * t) / tau)
        - 2737280 * np.sin(2 * x + (4 * np.pi * t) / tau)
        - 1002400 * np.sin(2 * x + (5 * np.pi * t) / tau)
        - 241920 * np.sin(2 * x + (6 * np.pi * t) / tau)
        - 34720 * np.sin(2 * x + (7 * np.pi * t) / tau)
        - 2240 * np.sin(2 * x + (8 * np.pi * t) / tau)
        + 751470720 * np.sin((np.pi * t) / tau)
        + 263014752 * np.sin((2 * np.pi * t) / tau)
        + 95641728 * np.sin((3 * np.pi * t) / tau)
        + 29888040 * np.sin((4 * np.pi * t) / tau)
        + 7357056 * np.sin((5 * np.pi * t) / tau)
        + 1313760 * np.sin((6 * np.pi * t) / tau)
        + 150144 * np.sin((7 * np.pi * t) / tau)
        + 8211 * np.sin((8 * np.pi * t) / tau)
    ) / (16384.0 * np.pi**13)
    c[14, :] = (
        5
        * (
            -262548 * t * w0
            + 131274 * np.sin(2 * x)
            + 7 * np.sin(2 * x - (8 * np.pi * t) / tau)
            + 124 * np.sin(2 * x - (7 * np.pi * t) / tau)
            + 1008 * np.sin(2 * x - (6 * np.pi * t) / tau)
            + 5012 * np.sin(2 * x - (5 * np.pi * t) / tau)
            + 17108 * np.sin(2 * x - (4 * np.pi * t) / tau)
            + 42588 * np.sin(2 * x - (3 * np.pi * t) / tau)
            + 80080 * np.sin(2 * x - (2 * np.pi * t) / tau)
            + 116116 * np.sin(2 * x - (np.pi * t) / tau)
            + 80080 * np.sin(2 * (x + (np.pi * t) / tau))
            + 116116 * np.sin(2 * x + (np.pi * t) / tau)
            + 42588 * np.sin(2 * x + (3 * np.pi * t) / tau)
            + 17108 * np.sin(2 * x + (4 * np.pi * t) / tau)
            + 5012 * np.sin(2 * x + (5 * np.pi * t) / tau)
            + 1008 * np.sin(2 * x + (6 * np.pi * t) / tau)
            + 124 * np.sin(2 * x + (7 * np.pi * t) / tau)
            + 7 * np.sin(2 * x + (8 * np.pi * t) / tau)
        )
    ) / (1024.0 * np.pi**14)
    c[15, :] = (
        -0.00006975446428571428
        * (
            18378360 * np.pi
            + 56 * np.sin(2 * x - (8 * np.pi * t) / tau)
            + 784 * np.sin(2 * x - (7 * np.pi * t) / tau)
            + 5040 * np.sin(2 * x - (6 * np.pi * t) / tau)
            + 19600 * np.sin(2 * x - (5 * np.pi * t) / tau)
            + 50960 * np.sin(2 * x - (4 * np.pi * t) / tau)
            + 91728 * np.sin(2 * x - (3 * np.pi * t) / tau)
            + 112112 * np.sin(2 * x - (2 * np.pi * t) / tau)
            + 80080 * np.sin(2 * x - (np.pi * t) / tau)
            - 112112 * np.sin(2 * (x + (np.pi * t) / tau))
            - 80080 * np.sin(2 * x + (np.pi * t) / tau)
            - 91728 * np.sin(2 * x + (3 * np.pi * t) / tau)
            - 50960 * np.sin(2 * x + (4 * np.pi * t) / tau)
            - 19600 * np.sin(2 * x + (5 * np.pi * t) / tau)
            - 5040 * np.sin(2 * x + (6 * np.pi * t) / tau)
            - 784 * np.sin(2 * x + (7 * np.pi * t) / tau)
            - 56 * np.sin(2 * x + (8 * np.pi * t) / tau)
            + 32672640 * np.sin((np.pi * t) / tau)
            + 11435424 * np.sin((2 * np.pi * t) / tau)
            + 4158336 * np.sin((3 * np.pi * t) / tau)
            + 1299480 * np.sin((4 * np.pi * t) / tau)
            + 319872 * np.sin((5 * np.pi * t) / tau)
            + 57120 * np.sin((6 * np.pi * t) / tau)
            + 6528 * np.sin((7 * np.pi * t) / tau)
            + 357 * np.sin((8 * np.pi * t) / tau)
        )
        / np.pi**15
    )
    c[16, :] = (
        -0.0009765625
        * (
            -25740 * t * w0
            + 12870 * np.sin(2 * x)
            + np.sin(2 * x - (8 * np.pi * t) / tau)
            + 16 * np.sin(2 * x - (7 * np.pi * t) / tau)
            + 120 * np.sin(2 * x - (6 * np.pi * t) / tau)
            + 560 * np.sin(2 * x - (5 * np.pi * t) / tau)
            + 1820 * np.sin(2 * x - (4 * np.pi * t) / tau)
            + 4368 * np.sin(2 * x - (3 * np.pi * t) / tau)
            + 8008 * np.sin(2 * x - (2 * np.pi * t) / tau)
            + 11440 * np.sin(2 * x - (np.pi * t) / tau)
            + 8008 * np.sin(2 * (x + (np.pi * t) / tau))
            + 11440 * np.sin(2 * x + (np.pi * t) / tau)
            + 4368 * np.sin(2 * x + (3 * np.pi * t) / tau)
            + 1820 * np.sin(2 * x + (4 * np.pi * t) / tau)
            + 560 * np.sin(2 * x + (5 * np.pi * t) / tau)
            + 120 * np.sin(2 * x + (6 * np.pi * t) / tau)
            + 16 * np.sin(2 * x + (7 * np.pi * t) / tau)
            + np.sin(2 * x + (8 * np.pi * t) / tau)
        )
        / np.pi**16
    )
    c[17, :] = (
        360360 * np.pi
        + 640640 * np.sin((np.pi * t) / tau)
        + 224224 * np.sin((2 * np.pi * t) / tau)
        + 81536 * np.sin((3 * np.pi * t) / tau)
        + 25480 * np.sin((4 * np.pi * t) / tau)
        + 6272 * np.sin((5 * np.pi * t) / tau)
        + 1120 * np.sin((6 * np.pi * t) / tau)
        + 128 * np.sin((7 * np.pi * t) / tau)
        + 7 * np.sin((8 * np.pi * t) / tau)
    ) / (14336.0 * np.pi**17)
    numerator = c[17, :]
    for i in range(16, -1, -1):
        numerator = theta * numerator + c[i, :]
    return A0**2 * numerator / denominator


@njit(fastmath=True, cache=True)
def cos8_int_E2(t, A0, w0, tau, cep):
    "calculate the cumulative integral of E^2(t) for the cos8 envelope"
    t = np.asarray(t)
    x = w0 * t - cep
    theta = w0 * tau
    thetaOverPi = theta / np.pi
    denominator = -(
        (-3 + thetaOverPi)
        * (-2 + thetaOverPi)
        * (-1 + thetaOverPi)
        * (thetaOverPi) ** 2
        * (1 + thetaOverPi)
        * (2 + thetaOverPi)
        * (3 + thetaOverPi)
        * (-7 + 2 * thetaOverPi)
        * (-5 + 2 * thetaOverPi)
        * (-3 + 2 * thetaOverPi)
        * (-1 + 2 * thetaOverPi)
        * (1 + 2 * thetaOverPi)
        * (3 + 2 * thetaOverPi)
        * (5 + 2 * thetaOverPi)
        * (7 + 2 * thetaOverPi)
    )
    c = np.zeros((18, t.size))
    c[0, :] = (
        42567525 * (-2 * (cep + x) + np.sin(2 * (cep + theta)) + np.sin(2 * x))
    ) / 2048.0
    c[1, :] = (
        -945
        * (
            720720 * np.pi
            - 105 * np.sin(2 * x - (8 * np.pi * t) / tau)
            - 1440 * np.sin(2 * x - (7 * np.pi * t) / tau)
            - 8960 * np.sin(2 * x - (6 * np.pi * t) / tau)
            - 32928 * np.sin(2 * x - (5 * np.pi * t) / tau)
            - 76440 * np.sin(2 * x - (4 * np.pi * t) / tau)
            - 101920 * np.sin(2 * x - (3 * np.pi * t) / tau)
            + 480480 * np.sin(2 * x - (np.pi * t) / tau)
            - 480480 * np.sin(2 * x + (np.pi * t) / tau)
            + 101920 * np.sin(2 * x + (3 * np.pi * t) / tau)
            + 76440 * np.sin(2 * x + (4 * np.pi * t) / tau)
            + 32928 * np.sin(2 * x + (5 * np.pi * t) / tau)
            + 8960 * np.sin(2 * x + (6 * np.pi * t) / tau)
            + 1440 * np.sin(2 * x + (7 * np.pi * t) / tau)
            + 105 * np.sin(2 * x + (8 * np.pi * t) / tau)
            + 960960 * np.sin((np.pi * t) / tau)
            - 203840 * np.sin((3 * np.pi * t) / tau)
            - 152880 * np.sin((4 * np.pi * t) / tau)
            - 65856 * np.sin((5 * np.pi * t) / tau)
            - 17920 * np.sin((6 * np.pi * t) / tau)
            - 2880 * np.sin((7 * np.pi * t) / tau)
            - 210 * np.sin((8 * np.pi * t) / tau)
        )
    ) / (16384.0 * np.pi)
    c[2, :] = (
        -9
        * (
            -1546714884 * t * w0
            + 1057140942 * np.sin(2 * x)
            + 11025 * np.sin(2 * x - (8 * np.pi * t) / tau)
            + 180000 * np.sin(2 * x - (7 * np.pi * t) / tau)
            + 1391600 * np.sin(2 * x - (6 * np.pi * t) / tau)
            + 6816096 * np.sin(2 * x - (5 * np.pi * t) / tau)
            + 24078600 * np.sin(2 * x - (4 * np.pi * t) / tau)
            + 67776800 * np.sin(2 * x - (3 * np.pi * t) / tau)
            + 176576400 * np.sin(2 * x - (2 * np.pi * t) / tau)
            + 655855200 * np.sin(2 * x - (np.pi * t) / tau)
            + 176576400 * np.sin(2 * (x + (np.pi * t) / tau))
            + 655855200 * np.sin(2 * x + (np.pi * t) / tau)
            + 67776800 * np.sin(2 * x + (3 * np.pi * t) / tau)
            + 24078600 * np.sin(2 * x + (4 * np.pi * t) / tau)
            + 6816096 * np.sin(2 * x + (5 * np.pi * t) / tau)
            + 1391600 * np.sin(2 * x + (6 * np.pi * t) / tau)
            + 180000 * np.sin(2 * x + (7 * np.pi * t) / tau)
            + 11025 * np.sin(2 * x + (8 * np.pi * t) / tau)
        )
    ) / (65536.0 * np.pi**2)
    c[3, :] = (
        3
        * (
            324810125640 * np.pi
            - 56003010 * np.sin(2 * x - (8 * np.pi * t) / tau)
            - 768257280 * np.sin(2 * x - (7 * np.pi * t) / tau)
            - 4783725520 * np.sin(2 * x - (6 * np.pi * t) / tau)
            - 17616480000 * np.sin(2 * x - (5 * np.pi * t) / tau)
            - 41191566780 * np.sin(2 * x - (4 * np.pi * t) / tau)
            - 57106999040 * np.sin(2 * x - (3 * np.pi * t) / tau)
            - 18540522000 * np.sin(2 * x - (2 * np.pi * t) / tau)
            + 33783509760 * np.sin(2 * x - (np.pi * t) / tau)
            + 18540522000 * np.sin(2 * (x + (np.pi * t) / tau))
            - 33783509760 * np.sin(2 * x + (np.pi * t) / tau)
            + 57106999040 * np.sin(2 * x + (3 * np.pi * t) / tau)
            + 41191566780 * np.sin(2 * x + (4 * np.pi * t) / tau)
            + 17616480000 * np.sin(2 * x + (5 * np.pi * t) / tau)
            + 4783725520 * np.sin(2 * x + (6 * np.pi * t) / tau)
            + 768257280 * np.sin(2 * x + (7 * np.pi * t) / tau)
            + 56003010 * np.sin(2 * x + (8 * np.pi * t) / tau)
            + 406593707520 * np.sin((np.pi * t) / tau)
            - 37081044000 * np.sin((2 * np.pi * t) / tau)
            - 122204526080 * np.sin((3 * np.pi * t) / tau)
            - 85754137560 * np.sin((4 * np.pi * t) / tau)
            - 36162319872 * np.sin((5 * np.pi * t) / tau)
            - 9743067040 * np.sin((6 * np.pi * t) / tau)
            - 1557250560 * np.sin((7 * np.pi * t) / tau)
            - 113163645 * np.sin((8 * np.pi * t) / tau)
        )
    ) / (4.58752e6 * np.pi**3)
    c[4, :] = (
        -43182496500 * t * w0
        + 83370568710 * np.sin(2 * x)
        + 2400129 * np.sin(2 * x - (8 * np.pi * t) / tau)
        + 39175200 * np.sin(2 * x - (7 * np.pi * t) / tau)
        + 302675216 * np.sin(2 * x - (6 * np.pi * t) / tau)
        + 1480157280 * np.sin(2 * x - (5 * np.pi * t) / tau)
        + 5205763836 * np.sin(2 * x - (4 * np.pi * t) / tau)
        + 14441012768 * np.sin(2 * x - (3 * np.pi * t) / tau)
        + 35262090864 * np.sin(2 * x - (2 * np.pi * t) / tau)
        + 66497869152 * np.sin(2 * x - (np.pi * t) / tau)
        + 35262090864 * np.sin(2 * (x + (np.pi * t) / tau))
        + 66497869152 * np.sin(2 * x + (np.pi * t) / tau)
        + 14441012768 * np.sin(2 * x + (3 * np.pi * t) / tau)
        + 5205763836 * np.sin(2 * x + (4 * np.pi * t) / tau)
        + 1480157280 * np.sin(2 * x + (5 * np.pi * t) / tau)
        + 302675216 * np.sin(2 * x + (6 * np.pi * t) / tau)
        + 39175200 * np.sin(2 * x + (7 * np.pi * t) / tau)
        + 2400129 * np.sin(2 * x + (8 * np.pi * t) / tau)
    ) / (262144.0 * np.pi**4)
    c[5, :] = (
        -1813664853000 * np.pi
        + 642248880 * np.sin(2 * x - (8 * np.pi * t) / tau)
        + 8817262272 * np.sin(2 * x - (7 * np.pi * t) / tau)
        + 55010474064 * np.sin(2 * x - (6 * np.pi * t) / tau)
        + 203695477440 * np.sin(2 * x - (5 * np.pi * t) / tau)
        + 485145294816 * np.sin(2 * x - (4 * np.pi * t) / tau)
        + 734212559808 * np.sin(2 * x - (3 * np.pi * t) / tau)
        + 673758028944 * np.sin(2 * x - (2 * np.pi * t) / tau)
        + 340462170048 * np.sin(2 * x - (np.pi * t) / tau)
        - 673758028944 * np.sin(2 * (x + (np.pi * t) / tau))
        - 340462170048 * np.sin(2 * x + (np.pi * t) / tau)
        - 734212559808 * np.sin(2 * x + (3 * np.pi * t) / tau)
        - 485145294816 * np.sin(2 * x + (4 * np.pi * t) / tau)
        - 203695477440 * np.sin(2 * x + (5 * np.pi * t) / tau)
        - 55010474064 * np.sin(2 * x + (6 * np.pi * t) / tau)
        - 8817262272 * np.sin(2 * x + (7 * np.pi * t) / tau)
        - 642248880 * np.sin(2 * x + (8 * np.pi * t) / tau)
        - 1265005822080 * np.sin((np.pi * t) / tau)
        + 1614499574688 * np.sin((2 * np.pi * t) / tau)
        + 1833909913472 * np.sin((3 * np.pi * t) / tau)
        + 1118580230040 * np.sin((4 * np.pi * t) / tau)
        + 447979324800 * np.sin((5 * np.pi * t) / tau)
        + 117674908960 * np.sin((6 * np.pi * t) / tau)
        + 18537618816 * np.sin((7 * np.pi * t) / tau)
        + 1334900469 * np.sin((8 * np.pi * t) / tau)
    ) / (1.1010048e7 * np.pi**5)
    c[6, :] = (
        -91
        * (
            167225916 * t * w0
            + 457055742 * np.sin(2 * x)
            + 21005 * np.sin(2 * x - (8 * np.pi * t) / tau)
            + 342592 * np.sin(2 * x - (7 * np.pi * t) / tau)
            + 2642348 * np.sin(2 * x - (6 * np.pi * t) / tau)
            + 12866496 * np.sin(2 * x - (5 * np.pi * t) / tau)
            + 44724468 * np.sin(2 * x - (4 * np.pi * t) / tau)
            + 119465792 * np.sin(2 * x - (3 * np.pi * t) / tau)
            + 248274004 * np.sin(2 * x - (2 * np.pi * t) / tau)
            + 391514816 * np.sin(2 * x - (np.pi * t) / tau)
            + 248274004 * np.sin(2 * (x + (np.pi * t) / tau))
            + 391514816 * np.sin(2 * x + (np.pi * t) / tau)
            + 119465792 * np.sin(2 * x + (3 * np.pi * t) / tau)
            + 44724468 * np.sin(2 * x + (4 * np.pi * t) / tau)
            + 12866496 * np.sin(2 * x + (5 * np.pi * t) / tau)
            + 2642348 * np.sin(2 * x + (6 * np.pi * t) / tau)
            + 342592 * np.sin(2 * x + (7 * np.pi * t) / tau)
            + 21005 * np.sin(2 * x + (8 * np.pi * t) / tau)
        )
    ) / (131072.0 * np.pi**6)
    c[7, :] = (
        -13
        * (
            35117442360 * np.pi
            + 11425260 * np.sin(2 * x - (8 * np.pi * t) / tau)
            + 157080000 * np.sin(2 * x - (7 * np.pi * t) / tau)
            + 983477880 * np.sin(2 * x - (6 * np.pi * t) / tau)
            + 3675672000 * np.sin(2 * x - (5 * np.pi * t) / tau)
            + 8999602920 * np.sin(2 * x - (4 * np.pi * t) / tau)
            + 14970352320 * np.sin(2 * x - (3 * np.pi * t) / tau)
            + 16813852440 * np.sin(2 * x - (2 * np.pi * t) / tau)
            + 11229408960 * np.sin(2 * x - (np.pi * t) / tau)
            - 16813852440 * np.sin(2 * (x + (np.pi * t) / tau))
            - 11229408960 * np.sin(2 * x + (np.pi * t) / tau)
            - 14970352320 * np.sin(2 * x + (3 * np.pi * t) / tau)
            - 8999602920 * np.sin(2 * x + (4 * np.pi * t) / tau)
            - 3675672000 * np.sin(2 * x + (5 * np.pi * t) / tau)
            - 983477880 * np.sin(2 * x + (6 * np.pi * t) / tau)
            - 157080000 * np.sin(2 * x + (7 * np.pi * t) / tau)
            - 11425260 * np.sin(2 * x + (8 * np.pi * t) / tau)
            + 97285668480 * np.sin((np.pi * t) / tau)
            + 70647376800 * np.sin((2 * np.pi * t) / tau)
            + 47870193280 * np.sin((3 * np.pi * t) / tau)
            + 24663289560 * np.sin((4 * np.pi * t) / tau)
            + 9142073472 * np.sin((5 * np.pi * t) / tau)
            + 2302795040 * np.sin((6 * np.pi * t) / tau)
            + 353708160 * np.sin((7 * np.pi * t) / tau)
            + 25056045 * np.sin((8 * np.pi * t) / tau)
        )
    ) / (3.93216e6 * np.pi**7)
    c[8, :] = (
        143
        * (
            298420980 * t * w0
            + 296374650 * np.sin(2 * x)
            + 17311 * np.sin(2 * x - (8 * np.pi * t) / tau)
            + 281952 * np.sin(2 * x - (7 * np.pi * t) / tau)
            + 2167816 * np.sin(2 * x - (6 * np.pi * t) / tau)
            + 10477600 * np.sin(2 * x - (5 * np.pi * t) / tau)
            + 35740516 * np.sin(2 * x - (4 * np.pi * t) / tau)
            + 90742624 * np.sin(2 * x - (3 * np.pi * t) / tau)
            + 175350840 * np.sin(2 * x - (2 * np.pi * t) / tau)
            + 259961632 * np.sin(2 * x - (np.pi * t) / tau)
            + 175350840 * np.sin(2 * (x + (np.pi * t) / tau))
            + 259961632 * np.sin(2 * x + (np.pi * t) / tau)
            + 90742624 * np.sin(2 * x + (3 * np.pi * t) / tau)
            + 35740516 * np.sin(2 * x + (4 * np.pi * t) / tau)
            + 10477600 * np.sin(2 * x + (5 * np.pi * t) / tau)
            + 2167816 * np.sin(2 * x + (6 * np.pi * t) / tau)
            + 281952 * np.sin(2 * x + (7 * np.pi * t) / tau)
            + 17311 * np.sin(2 * x + (8 * np.pi * t) / tau)
        )
    ) / (262144.0 * np.pi**8)
    c[9, :] = (
        143
        * (
            12533681160 * np.pi
            + 900480 * np.sin(2 * x - (8 * np.pi * t) / tau)
            + 12409152 * np.sin(2 * x - (7 * np.pi * t) / tau)
            + 78107904 * np.sin(2 * x - (6 * np.pi * t) / tau)
            + 295552320 * np.sin(2 * x - (5 * np.pi * t) / tau)
            + 744473856 * np.sin(2 * x - (4 * np.pi * t) / tau)
            + 1297654848 * np.sin(2 * x - (3 * np.pi * t) / tau)
            + 1542422784 * np.sin(2 * x - (2 * np.pi * t) / tau)
            + 1081002048 * np.sin(2 * x - (np.pi * t) / tau)
            - 1542422784 * np.sin(2 * (x + (np.pi * t) / tau))
            - 1081002048 * np.sin(2 * x + (np.pi * t) / tau)
            - 1297654848 * np.sin(2 * x + (3 * np.pi * t) / tau)
            - 744473856 * np.sin(2 * x + (4 * np.pi * t) / tau)
            - 295552320 * np.sin(2 * x + (5 * np.pi * t) / tau)
            - 78107904 * np.sin(2 * x + (6 * np.pi * t) / tau)
            - 12409152 * np.sin(2 * x + (7 * np.pi * t) / tau)
            - 900480 * np.sin(2 * x + (8 * np.pi * t) / tau)
            + 25029164160 * np.sin((np.pi * t) / tau)
            + 11644624992 * np.sin((2 * np.pi * t) / tau)
            + 5982540928 * np.sin((3 * np.pi * t) / tau)
            + 2634351720 * np.sin((4 * np.pi * t) / tau)
            + 890504832 * np.sin((5 * np.pi * t) / tau)
            + 211846880 * np.sin((6 * np.pi * t) / tau)
            + 31346304 * np.sin((7 * np.pi * t) / tau)
            + 2164491 * np.sin((8 * np.pi * t) / tau)
        )
    ) / (1.1010048e7 * np.pi**9)
    c[10, :] = (
        -143
        * (
            7190196 * t * w0
            + 5027802 * np.sin(2 * x)
            + 335 * np.sin(2 * x - (8 * np.pi * t) / tau)
            + 5444 * np.sin(2 * x - (7 * np.pi * t) / tau)
            + 41656 * np.sin(2 * x - (6 * np.pi * t) / tau)
            + 199276 * np.sin(2 * x - (5 * np.pi * t) / tau)
            + 665476 * np.sin(2 * x - (4 * np.pi * t) / tau)
            + 1639204 * np.sin(2 * x - (3 * np.pi * t) / tau)
            + 3070088 * np.sin(2 * x - (2 * np.pi * t) / tau)
            + 4447532 * np.sin(2 * x - (np.pi * t) / tau)
            + 3070088 * np.sin(2 * (x + (np.pi * t) / tau))
            + 4447532 * np.sin(2 * x + (np.pi * t) / tau)
            + 1639204 * np.sin(2 * x + (3 * np.pi * t) / tau)
            + 665476 * np.sin(2 * x + (4 * np.pi * t) / tau)
            + 199276 * np.sin(2 * x + (5 * np.pi * t) / tau)
            + 41656 * np.sin(2 * x + (6 * np.pi * t) / tau)
            + 5444 * np.sin(2 * x + (7 * np.pi * t) / tau)
            + 335 * np.sin(2 * x + (8 * np.pi * t) / tau)
        )
    ) / (16384.0 * np.pi**10)
    c[11, :] = (
        -13
        * (
            16609352760 * np.pi
            + 482160 * np.sin(2 * x - (8 * np.pi * t) / tau)
            + 6667920 * np.sin(2 * x - (7 * np.pi * t) / tau)
            + 42265440 * np.sin(2 * x - (6 * np.pi * t) / tau)
            + 161994000 * np.sin(2 * x - (5 * np.pi * t) / tau)
            + 415433760 * np.sin(2 * x - (4 * np.pi * t) / tau)
            + 738939600 * np.sin(2 * x - (3 * np.pi * t) / tau)
            + 894912480 * np.sin(2 * x - (2 * np.pi * t) / tau)
            + 635545680 * np.sin(2 * x - (np.pi * t) / tau)
            - 894912480 * np.sin(2 * (x + (np.pi * t) / tau))
            - 635545680 * np.sin(2 * x + (np.pi * t) / tau)
            - 738939600 * np.sin(2 * x + (3 * np.pi * t) / tau)
            - 415433760 * np.sin(2 * x + (4 * np.pi * t) / tau)
            - 161994000 * np.sin(2 * x + (5 * np.pi * t) / tau)
            - 42265440 * np.sin(2 * x + (6 * np.pi * t) / tau)
            - 6667920 * np.sin(2 * x + (7 * np.pi * t) / tau)
            - 482160 * np.sin(2 * x + (8 * np.pi * t) / tau)
            + 30998647680 * np.sin((np.pi * t) / tau)
            + 12393981600 * np.sin((2 * np.pi * t) / tau)
            + 5442935680 * np.sin((3 * np.pi * t) / tau)
            + 2110431960 * np.sin((4 * np.pi * t) / tau)
            + 649095552 * np.sin((5 * np.pi * t) / tau)
            + 144196640 * np.sin((6 * np.pi * t) / tau)
            + 20300160 * np.sin((7 * np.pi * t) / tau)
            + 1351245 * np.sin((8 * np.pi * t) / tau)
        )
    ) / (3.44064e6 * np.pi**11)
    c[12, :] = (
        91
        * (
            970860 * t * w0
            + 569910 * np.sin(2 * x)
            + 41 * np.sin(2 * x - (8 * np.pi * t) / tau)
            + 664 * np.sin(2 * x - (7 * np.pi * t) / tau)
            + 5048 * np.sin(2 * x - (6 * np.pi * t) / tau)
            + 23880 * np.sin(2 * x - (5 * np.pi * t) / tau)
            + 78588 * np.sin(2 * x - (4 * np.pi * t) / tau)
            + 190616 * np.sin(2 * x - (3 * np.pi * t) / tau)
            + 352264 * np.sin(2 * x - (2 * np.pi * t) / tau)
            + 505736 * np.sin(2 * x - (np.pi * t) / tau)
            + 352264 * np.sin(2 * (x + (np.pi * t) / tau))
            + 505736 * np.sin(2 * x + (np.pi * t) / tau)
            + 190616 * np.sin(2 * x + (3 * np.pi * t) / tau)
            + 78588 * np.sin(2 * x + (4 * np.pi * t) / tau)
            + 23880 * np.sin(2 * x + (5 * np.pi * t) / tau)
            + 5048 * np.sin(2 * x + (6 * np.pi * t) / tau)
            + 664 * np.sin(2 * x + (7 * np.pi * t) / tau)
            + 41 * np.sin(2 * x + (8 * np.pi * t) / tau)
        )
    ) / (8192.0 * np.pi**12)
    c[13, :] = (
        530089560 * np.pi
        + 6720 * np.sin(2 * x - (8 * np.pi * t) / tau)
        + 93408 * np.sin(2 * x - (7 * np.pi * t) / tau)
        + 596736 * np.sin(2 * x - (6 * np.pi * t) / tau)
        + 2308320 * np.sin(2 * x - (5 * np.pi * t) / tau)
        + 5975424 * np.sin(2 * x - (4 * np.pi * t) / tau)
        + 10719072 * np.sin(2 * x - (3 * np.pi * t) / tau)
        + 13069056 * np.sin(2 * x - (2 * np.pi * t) / tau)
        + 9321312 * np.sin(2 * x - (np.pi * t) / tau)
        - 13069056 * np.sin(2 * (x + (np.pi * t) / tau))
        - 9321312 * np.sin(2 * x + (np.pi * t) / tau)
        - 10719072 * np.sin(2 * x + (3 * np.pi * t) / tau)
        - 5975424 * np.sin(2 * x + (4 * np.pi * t) / tau)
        - 2308320 * np.sin(2 * x + (5 * np.pi * t) / tau)
        - 596736 * np.sin(2 * x + (6 * np.pi * t) / tau)
        - 93408 * np.sin(2 * x + (7 * np.pi * t) / tau)
        - 6720 * np.sin(2 * x + (8 * np.pi * t) / tau)
        + 962881920 * np.sin((np.pi * t) / tau)
        + 358534176 * np.sin((2 * np.pi * t) / tau)
        + 143421824 * np.sin((3 * np.pi * t) / tau)
        + 50526840 * np.sin((4 * np.pi * t) / tau)
        + 14243712 * np.sin((5 * np.pi * t) / tau)
        + 2937760 * np.sin((6 * np.pi * t) / tau)
        + 388992 * np.sin((7 * np.pi * t) / tau)
        + 24633 * np.sin((8 * np.pi * t) / tau)
    ) / (49152.0 * np.pi**13)
    c[14, :] = (
        -0.0009765625
        * (
            873444 * t * w0
            + 464178 * np.sin(2 * x)
            + 35 * np.sin(2 * x - (8 * np.pi * t) / tau)
            + 564 * np.sin(2 * x - (7 * np.pi * t) / tau)
            + 4256 * np.sin(2 * x - (6 * np.pi * t) / tau)
            + 19964 * np.sin(2 * x - (5 * np.pi * t) / tau)
            + 65156 * np.sin(2 * x - (4 * np.pi * t) / tau)
            + 156884 * np.sin(2 * x - (3 * np.pi * t) / tau)
            + 288288 * np.sin(2 * x - (2 * np.pi * t) / tau)
            + 412412 * np.sin(2 * x - (np.pi * t) / tau)
            + 288288 * np.sin(2 * (x + (np.pi * t) / tau))
            + 412412 * np.sin(2 * x + (np.pi * t) / tau)
            + 156884 * np.sin(2 * x + (3 * np.pi * t) / tau)
            + 65156 * np.sin(2 * x + (4 * np.pi * t) / tau)
            + 19964 * np.sin(2 * x + (5 * np.pi * t) / tau)
            + 4256 * np.sin(2 * x + (6 * np.pi * t) / tau)
            + 564 * np.sin(2 * x + (7 * np.pi * t) / tau)
            + 35 * np.sin(2 * x + (8 * np.pi * t) / tau)
        )
        / np.pi**14
    )
    c[15, :] = (
        -4.6502976190476195e-6
        * (
            183423240 * np.pi
            + 840 * np.sin(2 * x - (8 * np.pi * t) / tau)
            + 11760 * np.sin(2 * x - (7 * np.pi * t) / tau)
            + 75600 * np.sin(2 * x - (6 * np.pi * t) / tau)
            + 294000 * np.sin(2 * x - (5 * np.pi * t) / tau)
            + 764400 * np.sin(2 * x - (4 * np.pi * t) / tau)
            + 1375920 * np.sin(2 * x - (3 * np.pi * t) / tau)
            + 1681680 * np.sin(2 * x - (2 * np.pi * t) / tau)
            + 1201200 * np.sin(2 * x - (np.pi * t) / tau)
            - 1681680 * np.sin(2 * (x + (np.pi * t) / tau))
            - 1201200 * np.sin(2 * x + (np.pi * t) / tau)
            - 1375920 * np.sin(2 * x + (3 * np.pi * t) / tau)
            - 764400 * np.sin(2 * x + (4 * np.pi * t) / tau)
            - 294000 * np.sin(2 * x + (5 * np.pi * t) / tau)
            - 75600 * np.sin(2 * x + (6 * np.pi * t) / tau)
            - 11760 * np.sin(2 * x + (7 * np.pi * t) / tau)
            - 840 * np.sin(2 * x + (8 * np.pi * t) / tau)
            + 328648320 * np.sin((np.pi * t) / tau)
            + 117717600 * np.sin((2 * np.pi * t) / tau)
            + 44437120 * np.sin((3 * np.pi * t) / tau)
            + 14600040 * np.sin((4 * np.pi * t) / tau)
            + 3819648 * np.sin((5 * np.pi * t) / tau)
            + 731360 * np.sin((6 * np.pi * t) / tau)
            + 90240 * np.sin((7 * np.pi * t) / tau)
            + 5355 * np.sin((8 * np.pi * t) / tau)
        )
        / np.pi**15
    )
    c[16, :] = (
        25740 * t * w0
        + 12870 * np.sin(2 * x)
        + np.sin(2 * x - (8 * np.pi * t) / tau)
        + 16 * np.sin(2 * x - (7 * np.pi * t) / tau)
        + 120 * np.sin(2 * x - (6 * np.pi * t) / tau)
        + 560 * np.sin(2 * x - (5 * np.pi * t) / tau)
        + 1820 * np.sin(2 * x - (4 * np.pi * t) / tau)
        + 4368 * np.sin(2 * x - (3 * np.pi * t) / tau)
        + 8008 * np.sin(2 * x - (2 * np.pi * t) / tau)
        + 11440 * np.sin(2 * x - (np.pi * t) / tau)
        + 8008 * np.sin(2 * (x + (np.pi * t) / tau))
        + 11440 * np.sin(2 * x + (np.pi * t) / tau)
        + 4368 * np.sin(2 * x + (3 * np.pi * t) / tau)
        + 1820 * np.sin(2 * x + (4 * np.pi * t) / tau)
        + 560 * np.sin(2 * x + (5 * np.pi * t) / tau)
        + 120 * np.sin(2 * x + (6 * np.pi * t) / tau)
        + 16 * np.sin(2 * x + (7 * np.pi * t) / tau)
        + np.sin(2 * x + (8 * np.pi * t) / tau)
    ) / (1024.0 * np.pi**16)
    c[17, :] = (
        360360 * np.pi
        + 640640 * np.sin((np.pi * t) / tau)
        + 224224 * np.sin((2 * np.pi * t) / tau)
        + 81536 * np.sin((3 * np.pi * t) / tau)
        + 25480 * np.sin((4 * np.pi * t) / tau)
        + 6272 * np.sin((5 * np.pi * t) / tau)
        + 1120 * np.sin((6 * np.pi * t) / tau)
        + 128 * np.sin((7 * np.pi * t) / tau)
        + 7 * np.sin((8 * np.pi * t) / tau)
    ) / (14336.0 * np.pi**17)
    numerator = c[17, :]
    for i in range(16, -1, -1):
        numerator = theta * numerator + c[i, :]
    return -w0 * A0**2 * numerator / denominator
