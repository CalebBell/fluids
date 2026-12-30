"""Chemical Engineering Design Library (ChEDL). Utilities for process modeling.
Copyright (C) 2016, 2017 Caleb Bell <Caleb.Andrew.Bell@gmail.com>

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


import numpy as np

from fluids.numerics import assert_close, assert_close1d, splev
from fluids.open_flow import (
    C_Chezy_to_n_Manning,
    Q_weir_rectangular_full_Ackers,
    Q_weir_rectangular_full_Kindsvater_Carter,
    Q_weir_rectangular_full_Rehbock,
    Q_weir_rectangular_full_SIA,
    Q_weir_rectangular_Kindsvater_Carter,
    Q_weir_rectangular_SIA,
    Q_weir_V_Shen,
    Shen_1981_V_notch_weir_Ce_tck,
    Shen_1981_V_notch_weir_kh_tck,
    V_Chezy,
    V_Manning,
    n_dicts,
    n_Manning_to_C_Chezy,
)


def test_Q_weir_V_Shen(references_dir):
    assert_close(Q_weir_V_Shen(0.6, angle=45), 0.15961450515041484, rtol=1e-12)
    assert_close(Q_weir_V_Shen(1.2), 2.158418917171252, rtol=1e-12)

    folder = references_dir / "open_flow/V-Notch Weirs/Shen 1981"
    ce = np.loadtxt(folder / "Shen_1981_Fig12.csv", delimiter=",", skiprows=1)
    for angle, value in ce:
        assert_close(splev(angle, Shen_1981_V_notch_weir_Ce_tck), value, rtol=1e-12)

    kh = np.loadtxt(folder / "Shen_1981_Fig4.csv", delimiter=",", skiprows=1)
    # Allow for averaging the pairs near 27 and 59 degrees before fitting.
    for angle, kh_ft in kh:
        assert_close(splev(angle, Shen_1981_V_notch_weir_kh_tck), kh_ft*0.3048, rtol=0.02)


def test_open_flow():
    Q1 = Q_weir_rectangular_Kindsvater_Carter(0.2, 0.5, 1.0)
    assert_close(Q1, 0.15545928949179422)

    Q1 = Q_weir_rectangular_SIA(0.2, 0.5, 1.0, 2.0)
    assert_close(Q1, 0.15896482498606918)
    assert Q_weir_rectangular_SIA(0.0, 0.5, 1.0, 2.0) == 0.0

    Q1 = Q_weir_rectangular_full_Ackers(h1=0.9, h2=0.6, b=5.0)
    Q2 = Q_weir_rectangular_full_Ackers(h1=0.3, h2=0.4, b=2.0)
    assert_close1d([Q1, Q2], [9.251938159899948, 0.6489618999846898])

    Q1 = Q_weir_rectangular_full_SIA(h1=0.3, h2=0.4, b=2.0)
    assert_close(Q1, 1.1875825055400384)

    Q1 = Q_weir_rectangular_full_Rehbock(h1=0.3, h2=0.4, b=2.0)
    assert_close(Q1, 0.6486856330601333)

    Q1 = Q_weir_rectangular_full_Kindsvater_Carter(h1=0.3, h2=0.4, b=2.0)
    assert_close(Q1, 0.641560300081563)

    V1 = V_Manning(0.2859, 0.005236, 0.03)*0.5721
    V2 = V_Manning(0.2859, 0.005236, 0.03)
    V3 = V_Manning(Rh=5, S=0.001, n=0.05)
    assert_close1d([V1, V2, V3], [0.5988618058239864, 1.0467781958118971, 1.8493111942973235])

    C = n_Manning_to_C_Chezy(0.05, Rh=5.0)
    assert_close(C, 26.15320972023661)

    n = C_Chezy_to_n_Manning(26.15, Rh=5.0)
    assert_close(n, 0.05000613713238358)

    V = V_Chezy(Rh=5.0, S=0.001, C=26.153)
    assert_close(V, 1.8492963648371776)

    n_tot = 0.0
    for thing in n_dicts:
        for val in thing.values():
            for vals in val.values():
                n_tot += abs(sum(vals))

    assert_close(n_tot, 11.115999999999984)
