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


from math import inf, nextafter

import pytest

from fluids.numerics import assert_close
from fluids.packed_tower import (
    Robbins,
    Stichlmair_dry,
    Stichlmair_flood,
    Stichlmair_wet,
    dP_demister_dry_Doess,
    dP_demister_dry_Setekleiv_Svendsen,
    dP_demister_dry_Setekleiv_Svendsen_lit,
    dP_demister_wet_ElDessouky,
    separation_demister_ElDessouky,
    specific_area_mesh,
    voidage_experimental,
)


def test_dP_demister_dry_Doess():
    # Mesh III, Table 2
    kwargs = dict(S=563.0, voidage=0.975, rho=1.2, mu=1.82e-5)
    assert_close(dP_demister_dry_Doess(vs=3.0, L=0.15, **kwargs), 267.2213979213746)
    assert_close(dP_demister_dry_Doess(vs=3.0, L=0.30, **kwargs), 534.4427958427492)

    # limit as velocity reaches 0 - no pressure drop
    assert dP_demister_dry_Doess(vs=0.0, L=0.15, **kwargs) == 0.0


def test_dP_demister_dry_Setekleiv_Svendsen():
    dP = dP_demister_dry_Setekleiv_Svendsen(S=250.0, voidage=.983, vs=1.2, rho=10.0, mu=3E-5, L=1.0)
    assert_close(dP, 258.34672718045726)
    dP = dP_demister_dry_Setekleiv_Svendsen_lit(S=250.0, voidage=.983, vs=1.2, rho=10.0, mu=3E-5, L=1.0)
    assert_close(dP, 209.083848658307)


def test_dP_demister_dry_Setekleiv_Svendsen_singularities():
    kwargs = dict(voidage=.983, vs=1.2, rho=10.0, mu=3E-5)
    assert dP_demister_dry_Setekleiv_Svendsen(S=250.0, L=0.13, **kwargs) < 0.0

    # 160.9 - 4.85*S*L = 0  =>  S = 160.9/(4.85*L)
    L = 1.0
    S = 160.9/(4.85*L)
    with pytest.raises(ZeroDivisionError):
        dP_demister_dry_Setekleiv_Svendsen(S=S, L=L, **kwargs)

    dP_below = dP_demister_dry_Setekleiv_Svendsen(S=nextafter(S, -inf), L=L, **kwargs)
    assert dP_below < -1e16
    dP_above = dP_demister_dry_Setekleiv_Svendsen(S=nextafter(S, inf), L=L, **kwargs)
    assert dP_above > 1e16


def test_packed_tower():
    dP = voidage_experimental(m=126.0, rho=8000.0, D=1.0, H=1.0)
    assert_close(dP, 0.9799464771704212)

    S = specific_area_mesh(voidage=.934, d=3e-4)
    assert_close(S, 879.9999999999994)

def test_Stichlmair():
    dP_dry = Stichlmair_dry(Vg=0.4, rhog=5., mug=5E-5, voidage=0.68, specific_area=260., C1=32., C2=7.0, C3=1.0)
    assert_close(dP_dry, 236.80904286559885)

    dP_wet = Stichlmair_wet(Vg=0.4, Vl = 5E-3, rhog=5., rhol=1200., mug=5E-5, voidage=0.68, specific_area=260., C1=32., C2=7., C3=1.)
    assert_close(dP_wet, 539.8768237253518)

    Vg = Stichlmair_flood(Vl = 5E-3, rhog=5., rhol=1200., mug=5E-5, voidage=0.68, specific_area=260., C1=32., C2=7., C3=1.)
    assert_close(Vg, 0.6394323542687361)


def test_dP_demister_wet_ElDessouky():
    # Point from their figure 8
    rho = 176.35
    V = 6.
    dw = 0.32
    dP_orig = 3.88178*rho**0.375798*V**0.81317*dw**-1.56114147
    # 689.4685604448499, compares with maybe 690 Pa/m from figure

    voidage = 1.0-rho/7999.
    dP = dP_demister_wet_ElDessouky(V, voidage, dw/1000.)
    assert_close(dP_orig, dP)
    assert_close(dP, 689.4685604448499)

    # Test length multiplier
    assert_close(dP*10, dP_demister_wet_ElDessouky(V, voidage, dw/1000., 10))


def test_separation_demister_ElDessouky():
    # Point from their figure 6
    dw = 0.2
    rho = 208.16
    d_p = 5
    V = 1.35
    eta1 = 17.5047*dw**-0.28264*rho**0.099625*V**0.106878*d_p**0.383197
    eta1 /=100. # Convert to a 0-1 basis.
    voidage = 1-rho/7999.

    eta = separation_demister_ElDessouky(V, voidage, dw/1000., d_p/1000.)
    assert_close(eta1, eta)
    assert_close(eta, 0.8983693041263305)

    assert 1 == separation_demister_ElDessouky(1.35, 0.92, 0.0002, 0.005)


def test_Robbins():
    dP = Robbins(Fpd=24.0, L=12.2, G=2.03, rhol=1000., rhog=1.1853, mul=0.001, H=2.0)
    assert_close(dP, 619.6624593438099)


