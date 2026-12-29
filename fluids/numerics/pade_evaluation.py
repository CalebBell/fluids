"""Chemical Engineering Design Library (ChEDL). Utilities for process modeling.
Copyright (C) 2026 Caleb Bell <Caleb.Andrew.Bell@gmail.com>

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
from fluids.numerics.polynomial_evaluation import (
    horner,
    horner_and_der,
    horner_and_der2,
    horner_and_der3,
)

__all__ = [
    "pade",
    "pade_and_der",
    "pade_and_der2",
    "pade_and_der3",
    "pade_stable",
    "pade_stable_and_der",
    "pade_stable_and_der2",
    "pade_stable_and_der3",
]


def pade(num_coeffs, den_coeffs, x):
    r"""Evaluates a rational (Pade) function of descending-order polynomials
    using Horner's method.

    .. math::
        f(x) = \frac{\sum_{i=0}^{m} a_i x^{m-i}}{\sum_{j=0}^{n} b_j x^{n-j}}

    Parameters
    ----------
    num_coeffs : list[float]
        Numerator polynomial coefficients in descending powers of `x`, [-]
    den_coeffs : list[float]
        Denominator polynomial coefficients in descending powers of `x`, [-]
    x : float
        Evaluation point, [-]

    Returns
    -------
    f : float
        Value of the rational function at `x`, [-]
    """
    return horner(num_coeffs, x)/horner(den_coeffs, x)


def pade_and_der(num_coeffs, den_coeffs, x):
    r"""Evaluates a rational (Pade) function and its first derivative with
    respect to `x` using Horner's method.

    Parameters
    ----------
    num_coeffs : list[float]
        Numerator polynomial coefficients in descending powers of `x`, [-]
    den_coeffs : list[float]
        Denominator polynomial coefficients in descending powers of `x`, [-]
    x : float
        Evaluation point, [-]

    Returns
    -------
    f : float
        Value of the rational function at `x`, [-]
    df : float
        First derivative at `x`, [-]
    """
    P, dP = horner_and_der(num_coeffs, x)
    Q, dQ = horner_and_der(den_coeffs, x)
    Q_inv = 1.0/Q
    f = P*Q_inv
    df = (dP - f*dQ)*Q_inv
    return f, df


def pade_and_der2(num_coeffs, den_coeffs, x):
    r"""Evaluates a rational (Pade) function and its first and second
    derivatives with respect to `x` using Horner's method.

    Parameters
    ----------
    num_coeffs : list[float]
        Numerator polynomial coefficients in descending powers of `x`, [-]
    den_coeffs : list[float]
        Denominator polynomial coefficients in descending powers of `x`, [-]
    x : float
        Evaluation point, [-]

    Returns
    -------
    f : float
        Value of the rational function at `x`, [-]
    df : float
        First derivative at `x`, [-]
    d2f : float
        Second derivative at `x`, [-]
    """
    P, dP, d2P = horner_and_der2(num_coeffs, x)
    Q, dQ, d2Q = horner_and_der2(den_coeffs, x)
    Q_inv = 1.0/Q
    f = P*Q_inv
    df = (dP - f*dQ)*Q_inv
    d2f = (d2P - 2.0*df*dQ - f*d2Q)*Q_inv
    return f, df, d2f


def pade_and_der3(num_coeffs, den_coeffs, x):
    r"""Evaluates a rational (Pade) function and its first, second, and third
    derivatives with respect to `x` using Horner's method.

    Parameters
    ----------
    num_coeffs : list[float]
        Numerator polynomial coefficients in descending powers of `x`, [-]
    den_coeffs : list[float]
        Denominator polynomial coefficients in descending powers of `x`, [-]
    x : float
        Evaluation point, [-]

    Returns
    -------
    f : float
        Value of the rational function at `x`, [-]
    df : float
        First derivative at `x`, [-]
    d2f : float
        Second derivative at `x`, [-]
    d3f : float
        Third derivative at `x`, [-]

    Notes
    -----
    >>> from sympy import * # doctest: +SKIP
    >>> x = symbols('x') # doctest: +SKIP
    >>> P, Q = Function('P')(x), Function('Q')(x) # doctest: +SKIP
    >>> f = P/Q # doctest: +SKIP
    >>> d1 = diff(f, x) # doctest: +SKIP
    >>> d2 = diff(f, x, 2) # doctest: +SKIP
    >>> d3 = diff(f, x, 3) # doctest: +SKIP
    """
    P, dP, d2P, d3P = horner_and_der3(num_coeffs, x)
    Q, dQ, d2Q, d3Q = horner_and_der3(den_coeffs, x)
    Q_inv = 1.0/Q
    f = P*Q_inv
    df = (dP - f*dQ)*Q_inv
    d2f = (d2P - 2.0*df*dQ - f*d2Q)*Q_inv
    d3f = (d3P - 3.0*d2f*dQ - 3.0*df*d2Q - f*d3Q)*Q_inv
    return f, df, d2f, d3f


def pade_stable(x, num_coeffs, den_coeffs, offset, scale):
    r"""Evaluates a shifted and scaled rational (Pade) function at
    :math:`u = \text{offset} + \text{scale} \cdot x`.

    Parameters
    ----------
    x : float
        Evaluation point, [-]
    num_coeffs : list[float]
        Numerator polynomial coefficients in descending powers of `u`, [-]
    den_coeffs : list[float]
        Denominator polynomial coefficients in descending powers of `u`, [-]
    offset : float
        Additive shift applied to `scale * x`, [-]
    scale : float
        Multiplicative scale applied to `x`, [-]

    Returns
    -------
    f : float
        Value of the rational function at `x`, [-]
    """
    u = offset + scale*x
    return horner(num_coeffs, u)/horner(den_coeffs, u)


def pade_stable_and_der(x, num_coeffs, den_coeffs, offset, scale):
    r"""Evaluates a shifted and scaled rational (Pade) function and its first
    derivative with respect to `x`.

    Parameters
    ----------
    x : float
        Evaluation point, [-]
    num_coeffs : list[float]
        Numerator polynomial coefficients in descending powers of `u`, [-]
    den_coeffs : list[float]
        Denominator polynomial coefficients in descending powers of `u`, [-]
    offset : float
        Additive shift applied to `scale * x`, [-]
    scale : float
        Multiplicative scale applied to `x`, [-]

    Returns
    -------
    f : float
        Value of the rational function at `x`, [-]
    df : float
        First derivative with respect to `x`, [-]
    """
    u = offset + scale*x
    f, df = pade_and_der(num_coeffs, den_coeffs, u)
    return f, df*scale


def pade_stable_and_der2(x, num_coeffs, den_coeffs, offset, scale):
    r"""Evaluates a shifted and scaled rational (Pade) function and its first
    and second derivatives with respect to `x`.

    Parameters
    ----------
    x : float
        Evaluation point, [-]
    num_coeffs : list[float]
        Numerator polynomial coefficients in descending powers of `u`, [-]
    den_coeffs : list[float]
        Denominator polynomial coefficients in descending powers of `u`, [-]
    offset : float
        Additive shift applied to `scale * x`, [-]
    scale : float
        Multiplicative scale applied to `x`, [-]

    Returns
    -------
    f : float
        Value of the rational function at `x`, [-]
    df : float
        First derivative with respect to `x`, [-]
    d2f : float
        Second derivative with respect to `x`, [-]
    """
    u = offset + scale*x
    f, df, d2f = pade_and_der2(num_coeffs, den_coeffs, u)
    return f, df*scale, d2f*scale*scale


def pade_stable_and_der3(x, num_coeffs, den_coeffs, offset, scale):
    r"""Evaluates a shifted and scaled rational (Pade) function and its first,
    second, and third derivatives with respect to `x`.

    Parameters
    ----------
    x : float
        Evaluation point, [-]
    num_coeffs : list[float]
        Numerator polynomial coefficients in descending powers of `u`, [-]
    den_coeffs : list[float]
        Denominator polynomial coefficients in descending powers of `u`, [-]
    offset : float
        Additive shift applied to `scale * x`, [-]
    scale : float
        Multiplicative scale applied to `x`, [-]

    Returns
    -------
    f : float
        Value of the rational function at `x`, [-]
    df : float
        First derivative with respect to `x`, [-]
    d2f : float
        Second derivative with respect to `x`, [-]
    d3f : float
        Third derivative with respect to `x`, [-]
    """
    u = offset + scale*x
    f, df, d2f, d3f = pade_and_der3(num_coeffs, den_coeffs, u)
    scale2 = scale*scale
    return f, df*scale, d2f*scale2, d3f*scale2*scale
