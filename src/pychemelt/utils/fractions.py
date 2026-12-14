"""
This module contains helper functions to obtain the amount of folded/intermediate/unfolded (etc.) protein
Author: Osvaldo Burastero
"""

import numpy as np

from .math import (
    solve_one_root_quadratic,
    solve_one_root_depressed_cubic,
)

__all__ = [
    "fn_two_state_monomer",
    "fu_two_state_dimer",
    "fu_two_state_trimer",
    "fu_two_state_tetramer",
    "fi_three_state_tetramer_monomeric_intermediate",
    "fi_three_state_dimer_monomeric_intermediate",
    "fu_three_state_dimer_dimeric_intermediate",
    "fi_three_state_dimer_dimeric_intermediate",
    "fi_three_state_trimer_monomeric_intermediate",
    "fu_three_state_trimer_trimeric_intermediate",
    "fi_three_state_trimer_trimeric_intermediate",
]

def fn_two_state_monomer(K):
    """
    Given the equilibrium constant K of N <-> U, return the fraction of folded protein.

    Parameters
    ----------
    K : float
        Equilibrium constant of the reaction N <-> U

    Returns
    -------
    float
        Fraction of folded protein
    """
    return (1/(1 + K))

def fu_two_state_dimer(K,C):
    '''
    Given the equilibrium constant K, of N2 <-> 2U, 
    and the concentration of dimer equivalent C, return the fraction of unfolded protein

    Parameters
    ----------
    K : float
        Equilibrium constant of the reaction N2 <-> 2U
    C : float
        Total concentration of the protein in dimer equivalents

    Returns
    -------
    float
        Fraction of unfolded protein
    '''

    return solve_one_root_quadratic(4*C, K, -K)

def fu_two_state_trimer(K,C):
    '''
    Given the equilibrium constant K, of N3 <-> 3U, 
    and the concentration of trimer equivalent C, return the fraction of unfolded protein

    Parameters
    ----------
    K : float
        Equilibrium constant of the reaction N3 <-> 3U
    C : float
        Total concentration of the protein in trimer equivalents

    Returns
    -------
    float
        Fraction of unfolded protein
    '''

    p = K/27/np.square(C)
    return solve_one_root_depressed_cubic(p,-p)

# Previous closed-form solutions, retained for comparison with the scaled solver.
"""
def fu_two_state_tetramer(K,C):
    '''
    Given the equilibrium constant K, of N4 <-> 4U,
    and the concentration of tetramer equivalent C, return the fraction of folded protein

    Parameters
    ----------
    K : float
        Equilibrium constant of the reaction N4 <-> 4U
    C : float
        Total concentration of the protein in tetramer equivalents

    Returns
    -------
    float
        Fraction of unfolded protein
    '''

    C_cubed = np.power(C, 3)
    D = K / 256 / C_cubed
    E = -D

    b = D  # A = 1, so b = D/A = D
    c = E  # c = E/A = E

    P = -c
    b_sq = np.square(b)
    Q = -b_sq / 8

    Q_sq = np.square(Q)
    P_cubed = np.power(P, 3)
    R = -Q / 2 + np.sqrt(Q_sq / 4 + P_cubed / 27)

    U = np.cbrt(R)
    y = U - P / (3 * U)
    W = np.sqrt(2 * y)

    two_y = 2 * y
    x4 = 0.5 * (-W + np.sqrt(-(two_y - 2 * b / W)))

    x4_sel = np.logical_and(np.greater(x4, 0), np.less(x4, 1.01))

    fu = x4_sel * np.nan_to_num(x4, nan=0.0)

    return fu

def fi_three_state_tetramer_monomeric_intermediate(K1,K2,Ct):
    '''
    Given the equilibrium constant K1, of N4 <-> 4I, K2, of I <-> U,
    and the concentration of tetramer equivalent Ct, return the fraction of intermediate
    '''

    Pt = Ct * 4
    Pt_cubed = np.power(Pt, 3)

    A = 4 * Pt_cubed / K1
    D = 1 + K2
    E = -1

    b = D / A
    c = E / A

    P = -c
    b_sq = np.square(b)
    Q = -b_sq / 8

    Q_sq = np.square(Q)
    P_cubed = np.power(P, 3)
    R = -Q / 2 + np.sqrt(Q_sq / 4 + P_cubed / 27)

    U = np.cbrt(R)
    y = U - P / (3 * U)
    W = np.sqrt(2 * y)

    two_y = 2 * y
    x4 = 0.5 * (-W + np.sqrt(-(two_y - 2 * b / W)))

    x4_sel = np.logical_and(np.logical_and(np.greater(x4, 0), np.less(x4, 1.01)), np.less(W, 1e10))

    fi = x4_sel * np.nan_to_num(x4, nan=0.0)

    return fi
"""

def _tetramer_fraction(K, C, linear):
    """Solve 256 C³ x⁴ / K + linear x = 1 for the nonnegative fraction.

    Scale by the smaller of the roots for the two terms in isolation.
    In the scaled equation a y⁴ + b y = 1, both coefficients are in
    [0, 1] and one is 1. Newton iteration from the upper bound y = 1
    then converges without subtracting nearly equal radical terms.
    """
    quartic_limit = np.power(K, 0.25) / (4 * np.power(C, 0.75))
    linear_limit = 1.0 / linear
    scale = np.minimum(quartic_limit, linear_limit)
    # The K = 0 limit is x = 0 with a = 1.
    a = np.divide(scale, quartic_limit, out=np.ones_like(scale), where=quartic_limit > 0) ** 4
    b = scale * linear
    y = 1.0
    for _ in range(6):
        term = a * y * y * y
        y = (1 + 3 * term * y) / (4 * term + b)
    return scale * y


def fu_two_state_tetramer(K, C):
    """Unfolded fraction for N4 ⇔ 4U.

    K is the dissociation equilibrium constant and C is total protein
    concentration in tetramer equivalents. With [U] = 4 C x and
    [N4] = C (1 - x), mass action gives 256 C³ x⁴ = K (1 - x).
    """
    return _tetramer_fraction(K, C, 1.0)


def fi_three_state_tetramer_monomeric_intermediate(K1, K2, Ct):
    """Intermediate fraction for N4 ⇔ 4I ⇔ 4U.

    K1 and K2 are the equilibrium constants for dissociation and
    unfolding. At total concentration Ct in tetramer equivalents,
    the native fraction is 1 - (1 + K2) x for intermediate fraction x.
    """
    return _tetramer_fraction(K1, Ct, 1.0 + K2)


def fi_three_state_dimer_monomeric_intermediate(K1,K2,C):
    '''
    Given the equilibrium constant K1, of N2 <-> 2I, K2, of 2I <-> 2U
    and the concentration of dimer equivalent C, return the fraction of intermediate
    '''
    return solve_one_root_quadratic(4*C,K1*(1+K2),-K1)

def fu_three_state_dimer_dimeric_intermediate(K1,K2,C):
    '''
    Given the equilibrium constant K1, of N2 <-> I2, K2, of I2 <-> 2U
    and the concentration of dimer equivalent C, return the fraction of unfolded protein
    '''
    return solve_one_root_quadratic(4*C*(1+K1), K1*K2, -K1*K2)

def fi_three_state_dimer_dimeric_intermediate(fu,K2,C):
    '''
    Given the fraction of unfolded protein fu, the equilibrium constant K2, of I2 <-> 2U,
    and the concentration of dimer equivalent C, return the fraction of intermediate
    '''
    return 4*np.square(fu)*C/K2

def fi_three_state_trimer_monomeric_intermediate(K1,K2,C):
    '''
    Given the equilibrium constant K1, of N3 <-> 3I, K2, of 3I <-> 3U
    and the concentration of trimer equivalent C, return the fraction of unfolded protein
    '''
    p = K1*(1+K2)/27/np.square(C)
    q = -K1/27/np.square(C)

    return solve_one_root_depressed_cubic(p,q)

def fu_three_state_trimer_trimeric_intermediate(K1,K2,C):
    '''
    Given the equilibrium constant K1, of N3 <-> I3, K2, of I3 <-> 3U
    and the concentration of trimer equivalent C, return the fraction of unfolded protein
    '''
    p = K1*K2 / (27*np.square(C)*(1+K1))
    q = -p

    return solve_one_root_depressed_cubic(p,q)

def fi_three_state_trimer_trimeric_intermediate(fu,K2,C):
    '''
    Given the fraction of unfolded protein fu, the equilibrium constant K2, of I3 <-> 3U,
    and the concentration of trimer equivalent C, return the fraction of intermediate
    '''
    return 27*np.square(C)*(np.power(fu, 3)) / K2