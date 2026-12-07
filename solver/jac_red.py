#! /usr/bin/env python

import sys
import numpy as np
from scipy.sparse import coo_matrix


class domain_reduction(object):
    """
    Restricts a matrix/vector to a spatial subdomain defined by
    [xmin, xmax] x [zmin, zmax].

    Optimised version: all O(n) Python loops replaced with vectorised
    numpy operations; matrix reduction uses direct index slicing instead
    of two full sparse matrix multiplications.
    """

    def __init__(self, zmin, zmax, xmin, xmax):
        super(domain_reduction, self).__init__()
        self.zmin = zmin
        self.zmax = zmax
        self.xmin = xmin
        self.xmax = xmax
        # kept_idx  : indices of DOFs inside the subdomain (sorted)
        # reorder   : full permutation index array (inside first, outside after)
        self.kept_idx = None
        self.reorder  = None
        self.m        = None   # number of DOFs inside subdomain

    def create_Pmatrix(self, coords):
        """
        Build the index arrays that define the subdomain restriction.

        Instead of constructing an explicit permutation matrix and storing
        PO / POT (which cost memory and require two O(nnz) sparse multiplies
        in reduce_matrix), we store only the integer index arrays and use
        direct CSR row/column slicing.

        Parameters
        ----------
        coords : ndarray, shape (nvar, ndim)
            Coordinate array as returned by read_coordinates.
            coords[:, 0] = x,  coords[:, 1] = z
        """
        nvar = coords.shape[0]

        # ── Vectorised mask — replaces the Python for-loop ────────────────
        x = coords[:, 0]
        z = coords[:, 1]
        inside = (x > self.xmin) & (x < self.xmax) & \
                 (z > self.zmin) & (z < self.zmax)

        # Indices of DOFs inside and outside the subdomain
        self.kept_idx = np.where(inside)[0]          # shape (m,)
        outside_idx   = np.where(~inside)[0]         # shape (nvar-m,)

        # Full permutation order: inside first, then outside
        # (kept for reduce_vector compatibility)
        self.reorder = np.concatenate([self.kept_idx, outside_idx])

        self.m = int(self.kept_idx.size)
        print(' New dim = ', self.m, ' Current dim = ', nvar)
        print('')

    def reduce_matrix(self, A):
        """
        Extract the submatrix of A corresponding to the subdomain DOFs.

        Uses direct CSR row slicing followed by CSC column slicing — much
        faster than two full sparse matrix multiplications (PO * A * POT).

        Parameters
        ----------
        A : scipy sparse matrix (any format)

        Returns
        -------
        scipy.sparse.csr_matrix of shape (m, m)
        """
        idx = self.kept_idx
        # Row slicing is O(m + nnz_selected) on CSR
        # Column slicing is O(m + nnz_selected) on CSC
        return A.tocsr()[idx, :].tocsc()[:, idx].tocsr()

    def reduce_vector(self, V):
        """
        Return only the entries of V corresponding to subdomain DOFs.

        Parameters
        ----------
        V : 1-D array of length nvar

        Returns
        -------
        1-D array of length m
        """
        return np.asarray(V)[self.kept_idx]

def pin_inactive_dofs(A, mass=None, kappa_factor=1.0e6):
    """
    Impose a homogeneous Dirichlet condition on the DOFs without dynamics.

    A DOF whose row is empty (its equation is dq/dt = 0) or whose column is
    empty (it influences no equation, e.g. a node reset by a boundary
    condition when the Jacobian is computed by finite differences) gives an
    exactly zero eigenvalue. That pole at omega = 0 makes the resolvent gain
    grow as 1/omega^2 and hides any physical peak, and it pollutes the
    spectrum near the origin. The physical perturbation of such a DOF is 0.

    The diagonal entry of each inactive DOF (always 0 in the matrix, since
    its row or column is empty) is set to -kappa*m_j, so its eigenvalue
    moves to -kappa, far from the spectrum of interest, and its response to
    any forcing is O(1/kappa). Rows, columns and DOF numbering are kept, so
    domain reduction, the forcing matrix and the output are unchanged.

    Parameters
    ----------
    A            : scipy sparse matrix (n x n), already scaled and signed
    mass         : diagonal of M (length n) for the generalised problem
                   A x = sigma M x; None for the standard problem (M = I)
    kappa_factor : kappa = kappa_factor * max_ij |A_ij| / m_i

    Returns
    -------
    A (csr, modified), n_empty_rows, n_empty_cols, n_pinned, kappa
    """
    from scipy.sparse import diags
    A = A.tocsr()
    n = A.shape[0]
    empty_rows = np.diff(A.indptr) == 0
    empty_cols = np.bincount(A.indices, minlength=n) == 0
    inactive = empty_rows | empty_cols
    m = np.ones(n) if mass is None else np.asarray(mass).real
    if not inactive.any():
        return A, 0, 0, 0, 0.0
    rowscale = np.repeat(1.0 / m, np.diff(A.indptr))
    scale = float(np.max(np.abs(A.data) * rowscale)) if A.nnz else 1.0
    kappa = kappa_factor * max(scale, 1.0)
    d = np.zeros(n, dtype=A.dtype)
    d[inactive] = -kappa * m[inactive]
    A = (A + diags(d, 0, shape=(n, n), format='csr')).tocsr()
    return (A, int(empty_rows.sum()), int(empty_cols.sum()),
            int(inactive.sum()), kappa)
