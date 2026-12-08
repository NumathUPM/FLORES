#! /usr/bin/env python

from netCDF4 import Dataset
import numpy as np
from scipy.sparse import csr_matrix, csc_matrix
import sys,os

## ================================================================= ##

def opendualgrid(duafile):
    """Opens a netCDF TAU jacobian matrix, and stores it into a CSR matrix."""
    dua = Dataset(duafile)
    dua.set_auto_mask(False)
    npoints = dua.dimensions['nallpoints'].size
    
    # Reading local_id
    local_id = np.zeros(npoints)
    local_id[:] = dua.variables['local_id'][:]
    dua.close()
    return local_id

# -------------------------------------------------------------------- #

def openjacobian(jacfile):
    """Opens a netCDF TAU jacobian matrix, and stores it into a CSR matrix."""
    jac = Dataset(jacfile)
    nnz = jac.dimensions['nnz'].size
    n   = jac.dimensions['nvars'].size - 1
    neq = jac.dimensions['neq'].size

    # Reading and index correction (from Fortran to C)
    row_ptr = jac.variables['row_ptr'][:] - 1
    col_ind = jac.variables['col_ind'][:] - 1
    data = jac.variables['data'][:]
    jac.close()
    mjac = csr_matrix((data, col_ind, row_ptr), shape=(n,n))
    mjac.eliminate_zeros()
    return mjac, neq

def _import_h5py():
    """h5py is only needed for SOD2D input; import it lazily so that TAU
    users do not need it installed."""
    try:
        import h5py
    except ImportError:
        raise ImportError('Reading SOD2D files requires h5py '
                          '(pip install h5py)')
    return h5py


def _sod2d_neq(n, numpoints):
    """Number of equations = degrees of freedom / number of nodes."""
    if numpoints == 0 or n % numpoints != 0:
        raise ValueError('SOD2D Jacobian size ({0}) is not a multiple of the '
                         'number of nodes ({1})'.format(n, numpoints))
    return n // numpoints


def _natural_key(path):
    """Sort key that orders 'file_2.hdf' before 'file_10.hdf'."""
    import re
    return [int(t) if t.isdigit() else t
            for t in re.split(r'(\d+)', os.path.basename(path))]


def open_sod2d_jacobian(input_path, jacfile):
    """
    Read a SOD2D Jacobian (WIP HDF5 format) and return it as CSR.

    Datasets: col_ptr, row_ind, values (CSC, 0-based) and node_coords.
    If input_path contains more than one .hdf file, they are read as a
    "split parallel" Jacobian (see open_split_sod2d_jacobian).
    """
    h5py = _import_h5py()

    hdfs_in_path = [x for x in os.listdir(input_path) if x.endswith(".hdf")]
    if len(hdfs_in_path) > 1:
        print(" Detected multiple SOD2D hdfs, reading as split Jacobian...")
        return open_split_sod2d_jacobian(input_path)
    if not os.path.isfile(jacfile) and len(hdfs_in_path) == 1:
        jacfile = os.path.join(input_path, hdfs_in_path[0])

    with h5py.File(jacfile, 'r') as f:
        col_ptr = np.array(f['col_ptr'][:], dtype=np.int32)
        row_ind = np.array(f['row_ind'][:], dtype=np.int32)
        values  = np.array(f['values'][:],  dtype=np.float64)
        numpoints = f['node_coords'].shape[0]

    n   = len(col_ptr) - 1
    neq = _sod2d_neq(n, numpoints)

    mjac = csc_matrix((values, row_ind, col_ptr), shape=(n, n))
    mjac = mjac.tocsr()
    mjac.eliminate_zeros()

    return mjac, neq


def open_split_sod2d_jacobian(input_path):
    """
    Read a SOD2D Jacobian written in the "split parallel" format, where
    each .hdf file in input_path holds a block of consecutive columns
    (one file per SOD2D rank). Files are concatenated in natural order of
    their names (rank number), zeros in each col_ptr are discarded.
    """
    h5py = _import_h5py()

    sorted_files = sorted([os.path.join(input_path, x)
                           for x in os.listdir(input_path)
                           if x.endswith(".hdf")], key=_natural_key)

    nnz = 0
    num_cols = 0
    for jacfile in sorted_files:
        with h5py.File(jacfile, 'r') as f:
            col_ptr_with_zeros = np.array(f['col_ptr'], dtype=np.int32)
            nnz += f['values'].shape[0]
        num_cols += len(filter_col_ptr(col_ptr_with_zeros))

    col_ptr = np.zeros(num_cols + 1, dtype=np.int32)
    row_ind = np.zeros(int(nnz),     dtype=np.int32)
    values  = np.zeros(int(nnz),     dtype=np.float64)

    previous_col = 0
    previous_nnz = 0
    numpoints = None
    for jacfile in sorted_files:
        with h5py.File(jacfile, 'r') as f:
            current_col_ptr_with_zeros = np.array(f['col_ptr'], dtype=np.int32)
            current_filtered_col_ptr = filter_col_ptr(current_col_ptr_with_zeros)

            current_nnz = previous_nnz + current_filtered_col_ptr[-1]
            current_col = previous_col + len(current_filtered_col_ptr)
            col_ptr[previous_col+1:current_col+1] = previous_nnz + current_filtered_col_ptr
            row_ind[previous_nnz:current_nnz] = f['row_ind'][:]
            values[previous_nnz:current_nnz]  = f['values'][:]
            # node coords are currently the same in every file of the split
            if numpoints is None:
                numpoints = f['node_coords'].shape[0]

        previous_col = current_col
        previous_nnz = current_nnz

    print(" Got a nnz total of {0} which should match size of row_ind, "
          "which is {1}".format(col_ptr[-1], len(row_ind)))

    n   = len(col_ptr) - 1
    neq = _sod2d_neq(n, numpoints)

    mjac = csc_matrix((values, row_ind, col_ptr), shape=(n, n))
    mjac = mjac.tocsr()
    mjac.eliminate_zeros()

    return mjac, neq


_SOD2D_JAC_DATASETS = ('col_ptr', 'row_ind', 'values', 'node_coords')


def _sod2d_hdf_files(input_path, jacfile):
    """The .hdf files of the Jacobian: all of them (split format) or one."""
    hdfs = sorted([os.path.join(input_path, x) for x in os.listdir(input_path)
                   if x.endswith('.hdf')], key=_natural_key)
    if len(hdfs) > 1:
        return hdfs
    if os.path.isfile(jacfile):
        return [jacfile]
    return hdfs


def read_sod2d_mass(input_path, jacfile, n, neq, dataset=None):
    """
    Read the (lumped, diagonal) mass matrix stored in the SOD2D Jacobian
    file(s) and return its diagonal per DOF (length n).

    SOD2D exports the Jacobian dR/dq without dividing by the mass, so the
    eigenvalue problem is the generalised one  J q = sigma M q.

    dataset : name of the HDF5 dataset holding the mass. If None, 'vols'
              is used (the name SOD2D writes: one nodal volume/mass per
              node); if there is no 'vols', it is detected: the 1-D
              datasets other than col_ptr / row_ind / values / node_coords
              whose length is the number of nodes (n / neq, nodal mass,
              repeated neq times) or of DOFs (n).

    Split format (several .hdf files): the dataset is read from every file.
    If all files hold the same array it is used as is; if each file holds
    only its own entries (the others are zero) they are summed.
    """
    h5py = _import_h5py()
    files = _sod2d_hdf_files(input_path, jacfile)
    numpoints = n // neq

    with h5py.File(files[0], 'r') as f:
        available = {k: f[k].shape for k in f.keys()
                     if isinstance(f[k], h5py.Dataset)}
    if dataset is None and 'vols' in available:
        dataset = 'vols'
    if dataset is None:
        cands = [k for k, shp in available.items()
                 if k not in _SOD2D_JAC_DATASETS
                 and int(np.prod(shp)) in (numpoints, n)
                 and sum(d > 1 for d in shp) <= 1]
        if len(cands) != 1:
            raise ValueError(
                'Cannot identify the mass matrix in the SOD2D file {0}: {1} '
                'candidate(s) {2}. Datasets in the file (name: shape): {3}. '
                'Set [io] sod2d_mass_dataset to the right name.'.format(
                    files[0], len(cands), cands, available))
        dataset = cands[0]
    elif dataset not in available:
        raise ValueError('Dataset {0!r} not found in {1}. Datasets in the file '
                         '(name: shape): {2}'.format(dataset, files[0], available))

    arrays = []
    for fn in files:
        with h5py.File(fn, 'r') as f:
            arrays.append(np.asarray(f[dataset][:], dtype=np.float64).ravel())
    if any(a.size != arrays[0].size for a in arrays):
        raise ValueError('Dataset {0!r} has different sizes in the split '
                         'files'.format(dataset))
    if all(np.array_equal(a, arrays[0]) for a in arrays):
        mass = arrays[0]
    else:
        nz = np.array([a != 0 for a in arrays])
        if (nz.sum(axis=0) > 1).any():
            raise ValueError('Dataset {0!r} differs between the split files and '
                             'their non-zero entries overlap: cannot assemble '
                             'the mass matrix'.format(dataset))
        mass = np.sum(arrays, axis=0)

    if mass.size == numpoints:
        mass = np.repeat(mass, neq)
    elif mass.size != n:
        raise ValueError('Mass dataset {0!r} has {1} entries; expected {2} '
                         '(nodes) or {3} (DOFs)'.format(dataset, mass.size,
                                                        numpoints, n))
    if not np.all(mass > 0):
        raise ValueError('Mass dataset {0!r} has {1} non-positive entries'
                         .format(dataset, int(np.sum(mass <= 0))))
    print(' SOD2D mass matrix: dataset {0!r} ({1} entries), min {2:.4e}, '
          'max {3:.4e}'.format(dataset, mass.size, mass.min(), mass.max()))
    return mass


def jacobian_mass_scaling_slope(A, mass, neq):
    """
    Slope of log(row size of A) versus log(nodal mass), used to tell whether
    a Jacobian is already divided by the mass matrix.

    A residual integrated over the control volume (not divided) has entries
    ~ vol/h, growing with the node size: slope >= 0. A Jacobian already
    divided by the mass, M^-1 dR/dq, has entries ~ 1/h (convection) to
    1/h^2 (diffusion), larger in small cells: slope between about -0.5 and
    -1 (vol ~ h^2 on a one-layer mesh).

    A    : scipy sparse matrix (n x n)
    mass : diagonal of M per DOF (length n)
    Returns the slope (float), or nan if it cannot be computed.
    """
    A = A.tocsr()
    n = A.shape[0]
    rows = np.repeat(np.arange(n), np.diff(A.indptr))
    rowsum = np.bincount(rows, weights=np.abs(A.data), minlength=n)
    nn = n // neq
    q = rowsum[:nn * neq].reshape(nn, neq).mean(axis=1)
    v = np.asarray(mass).real[:nn * neq:neq]
    ok = (q > 0) & (v > 0)
    if ok.sum() < 10 or np.ptp(np.log(v[ok])) < 1e-6:
        return float('nan')
    return float(np.polyfit(np.log(v[ok]), np.log(q[ok]), 1)[0])


def filter_col_ptr(initial_col_ptr):
    """Drop the zero entries of a per-file col_ptr (columns not stored
    in that file, and the leading 0)."""
    return initial_col_ptr[initial_col_ptr != 0]

# -------------------------------------------------------------------- #

def openqe(jacfile):
    """Opens a netCDF TAU jacobian matrix, and stores it into a CSR matrix."""
    jac = Dataset(jacfile)
    nnz = jac.dimensions['nnz'].size
    n   = jac.dimensions['nvars'].size - 1
    neq = jac.dimensions['neq'].size

    # Reading and index correction (from Fortran to C)
    row_ptr = jac.variables['row_ptr'][:]
    col_ind = jac.variables['col_ind'][:]
    data = jac.variables['data'][:]
    jac.close()
    mjac = csr_matrix((data, col_ind, row_ptr), shape=(n,n))
    # mjac.eliminate_zeros()
    return mjac, neq

# -------------------------------------------------------------------- #

def _interleave(fields, neq, dtype):
    """Interleave per-point arrays [rho, u, w, e, (t1, t2)] into a flat
    node-major vector of length gridpoints*neq."""
    gridpoints = len(fields[0])
    q = np.zeros(gridpoints*neq, dtype=dtype)
    for k in range(neq):
        q[k::neq] = fields[k]
    return q

# -------------------------------------------------------------------- #

def openegvec(modefile, neq):
    """Opens a global mode from zTAUev and stores it into a 1D array."""
    mode = Dataset(modefile)
    gridpoints = mode.dimensions['no_of_points'].size // 2
    v = mode.variables
    fields = [v[name][:gridpoints] + 1j*v[name+'_i'][:gridpoints]
              for name in ('rho', 'u', 'w', 'e')]
    if neq > 4:
        fields += [v[name][:gridpoints] + 1j*v[name+'_i'][:gridpoints]
                   for name in ('turb1', 'turb2')]
    gid = v['global_id'][:]
    mode.close()
    return _interleave(fields, neq, 'c16'), gid

# -------------------------------------------------------------------- #

def openresidual(resfile, neq):
    """Opens a residuals file from TAU and stores it into a 1D array."""
    mode = Dataset(resfile)
    gridpoints = mode.dimensions['no_of_points'].size // 2
    v = mode.variables
    names = ['density_residual', 'x-velocity_residual',
             'z-velocity_residual', 'energy_residual']
    if neq > 4:
        names += ['k_residual', 'omega_residual']
    fields = [v[name][:gridpoints] for name in names]
    mode.close()
    return _interleave(fields, neq, 'f8')

# -------------------------------------------------------------------- #

def openbflow(resfile, neq):
    """Opens a base-flow solution file from TAU and stores it into a 1D array."""
    mode = Dataset(resfile)
    gridpoints = mode.dimensions['no_of_points'].size // 2
    v = mode.variables
    names = ['density', 'x_velocity', 'z_velocity', 'pressure']
    if neq > 4:
        names += ['turb_kinetic_energy', 'turb_omega']
    fields = [v[name][:gridpoints] for name in names]
    gid = v['global_id'][:]
    mode.close()
    return _interleave(fields, neq, 'f8'), gid

# -------------------------------------------------------------------- #

def read_coordinates(coordfile, rlength, beta):
    """Read coordinates from TAU coo file.

    Optimised version: uses numpy.loadtxt (C-level parser) instead of
    Python-level readlines/map/list-comprehension, and replaces all
    O(n) Python loops with vectorised numpy operations.

    Speedup vs original: typically 10-50x for large meshes.
    """
    print(' READING COORDINATES FROM COORD FILE: ', coordfile)

    # ── Read header (first line) and data in one C-level call ────────────
    with open(coordfile) as f:
        ndof, ndim = f.readline().split()   # header: total_rows  n_dims

    # numpy.loadtxt is implemented in C and is 10-50x faster than
    # Python-level readlines + map(float, ...) for large files.
    data = np.loadtxt(coordfile, dtype=np.float64, skiprows=1)
    data *= rlength   # scale with reference length

    # ── Detect neq: count leading duplicate coordinate rows ──────────────
    # Vectorised: compare all rows against row 0 simultaneously,
    # find first row that differs — no Python loop needed.
    matches = np.all(data == data[0, :], axis=1)   # bool array
    # argmin returns index of first False (first non-matching row)
    first_diff = int(np.argmin(matches))
    neq = first_diff if first_diff > 0 else 1
    print(' Number of equations in coordinates file = ', neq)

    if beta == 0.0:
        return data

    # ── beta != 0: deduplicate and expand to neq+1 equations ─────────────
    print(' Correcting number of equations in coordinates file...')

    # Extract one row per grid point (every neq-th row starting at 0)
    coord = data[::neq, :]                          # shape (gridpoints, ndim)

    # Expand: each grid point repeated (neq+1) times — pure numpy, no loop
    new_data = np.repeat(coord, neq + 1, axis=0)   # shape (gridpoints*(neq+1), ndim)

    return new_data

def check_input_files(simulator, input_path, jacfile, volfile=None,
                      coofile=None):
    """
    Check up front that the input directory and files exist, so a typo in the
    control file fails immediately with a clear message (on every rank)
    instead of deep inside the reading routines.
    """
    if not os.path.isdir(input_path):
        raise FileNotFoundError(
            "input_path '{0}' does not exist (current directory: {1}). "
            "Check [io] input_path in the control file.".format(
                input_path, os.getcwd()))
    if simulator == 'sod2d':
        hdfs = [x for x in os.listdir(input_path) if x.endswith('.hdf')]
        if not os.path.isfile(jacfile) and not hdfs:
            raise FileNotFoundError(
                "No SOD2D Jacobian: '{0}' does not exist and there are no "
                ".hdf files in '{1}'.".format(jacfile, input_path))
    else:
        if os.path.isfile(jacfile) and _is_sod2d_jacobian(jacfile):
            raise ValueError(
                "'{0}' is a SOD2D Jacobian (HDF5 with col_ptr/row_ind/values), "
                "but the control file selects TAU input. Add 'simulator = sod2d' "
                "to the [io] section.".format(jacfile))
        missing = [f for f in (jacfile, volfile, coofile)
                   if f is not None and not os.path.isfile(f)]
        if missing:
            raise FileNotFoundError(
                "Input file(s) not found: " + ", ".join(missing))


def _is_sod2d_jacobian(path):
    """True if path is an HDF5 file with the datasets of a SOD2D Jacobian.
    TAU Jacobians are NetCDF (classic, or NetCDF-4 without those datasets)."""
    try:
        with open(path, 'rb') as fh:
            if fh.read(8) != b'\x89HDF\r\n\x1a\n':
                return False
        import h5py
        with h5py.File(path, 'r') as f:
            return all(k in f for k in ('col_ptr', 'row_ind', 'values'))
    except Exception:
        return False


def find_sod2d_coord_file(coordfile, jacfile, input_path):
    """
    Return the HDF5 file holding the SOD2D node coordinates (dataset
    node_coords). coord_file is used if it is an HDF5 file; otherwise (e.g.
    the default samg.matrix.coo, a text file) fall back to the Jacobian file
    and then to the first .hdf file in input_path.
    """
    h5py = _import_h5py()
    candidates = [coordfile, jacfile]
    if os.path.isdir(input_path):
        candidates += [os.path.join(input_path, x)
                       for x in sorted(os.listdir(input_path), key=_natural_key)
                       if x.endswith('.hdf')]
    for c in candidates:
        if os.path.isfile(c) and h5py.is_hdf5(c):
            if c != coordfile:
                print(" coord_file '{0}' is not an HDF5 file: reading the SOD2D "
                      "coordinates from '{1}' instead".format(coordfile, c))
            return c
    raise FileNotFoundError(
        "No HDF5 file with the SOD2D node coordinates found. Set coord_file to "
        "a .hdf file of the Jacobian (dataset node_coords); tried: "
        + ", ".join(candidates))


def read_sod2d_coordinates(coordfile, rlength, beta, neq=5):
    """
    Read node coordinates from a SOD2D HDF5 file (dataset node_coords)
    and repeat each row neq times, so that there is one row per DOF as in
    the TAU .coo file. Columns: x, y, z.
    """
    h5py = _import_h5py()
    print(' READING COORDINATES FROM SOD2D OUTPUT FILE: ', coordfile)

    with h5py.File(coordfile, 'r') as f:
        coords = np.array(f['node_coords'][:], dtype=np.float64)
    coords *= rlength

    return np.repeat(coords, neq, axis=0)     # shape (gridpoints*neq, ndim)

def dump_sod2d_coordinates(filename: str, coords: np.ndarray, neq: int, kept_idx = None):
    """
    Dump the coords read from SOD2D to an output file matching the
    .coo format from TAU

    This makes visualisation easier later
    """
    print(' DUMPING SOD2D COORDS TO FILE: ', filename)
    if(type(kept_idx) is np.ndarray):
        new_coords = coords[kept_idx,:]
    else:
        new_coords = coords
    with open(filename,"w") as f:
        coords_shape = np.shape(new_coords)
        f.write(f"{coords_shape[0]} {coords_shape[1]} \n")
        for i in range(0, coords_shape[0]):
            f.write(f"{new_coords[i,0]} {new_coords[i,1]} {new_coords[i,2]} \n")


# -------------------------------------------------------------------- #

def opensensitivity(sensfile, neq):
    """Opens a sensitivity file and stores it into a 1D array."""
    mode = Dataset(sensfile)
    gridpoints = mode.dimensions['no_of_points'].size // 2
    v = mode.variables
    fields = [v[name][:gridpoints] + 1j*v[name+'_i'][:gridpoints]
              for name in ('rho', 'u', 'w', 'e')]
    if neq > 4:
        fields += [v[name][:gridpoints] + 1j*v[name+'_i'][:gridpoints]
                   for name in ('t1', 't2')]
    mode.close()
    return _interleave(fields, neq, 'c16')

# -------------------------------------------------------------------- #