"""Agent harness for microscope digital twins."""
import os as _os

# Parallel episodes open the same read-only HDF5 dataset; HDF5 file locks fail on network shares (errno 11).
_os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')
