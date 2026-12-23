"""
Cooler file reader for Hi-C data.

This module provides functions to read .cool and .mcool files using the cooler library.
"""

import cooler
import numpy as np
from pathlib import Path
from typing import Optional, List, Tuple, Union, Any


def source_identity(path):
    """Avoid hashing multi-gigabyte input maps on every lookup."""
    path = Path(path).resolve()
    stat = path.stat()
    return dict(path=str(path), size=stat.st_size, mtime_ns=stat.st_mtime_ns,
                ctime_ns=stat.st_ctime_ns)


def open_cooler(path, resolution=None):
    """Open a root cooler, multiresolution file, or explicit Cooler URI.

    An explicit resolution must match the selected group's actual bin size.
    Without one, an mcool file selects its finest available fixed resolution.
    """
    if resolution is not None and (
        isinstance(resolution, bool)
        or not isinstance(resolution, (int, np.integer))
        or resolution <= 0
    ):
        raise ValueError("resolution must be a positive integer in base pairs")
    path = str(path)
    if "::" in path:
        clr = cooler.Cooler(path)
    else:
        groups = cooler.fileops.list_coolers(path)
        requested = f"/resolutions/{resolution}"
        if resolution is not None and requested in groups:
            clr = cooler.Cooler(f"{path}::{requested}")
        elif "/" in groups:
            clr = cooler.Cooler(path)
        elif resolution is None:
            candidates = [cooler.Cooler(f"{path}::{group}") for group in groups
                          if group.startswith("/resolutions/")]
            candidates = [candidate for candidate in candidates if candidate.binsize is not None]
            if not candidates:
                raise ValueError(f"No fixed-resolution cooler found in {path}; available groups: {groups}")
            clr = min(candidates, key=lambda candidate: candidate.binsize)
        else:
            raise ValueError(f"Resolution {resolution} is not present in {path}; available groups: {groups}")
    if resolution is not None and clr.binsize != resolution:
        raise ValueError(f"Requested resolution {resolution} differs from cooler binsize {clr.binsize}")
    return clr


class CoolerReader:
    """
    Reader for cooler format files.
    
    Provides a high-level interface for reading Hi-C contact matrices
    from .cool and .mcool files.
    
    Examples
    --------
    >>> reader = CoolerReader("sample.mcool")
    >>> reader.resolutions  # [10000, 25000, 50000, 100000, ...]
    >>> matrix = reader.fetch("chr1", start=1000000, end=2000000)
    >>> reader.info()  # File metadata
    """
    
    def __init__(self, cool_path: str, resolution: Optional[int] = None):
        """
        Initialize CoolerReader.
        
        Parameters
        ----------
        cool_path : str
            Path to .cool or .mcool file
        resolution : int, optional
            Resolution to use for .mcool files. If None, uses the finest resolution.
            An explicit URI selects its own group; a supplied resolution must match.
        """
        self.path = Path(str(cool_path).split("::", 1)[0])
        
        if not self.path.exists():
            raise FileNotFoundError(f"File not found: {cool_path}")
        
        self.clr = open_cooler(cool_path, resolution)
        self.uri = self.clr.uri
        self._resolution = self.clr.binsize
        
    @property
    def is_mcool(self) -> bool:
        """Check if this is a multi-resolution .mcool file."""
        return any(group.startswith('/resolutions/')
                   for group in cooler.fileops.list_coolers(str(self.path)))
    
    @property
    def resolutions(self) -> List[int]:
        """Get list of available resolutions."""
        return list_resolutions(self.path)
    
    @property
    def chromosomes(self) -> List[str]:
        """Get list of chromosome names."""
        return list(self.clr.chromnames)
    
    @property
    def chromsizes(self) -> dict:
        """Get chromosome sizes."""
        return dict(self.clr.chromsizes)
    
    @property
    def binsize(self) -> int:
        """Get current bin size (resolution)."""
        return self.clr.binsize
    
    @property
    def n_bins(self) -> int:
        """Get total number of bins."""
        return len(self.clr.bins()[:])
    
    def fetch(
        self, 
        chrom: str, 
        start: Optional[int] = None, 
        end: Optional[int] = None,
        balance: bool = True,
        sparse: bool = False
    ) -> np.ndarray:
        """
        Fetch matrix for a region.
        
        Parameters
        ----------
        chrom : str
            Chromosome name (e.g., "chr1", "1")
        start : int, optional
            Start position (bp)
        end : int, optional
            End position (bp)
        balance : bool
            Whether to return balanced matrix
        sparse : bool
            Whether to return sparse matrix
            
        Returns
        -------
        matrix : np.ndarray or sparse matrix
            Contact matrix
            
        Examples
        --------
        >>> # Fetch whole chromosome
        >>> matrix = reader.fetch("chr1")
        >>> # Fetch region
        >>> matrix = reader.fetch("chr1", start=1000000, end=2000000)
        """
        # Normalize chromosome name
        chrom = self._normalize_chrom(chrom)
        
        if start is not None and end is not None:
            region = (chrom, start, end)
        else:
            region = chrom
        
        if sparse:
            return self.clr.matrix(balance=balance, sparse=True).fetch(region)
        else:
            return self.clr.matrix(balance=balance, sparse=False).fetch(region)
    
    def fetch_pixels(
        self,
        chrom: str,
        start: Optional[int] = None,
        end: Optional[int] = None
    ) -> Any:
        """
        Fetch pixel (contact) data for a region.
        
        Parameters
        ----------
        chrom : str
            Chromosome name
        start : int, optional
            Start position
        end : int, optional
            End position
            
        Returns
        -------
        pixels : iterator
            Pixel data as DataFrame-compatible iterator
        """
        chrom = self._normalize_chrom(chrom)
        
        if start is not None and end is not None:
            region = (chrom, start, end)
        else:
            region = chrom
        
        return self.clr.pixels().fetch(region)
    
    def get_chrom_length(self, chrom: str) -> int:
        """Get the length of a chromosome."""
        chrom = self._normalize_chrom(chrom)
        return self.clr.chromsizes[chrom]
    
    def info(self) -> dict:
        """
        Get cooler file metadata.
        
        Returns
        -------
        info : dict
            Dictionary containing file metadata
        """
        return self.clr.info
    
    def _normalize_chrom(self, chrom: str) -> str:
        """
        Normalize chromosome name to match cooler file.
        
        Parameters
        ----------
        chrom : str
            Chromosome name (e.g., "chr1", "1", "CHR1")
            
        Returns
        -------
        chrom : str
            Normalized chromosome name
        """
        chrom = chrom.strip()
        chrom_names = self.clr.chromnames
        
        # If already in chromnames, return as is
        if chrom in chrom_names:
            return chrom
        
        # Try adding/removing "chr" prefix
        if chrom.startswith('chr'):
            chrom_no_chr = chrom[3:]
            if chrom_no_chr in chrom_names:
                return chrom_no_chr
        else:
            chrom_with_chr = f'chr{chrom}'
            if chrom_with_chr in chrom_names:
                return chrom_with_chr
        
        raise ValueError(f"Unknown chromosome: {chrom}. Available: {chrom_names}")
    
    def __repr__(self) -> str:
        return f"CoolerReader(path='{self.path}', binsize={self.binsize}, chromosomes={len(self.chromosomes)})"
    
    def __str__(self) -> str:
        return f"""CoolerReader
  Path: {self.path}
  URI: {self.uri}
  Resolution: {self.binsize:,} bp
  Chromosomes: {len(self.chromosomes)}
  Total bins: {self.n_bins:,}
  Is mcool: {self.is_mcool}
"""


def read_cooler(cool_path: str, resolution: Optional[int] = None) -> CoolerReader:
    """
    Read a cooler file and return a CoolerReader.
    
    Parameters
    ----------
    cool_path : str
        Path to .cool or .mcool file
    resolution : int, optional
        Resolution to use for .mcool files
        
    Returns
    -------
    reader : CoolerReader
        Cooler reader instance
        
    Examples
    --------
    >>> reader = read_cooler("sample.mcool", resolution=10000)
    >>> matrix = reader.fetch("chr1", start=1000000, end=2000000)
    """
    return CoolerReader(cool_path, resolution)


def extract_contact_matrix(
    clr: Union[CoolerReader, cooler.Cooler],
    chrom: str,
    balance: bool = False
) -> Tuple[np.ndarray, int]:
    """
    Extract contact matrix for a chromosome.
    
    Parameters
    ----------
    clr : CoolerReader or cooler.Cooler
        Cooler object
    chrom : str
        Chromosome name
        
    balance : bool
        Whether to return balanced matrix
        
    Returns
    -------
    matrix : np.ndarray
        Contact matrix
    chrom_length : int
        Chromosome length
    """
    if isinstance(clr, CoolerReader):
        cooler_obj = clr.clr
        chrom = clr._normalize_chrom(chrom)
    else:
        cooler_obj = clr
    
    chrom_length = cooler_obj.chromsizes[chrom]
    M = cooler_obj.matrix(balance=balance, sparse=False).fetch((chrom, 0, chrom_length))
    
    # Replace NaN with 0
    M[np.isnan(M)] = 0
    
    return M, chrom_length


def list_resolutions(mcool_path: str) -> List[int]:
    """
    List all available resolutions in an .mcool file.
    
    Parameters
    ----------
    mcool_path : str
        Path to .mcool file
        
    Returns
    -------
    resolutions : list
        List of available resolutions
    """
    path = str(mcool_path).split("::", 1)[0]
    groups = cooler.fileops.list_coolers(path)
    resolutions = {cooler.Cooler(f"{path}::{group}").binsize for group in groups}
    return sorted(resolution for resolution in resolutions if resolution is not None)


# Convenience function for quick access
def quick_fetch(
    cool_path: str,
    chrom: str,
    start: Optional[int] = None,
    end: Optional[int] = None,
    resolution: int = 10000,
    balance: bool = True
) -> np.ndarray:
    """
    Quick function to fetch a Hi-C matrix region.
    
    This is a convenience function for common use cases.
    
    Parameters
    ----------
    cool_path : str
        Path to .cool or .mcool file
    chrom : str
        Chromosome name
    start : int, optional
        Start position
    end : int, optional
        End position
    resolution : int
        Resolution for .mcool files
    balance : bool
        Whether to return balanced matrix
        
    Returns
    -------
    matrix : np.ndarray
        Contact matrix
        
    Examples
    --------
    >>> matrix = quick_fetch("sample.mcool", "chr1", 1000000, 2000000)
    """
    reader = CoolerReader(cool_path, resolution=resolution)
    return reader.fetch(chrom, start, end, balance=balance)
