"""
desispec.io.table
=================

Utility functions for reading FITS tables
"""

import fitsio
from astropy.table import Table
from .util import addkeys, checkgzip


def get_column_units(filename, ext=None):
    """
    Return the column units from the TUNITnn keywords of a FITS table header

    Args:
        filename (str): full path to input fits file

    Options:
        ext (str or int): EXTNAME or extension number to read; if None,
            use the first HDU with data, matching fitsio.read

    Returns:
        dict of units[COLNAME] for the columns that have non-blank TUNITnn keywords
    """

    filename = checkgzip(filename)
    with fitsio.FITS(filename) as fx:
        if ext is None:
            for i in range(len(fx)):
                if fx[i].has_data():
                    ext = i
                    break
            if ext is None:
                raise IOError(f'No extensions have data in {filename}')
        header = fx[ext].read_header()

    units = dict()
    for i in range(1, header.get('TFIELDS', 0)+1):
        unit_key = f'TUNIT{i}'
        if unit_key in header and header[unit_key].strip() != '':
            units[header[f'TTYPE{i}']] = header[unit_key]

    return units


def read_table(filename, ext=None, rows=None, columns=None):
    """
    Reads a FITS table into an astropy Table, avoiding masked columns

    Args:
        filename (str): full path to input fits file

    Options:
        ext (str or int): EXTNAME or extension number to read
        rows: array/list of rows to read
        columns: array/list of column names to read

    Context: astropy 5.0 Table.read converts NaN and blank strings to
    masked values, which is a pain.  This function reads the file with
    fitsio and then converts to a Table.  Column units are set from the
    TUNITnn keywords, which fitsio does not propagate.
    """

    filename = checkgzip(filename)
    data, header = fitsio.read(filename, ext=ext, header=True, rows=rows, columns=columns)
    table = Table(data)

    # add column units from TUNITnn keywords
    units = get_column_units(filename, ext=ext)
    for colname in table.colnames:
        if colname in units:
            table[colname].unit = units[colname]

    if 'EXTNAME' in header:
        table.meta['EXTNAME'] = header['EXTNAME']

    # add header keywords while not propagating TFORM, BITPIX, etc
    addkeys(table.meta, header)

    return table

