"""
desispec.io.util
================

Utility functions for desispec IO.
"""
import os
import glob
import re
import time
import datetime
import subprocess
import warnings
import gzip
import shutil
import fitsio
import astropy.io
import numpy as np
from astropy.table import Table
from desiutil.log import get_logger

from desispec.util import parse_int_args

def checkgzip(filename, readonly=True):
    """
    Check for existence of filename, with or without .gz extension

    Args:
        filename (str): filename to check for

   Options:
        readonly: If False, raises IOError if alternative file exists (.gz or not), default is True

    Returns path of existing file without or without .gz,
    or raises FileNotFoundError if neither exists
    """
    if os.path.exists(filename):
        return filename

    if filename.endswith('.gz'):
        altfilename = filename[0:-3]
    else:
        altfilename = filename + '.gz'

    if os.path.exists(altfilename):
        if not readonly :
            raise IOError(f'Requested {filename} but {altfilename} exists. Either change code to set argument readonly=True in call to checkgzip (possibly via call to findfile), or remove {altfilename}, or change request, or check env. variable DESI_COMPRESSION')
        return altfilename
    else:
        raise FileNotFoundError(f'Neither {filename} nor {altfilename}')

def iterfiles(root, prefix, suffix=None):
    '''
    Returns iterator over files starting with `prefix` found under `root` dir
    Optionally also check if filename ends with `suffix`
    '''
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        for filename in filenames:
            if filename.startswith(prefix):
                if suffix is None or filename.endswith(suffix):
                    yield os.path.join(dirpath, filename)

def header2wave(header):
    """Converts header keywords into a wavelength grid.

    returns wave = CRVAL1 + range(NAXIS1)*CDELT1

    if LOGLAM keyword is present and true/non-zero, returns 10**wave
    """
    w = header['CRVAL1'] + np.arange(header['NAXIS1'])*header['CDELT1']
    if 'LOGLAM' in header and header['LOGLAM']:
        w = 10**w

    return w

def fitsheader(header):
    """Convert header into astropy.io.fits.Header object.

    header can be:
      - None: return a blank Header
      - list of (key, value) or (key, (value,comment)) entries
      - dict d[key] -> value or (value, comment)
      - Header: just return it unchanged

    Returns fits.Header object
    """
    if header is None:
        return astropy.io.fits.Header()

    if isinstance(header, list):
        hdr = astropy.io.fits.Header()
        for key, value in header:
            hdr[key] = value

        return hdr

    if isinstance(header, dict):
        hdr = astropy.io.fits.Header()
        for key, value in header.items():
            hdr[key] = value
        return hdr

    if isinstance(header, fitsio.FITSHDR):
        hdr = astropy.io.fits.Header()
        for key in header.keys():
            value = header.get(key)
            comment = header.get_comment(key)
            hdr[key] = (value, comment)
        return hdr

    if isinstance(header, astropy.io.fits.Header):
        return header

    raise ValueError("Can't convert {} into fits.Header".format(type(header)))

def native_endian(data):
    """Convert numpy array data to native endianness if needed.

    Returns new array if endianness is swapped, otherwise returns input data

    Context:
    By default, FITS data from astropy.io.fits.getdata() are not Intel
    native endianness and scipy 0.14 sparse matrices have a bug with
    non-native endian data.
    """
    if data.dtype.isnative:
        return data
    else:
        # return data.byteswap().newbyteorder()   # numpy<2
        return data.byteswap().view(data.dtype.newbyteorder('native'))  # works with numpy 2

def add_columns(data, colnames, colvals):
    '''
    Adds extra columns to a data table

    Args:
        data: astropy Table or numpy structured array
        colnames: list of new column names to add
        colvals: list of column values to add;
            each element can be scalar or vector

    Returns:
        new table with extra columns added

    Example:
        fibermap = add_columns(fibermap,
                    ['NIGHT', 'EXPID'], [20102020, np.arange(len(fibermap))])

    Notes:
        This is similar to `numpy.lib.recfunctions.append_fields`, but
        it also accepts astropy Tables as the `data` input, and accepts
        scalar values to expand as entries in `colvals`.
    '''
    if isinstance(data, Table):
        data = data.copy()
        for key, value in zip(colnames, colvals):
            data[key] = value
    else:
        nrows = len(data)
        colvals = list(colvals)  #- copy so that we can modify
        for i, value in enumerate(colvals):
            if np.isscalar(value):
                colvals[i] = np.full(nrows, value, dtype=type(value))
            else:
                assert len(value) == nrows

        data = np.lib.recfunctions.append_fields(data, colnames, colvals, usemask=False)

    return data

def makepath(outfile, filetype=None):
    """Create path to outfile if needed.

    If outfile isn't a string and filetype is set, interpret outfile as
    a tuple of parameters to locate the file via findfile().

    Returns /path/to/outfile

    TODO: maybe a different name?
    """
    from .meta import findfile
    #- if this doesn't look like a filename, interpret outfile as a tuple of
    #- (night, expid, ...) via findfile.  Only works if filetype is set.
    ### if (filetype is not None) and (not isinstance(outfile, (str, unicode))):
    if (filetype is not None) and (not isinstance(outfile, str)):
        outfile = findfile(filetype, *outfile)

    #- Create the path to that file if needed
    path = os.path.normpath(os.path.dirname(outfile))
    if not os.path.exists(path):
        os.makedirs(path)

    return outfile

def write_bintable(filename, data, header=None, comments=None, units=None,
                   extname=None, clobber=False, primary_extname='PRIMARY'):
    """Utility function to write a fits binary table complete with
    comments and units in the FITS header too.  DATA can either be
    dictionary, an Astropy Table, a numpy.recarray or a numpy.ndarray.

    Args:
        filename: full path to filename to write
        data: dict or table-like data to write, or a prepared BinTableHDU

    Options:
        header: dict-like header key/value pairs to propagate
        comments (dict): comments[COLNAME] per column
        units (dict): units[COLNAME] per column
        extname (str): extension name for EXTNAME header
        clobber (bool): if True, overwrite pre-existing file
        primary_extname (str): EXTNAME to use for primary HDU=0
    """
    from astropy.table import Table

    log = get_logger()

    hdu = None
    #- Convert data as needed
    if isinstance(data, Table):
        log.debug("data is astropy.table.Table.")
        outdata = data
    elif isinstance(data, (np.recarray, np.ndarray)):
        log.debug("data is numpy array.")
        outdata = Table(data, copy=False)
    elif isinstance(data, astropy.io.fits.BinTableHDU):
        log.debug("data is astropy.io.fits.BinTableHDU.")
        hdu = data
    else:
        log.debug("data is something else. Trying to convert.")
        outdata = Table(_dict2ndarray(data), copy=False)

    if hdu is None:
        hdu = astropy.io.fits.convenience.table_to_hdu(outdata)

    log.debug("Conversion to astropy.io.fits.BinTableHDU is complete.")
    if extname is not None:
        hdu.header['EXTNAME'] = extname
    elif 'EXTNAME' not in hdu.header:
        log.warning("Table does not have EXTNAME set!")

    if header is not None:
        if isinstance(header, astropy.io.fits.header.Header):
            for key, value in header.items():
                comment = header.comments[key]
                hdu.header[key] = (value, comment)
        else:
            hdu.header.update(header)

    #- Allow comments and units to be None
    if comments is None:
        comments = dict()
    if units is None:
        units = dict()
    #
    # Add comments and units to the *columns* of the table.
    #
    for i in range(1, 1000):
        key = 'TTYPE'+str(i)
        if key not in hdu.header:
            break
        else:
            colname = hdu.header[key]
            if colname in comments:
                hdu.header[key] = (colname, comments[colname])
            if colname in units and units[colname].strip() != '':
                tunit_key = 'TUNIT'+str(i)
                if tunit_key in hdu.header and hdu.header[tunit_key] != units[colname]:
                    log.warning(f'Overriding {colname} units {hdu.header[tunit_key]} -> {units[colname]}')

                # Set the unit on the column definition rather than only in the header:
                # astropy keeps TUNITnn in sync with the column definitions (placing it
                # after TFORMnn), and would otherwise revert or duplicate it on write
                hdu.columns[i-1].unit = units[colname]
                hdu.header[tunit_key] = (units[colname], colname+' units')
    log.debug("hdu units and comments processed.")
    #
    # Add checksum cards.
    #
    hdu.add_checksum()
    log.debug("hdu checksum complete.")
    #- Write the data and header

    if os.path.isfile(filename):
        if not(extname is None and clobber):
            #
            # Always open update mode with memmap=False, but keep the
            # formal check commented out in case we need it in the future.
            #
            memmap = False
            #
            # Check to see if filesystem supports memory-mapping on update.
            #
            # memmap = _supports_memmap(filename)
            # if not memmap:
            #     log.warning("Filesystem does not support memory-mapping!")
            with astropy.io.fits.open(filename, mode='update', memmap=memmap) as hdulist:
                if extname is None:
                    #
                    # In DESI, we should *always* be setting the extname, so this
                    # might never be called.
                    #
                    log.debug("Adding new HDU to %s.", filename)
                    hdulist.append(hdu)
                else:
                    if extname in hdulist:
                        if clobber:
                            log.debug("Replacing HDU with EXTNAME = '%s' in %s.", extname, filename)
                            hdulist[extname] = hdu
                        else:
                            log.warning("Do not modify %s because EXTNAME = '%s' exists.", filename, extname)
                    else:
                        log.debug("Adding new HDU with EXTNAME = '%s' to %s.", extname, filename)
                        hdulist.append(hdu)
            return
    #
    # If we reach this point, we're writing a new file.
    #
    if os.path.isfile(filename):
        log.debug("Overwriting %s.", filename)
    else:
        log.debug("Writing new file %s.", filename)
    hdu0 = astropy.io.fits.PrimaryHDU()
    hdu0.header['EXTNAME'] = primary_extname
    hdulist = astropy.io.fits.HDUList([hdu0, hdu])
    hdulist.writeto(filename, overwrite=clobber, checksum=True)
    return


def _supports_memmap(filename):
    """Returns ``True`` if the filesystem containing `filename` supports
    opening memory-mapped files in update mode.
    """
    m = True
    testfile = os.path.join(os.path.dirname(os.path.realpath(filename)),
                            'foo.dat')
    try:
        f = np.memmap(testfile, dtype='f4', mode='w+', shape=(3, 4))
    except OSError:
        m = False
    finally:
        os.remove(testfile)
    return m


def _dict2ndarray(data, columns=None):
    """
    Convert a dictionary of ndarrays into a structured ndarray

    Also works if DATA is an AstroPy Table.

    Args:
        data: input dictionary, each value is an ndarray
        columns: optional list of column names

    Returns:
        structured numpy.ndarray with named columns from input data dictionary

    Notes:
        data[key].shape[0] must be the same for every key
        every entry in columns must be a key of data

    Example
        d = dict(x=np.arange(10), y=np.arange(10)/2)
        nddata = _dict2ndarray(d, columns=['x', 'y'])
    """
    if columns is None:
        columns = list(data.keys())

    dtype = list()
    for key in columns:
        ### dtype.append( (key, data[key].dtype, data[key].shape) )
        if data[key].ndim == 1:
            dtype.append( (key, data[key].dtype) )
        else:
            dtype.append( (key, data[key].dtype, data[key].shape[1:]) )

    nrows = len(data[key])  #- use last column to get length
    xdata = np.empty(nrows, dtype=dtype)

    for key in columns:
        xdata[key] = data[key]

    return xdata


def healpix_subdirectory(nside, pixel):
    warnings.warn(
        'healpix_subdirectory is deprecated; use pix_subdirectory instead.',
        DeprecationWarning, stacklevel=2)
    return pix_subdirectory(pixel)

def pix_subdirectory(pixel):
    """
    Return a fixed directory path for healpix/uniqpix grouped files.

    This function is just to ensure that this subdirectory path is
    always created by the same code.

    Args:
        pixel (int): the NESTED healpixel or uniqpixel index.

    Returns (str):
        a path containing the low and high resolution directories.

    """
    subdir = str(pixel//100)
    pixdir = str(pixel)
    return os.path.join(subdir, pixdir)


def create_camword(cameras):
    """
    Function that takes in a list of cameras and creates a succinct listing
    of all spectrographs in the list with cameras. It uses "a" followed by
    numbers to mean that "all" (b,r,z) cameras are accounted for for those numbers.
    b, r, and z represent the camera of the same name. All trailing numbers
    represent the spectrographs for which that camera exists in the list.

    Args:
       cameras (1-d array or list): iterable containing strings of
                                     cameras, e.g. 'b0','r1',...
    Returns (str):
       A string representing all information about the spectrographs/cameras
       given in the input iterable, e.g. a01234678b59z9
    """
    log = get_logger()
    camdict = {'r':[],'b':[],'z':[]}

    for c in cameras:
        if len(c) != 2:
            log.error(f"Couldn't understand camera {c}.")
            raise ValueError(f"Couldn't understand camera {c}.")
        elif c[0] in ['r','b','z'] and c[1].isnumeric():
            camdict[c[0]].append(c[1])
        else:
            camname,camnum = c[0],c[1]
            log.error(f"Couldn't understand key {camname}{camnum}.")
            raise ValueError(f"Couldn't understand key {camname}{camnum}.")

    allcam = np.sort(list((set(camdict['r']).intersection(set(camdict['b'])).intersection(set(camdict['z'])))))

    outstr = ''
    if len(allcam) > 0:
        outstr = 'a'+''.join(allcam)

    for key in np.sort(list(camdict.keys())):
        val = camdict[key]
        if len(val) == 0:
            continue
        uniq = np.sort(list(set(val).difference(allcam)))
        if len(uniq) > 0:
            outstr += (key + ''.join(uniq))
    return outstr

def decode_camword(camword):
    """
    Function that takes in a succinct listing
    of all spectrographs and outputs a 1-d numpy array with a list of all
    spectrograph/camera pairs. It uses "a" followed by
    numbers to mean that "all" (b,r,z) cameras are accounted for for those numbers.
    b, r, and z represent the camera of the same name. All trailing numbers
    represent the spectrographs for which that camera exists in the list.

    Args:
       camword (str): A string representing all information about the spectrographs/cameras
                        e.g. a01234678b59z9
    Returns (np.ndarray, 1d):  an array containing strings of
                                cameras, e.g. 'b0','r1',...
    """
    log = get_logger()
    if camword is None:
        log.error(f"Received camword=None to decode. Return empty list.")
        searchstr = ''
    else:
        searchstr = camword
    camlist = []
    while len(searchstr) > 1:
        key = searchstr[0]
        searchstr = searchstr[1:]

        while len(searchstr) > 0 and searchstr[0].isnumeric():
            if key == 'a':
                camlist.append('b'+searchstr[0])
                camlist.append('r'+searchstr[0])
                camlist.append('z'+searchstr[0])
            elif key in ['b','r','z']:
                camlist.append(key+searchstr[0])
            else:
                log.critical(f"Couldn't understand key={key} in camword={camword}.")
                raise ValueError(f"Couldn't understand key={key} in camword={camword}.")
            searchstr = searchstr[1:]
    return sorted(camlist)

def parse_cameras(cameras, loglevel=None):
    """
    Function that takes in a representation
    of all spectrographs and outputs a string that succinctly lists all
    spectrograph/camera pairs. It uses "a" followed by
    numbers to mean that "all" (b,r,z) cameras are accounted for for those numbers.
    b, r, and z represent the camera of the same name. All trailing numbers
    represent the spectrographs for which that camera exists in the list.

    Args:
       cameras, str. 1-d array, list: Either a str that is a comma separated list or a series of spectrographs.
                                      Also accepts a list or iterable that is processed with create_camword().
    Options:
        loglevel, str: use e.g. "WARNING" to avoid INFO-level log messages for just this call

    Returns (str):
       camword, str. A string representing all information about the spectrographs/cameras
                     given in the input iterable, e.g. a01234678b59z9
    """
    ## Change loglevel if requested but otherwise use the global default
    if loglevel is not None:
        log = get_logger(loglevel)
    else:
        log = get_logger()

    if cameras is None:
        camword = None
    elif type(cameras) is str:
        ## Clean the string
        cameras = cameras.strip(' \t').lower()
        ## Check to see if it already has cameras names specified
        if 'a' in cameras or 'b' in cameras or 'r' in cameras or 'z' in cameras:
            ## If there is a comma, treat each substring
            ## else decode and re-encode the camword to get the simplest camword represention
            if ',' in cameras:
                camlist = []
                ## Treat each substring as it's own substring
                for substr in cameras.split(','):
                    ## If len 1 and numeric, its a spectrograph name
                    if len(substr) == 1 and substr.isnumeric():
                        camlist.append('b' + substr)
                        camlist.append('r' + substr)
                        camlist.append('z' + substr)
                    ## If larger than 2 chars and has letters, it's a camword. Decode it
                    elif len(substr) > 2 and substr[0] in ['a','b','r','z']:
                        camlist.extend(decode_camword(substr))
                    ## If larger than 2 chars and no letters, it's a list of spectrographs
                    elif len(substr) > 2 and substr[0].isnumeric():
                        for char in substr:
                            if char.isnumeric():
                                camlist.append('b' + char)
                                camlist.append('r' + char)
                                camlist.append('z' + char)
                    ## If len 2 and starts with a, it's the full spectrograph
                    elif 'a' == substr[0]:
                        camlist.append('b'+substr[1])
                        camlist.append('r'+substr[1])
                        camlist.append('z'+substr[1])
                    ## else add the one camera if it is a known camera
                    elif substr[0] in ['b','r','z']:
                        camlist.append(substr)
                    ## otherwise throw a message
                    else:
                        log.error(f"Couldn't understand substring={substr}.")
                        raise ValueError(f"Couldn't understand substring={substr}.")

                ## Encode the given list of spectrographs to the simplest camword form
                camword = create_camword(camlist)
            else:
                ## decode and re-encode the camword to get the simplest camword represention
                camword = create_camword(decode_camword(cameras))
        ## if no letters present, then assume the comma separated list is of spectrographs
        elif ',' in cameras:
            camword = 'a'+cameras.replace(',','')
        ## if no letters or commas present, then assume the string is of spectrographs without commas
        else:
            camword = 'a'+cameras
    ## If it is a list or array, treat it as a camlist to encode
    elif not np.isscalar(cameras):
        camword = create_camword(cameras)
    ## Otherwise give an error with the cameras given
    else:
        log.error(f"Couldn't understand cameras={cameras}.")
        raise ValueError(f"Couldn't understand cameras={cameras}.")
    if camword == '' and len(cameras)>0:
        log.error(f"The returned camword was empty for input: {cameras}. Please check the supplied string for errors. ")
        raise ValueError(f"The returned camword was empty for input: {cameras}.")

    if cameras != camword:
        log.info(f"Converted input cameras={cameras} to camword={camword}")
    else:
        log.debug(f"Converted input cameras={cameras} to camword={camword}")

    return camword

def difference_camwords(fullcamword,badcamword,suppress_logging=False):
    """
    Returns the difference of two camwords. The second argument cameras are removed from the first argument and the
    remainer is returned. Smart enough to ignore bad cameras if they don't exist in full camword list.

    Args:
        fullcamword, str. The camword of all cameras (including the bad ones to be removed).
        badcamword, str. A camword defining the bad cameras you don't want to include in the final camword that is output

    Returns:
        str. A camword of cameras in fullcamword that are not in badcamword.
    """
    log = get_logger()

    if badcamword is None:
        badcamword = ''
        if not suppress_logging:
            log.info("No badcamword given, proceeding without badcamword removal")

    full_cameras = decode_camword(fullcamword)
    bad_cameras = decode_camword(badcamword)
    for cam in bad_cameras:
        if cam in full_cameras:
            full_cameras.remove(cam)
        elif not suppress_logging:
            log.info(f"Can't remove {cam}: not in the fullcamword. fullcamword={fullcamword}, badcamword={badcamword}")
    return create_camword(full_cameras)

def camword_union(camwords, full_spectros_only=False):
    """
    Returns the union of a list of camwords. Optionally can return only
    those spectros with complete b, r, and z cameras. Note this intentionally
    does the union before truncating spectrographs, so two partial camwords
    can lead to an entire spectrograph,

       e.g. [a0b1z1, a3r1z2] -> [a013z2] if full_spectros_only=False
            [a0b1z1, a3r1z2] -> [a013] if full_spectros_only=True

    even through no camword has a complete set of camera 1, a complete set is
    represented in the union.

    Args:
        camwords, list or array of strings. List of camwords.
        full_spectros_only, bool. True if only complete spectrographs with
                  b, r, and z cameras in the funal union should be returned.

    Returns:
        final_camword, str. The final union of all input camwords, where
             truncation of incomplete spectrographs may or may not be performed
             based on full_spectros_only.
    """
    camword = ''
    if np.isscalar(camwords):
        if not isinstance(camwords, str):
            raise ValueError(f"camwords must be array-like or str. Received type: {type(camwords)}")
        else:
            camword = camwords
    elif len(camwords) == 0:
         raise ValueError("camwords must be nonzero length array-like or str:"
                    + f"{camwords=}, {type(camwords)=}, {len(camwords)=}")
    else:
        cams = set(decode_camword(camwords[0]))
        if len(camwords) > 1:
            for camword in camwords[1:]:
                cams |= set(decode_camword(camword))

        camword = create_camword(sorted(list(cams)))

    if full_spectros_only:
        full_sps = np.sort(camword_to_spectros(camword,
                                               full_spectros_only=True)).astype(str)
        final_camword = 'a' + ''.join(full_sps)
    else:
        final_camword = camword
    return final_camword


def camword_intersection(camwords, full_spectros_only=False):
    """
    Return the camword intersection of cameras in a list of camwords

    Args:
        camwords: list of str camwords

    Options:
        full_spectros_only: if True, only include spectrographs that have all 3 brz cameras

    Returns:
        final_camword (str): intersection of input camwords
    """
    if len(camwords) == 0:
        return ''

    cameras = set(decode_camword(camwords[0]))
    if len(camwords) > 1:
        for cw in camwords[1:]:
            cameras &= set(decode_camword(cw))

    camword = create_camword(sorted(list(cameras)))

    if full_spectros_only:
        spectros = camword_to_spectros(camword, full_spectros_only)
        if len(spectros) > 0:
            camword = 'a'+''.join([str(sp) for sp in spectros])
        else:
            camword = ''

    return camword


def erow_to_goodcamword(erow, suppress_logging=False, exclude_badamps=False):
    """
    Takes a dictionary-like object with at minimum keys for
    OBSTYPE (type str), CAMWORD (type str), BADCAMWORD (type str),
    BADAMPS (str).

    Args:
        erow (dict-like): the exposure table row with columns OBSTYPE, CAMWORD,
                          BADCAMWORD, and BADAMPS.
        suppress_logging (bool), whether to suppress logging messages. Default False.
        exclude_badamps (bool), if True, discard cameras with a badamp set

    Returns:
        goodcamword (str): Camword for that observation given the obstype and
                           input camera information.
    """
    log = get_logger()
    return columns_to_goodcamword(camword=erow['CAMWORD'],
                                  badcamword=erow['BADCAMWORD'],
                                  badamps=erow['BADAMPS'],
                                  obstype=erow['OBSTYPE'],
                                  suppress_logging=suppress_logging,
                                  exclude_badamps=exclude_badamps)


def columns_to_goodcamword(camword, badcamword, badamps=None, obstype=None,
                           suppress_logging=False, exclude_badamps=False):
    """
    Takes a camera information and obstype and returns the correct camword
    of good cameras for that type of observation.

    Args:
        camword (type str): camword of available cameras
        badcamword (str): camword of bad cameras
        badamps (str): comma seperated list of bad amplifiers [brz][0-9][A-D]
        obstype (str), obstype of exposure
        suppress_logging (bool), whether to suppress logging messages. Default False.
        exclude_badamps (bool), if True, discard cameras with a badamp set

    Returns:
        goodcamword (str): Camword for that observation given the obstype and
                           input camera information.
    """
    log = get_logger()

    if badamps is None:
        badamps = ''

    if exclude_badamps and not suppress_logging:
        if badamps == '':
            log.info("No badamps given, proceeding without badamp removal")
        elif obstype is None:
            log.info("No obstype given, will remove badamps.")
        elif obstype != 'science':
            log.info("obstype!='science', will remove badamps.")

    goodcamword = difference_camwords(camword, badcamword,
                                      suppress_logging=suppress_logging)
    if exclude_badamps and badamps != '':
        badampcams = []
        for (camera, petal, amplifier) in parse_badamps(badamps):
            badampcams.append(f'{camera}{petal}')
        badampcamword = create_camword(np.unique(badampcams))
        goodcamword = difference_camwords(goodcamword, badampcamword,
                                          suppress_logging=suppress_logging)

    return goodcamword


def camword_to_spectros(camword, full_spectros_only=False):
    """
    Takes a camword as input and returns any spectrograph represented
    within that camword in a sorted list. By default this includes partial
    spectrographs (with one or two cameras represented). But if
    full_spectros_only is set to True, only spectrographs with all
    cameras represented are given.

    Args:
        camword, str. The camword of all cameras.
        full_spectros_only, bool. Default is False. Flag to specify if you
                                  want all spectrographs with any cameras
                                  existing in the camword (the default) or
                                  if you only want fully populated spectrographs.

    Returns:
        spectros, list. A sorted list of integer spectrograph numbers
                        represented in the camword input.
    """
    ## Normalize the camword
    camword = parse_cameras(decode_camword(camword), loglevel='error')
    ## look for "a", then start counting spectrographs
    spectros = set()
    start_counting = False
    for char in camword:
        if char.isnumeric():
            if start_counting:
                spectros.add(int(char))
        elif char == 'a' or (not full_spectros_only and char in ['b','r','z']):
            start_counting = True
        else:
            start_counting = False
    return sorted(spectros)

def spectros_to_camword(spectros):
    """
    Converts a specification of spectrographs to the equivalent camword

    Args:
        spectros: str (e.g. "0-7,9") or list of ints spectrographs

    Returns: camword str (e.g. a012345679)
    """
    if isinstance(spectros, str):
        spectros = parse_int_args(spectros, include_end=True)

    spectros = sorted(spectros)
    camword = "a" + "".join(str(sp) for sp in spectros)
    check = camword_to_spectros(camword)
    assert spectros == check

    return camword

def parse_badamps(badamps,joinsymb=','):
    """
    Parses badamps string from an exposure or processing table into the (camera,petal,amplifier) sets,
    with appropriate checking of those values to make sure they're valid.
    Returns empty list if badamps is None.

    Args:
        badamps, str. A string of {camera}{petal}{amp} entries separated by symbol given with joinsymb (comma
                      by default). I.e. [brz][0-9][ABCD]. Example: 'b7D,z8A'.
        joinsymb, str. The symbol separating entries in the str list given by badamps.

    Returns:
        cam_petal_amps, list. A list where each entry is a length 3 tuple of (camera,petal,amplifier).
                              Camera is a lowercase string in [b, r, z]. Petal is an int from 0 to 9.
                              Amplifier is an upper case string in [A, B, C, D].

    """
    cam_petal_amps = []
    if badamps is None:
        return cam_petal_amps
    elif not isinstance(badamps, str):
        log = get_logger()
        err = f"Badamps should be NoneType or str, not {type(badamps)}"
        log.error(err)
        raise TypeError(err)
    elif badamps == '':
        return cam_petal_amps

    for cpa in badamps.split(joinsymb):
        cpa = cpa.strip()
        if len(cpa) != 3:
            raise ValueError("Each BADAMPS entry must be a comma separated list of {camera}{petal}{amp} " +
                             f"(e.g. r7A,b8B). Given: {cpa}")
        camera, petal, amplifier = cpa[0].lower(), cpa[1], cpa[2].upper()
        if camera not in ['b', 'r', 'z']:
            raise ValueError(f"For badamps, camera must be b, r, or z. Received: {camera}")
        if not petal.isnumeric():
            raise ValueError(f"For badamps, petal must be between 0 and 9. Received: {petal}")
        if amplifier not in ['A', 'B', 'C', 'D']:
            raise ValueError(f"For badamps, amplifier must be A, B, C, and D. Received: {amplifier}")
        cam_petal_amps.append((camera, int(petal), amplifier))
    return cam_petal_amps

def validate_badamps(badamps,joinsymb=','):
    """
    Checks (and transforms) badamps string for consistency with the for need in an exposure or processing table
    for use in the Pipeline. Specifically ensure they come in (camera,petal,amplifier) sets,
    with appropriate checking of those values to make sure they're valid. Returns the input string
    except removing whitespace and replacing potential character separaters with joinsymb (default ',').
    Returns None if None is given.

    Args:
        badamps, str. A string of {camera}{petal}{amp} entries separated by symbol given with joinsymb (comma
                      by default). I.e. [brz][0-9][ABCD]. Example: 'b7D,z8A'.
        joinsymb, str. The symbol separating entries in the str list given by badamps.

    Returns:
        newbadamps, str. Input badamps string of {camera}{petal}{amp} entries separated by symbol given with
                      joinsymb (comma by default). I.e. [brz][0-9][ABCD]. Example: 'b7D,z8A'.
                      Differs from input in that other symbols used to separate terms are replaced by joinsymb
                      and whitespace is removed.

    """
    if badamps is None:
        return badamps

    log = get_logger()
    ## Possible other joining symbols to automatically replace
    symbs = [';', ':', '|', '.', ',','-','_']

    ## Not necessary, as joinsymb would just be replaced with itself, but this is good better form
    if joinsymb in symbs:
        symbs.remove(joinsymb)

    ## Remove whitespace and replace possible joining symbols with the designated one.
    newbadamps = badamps.replace(' ', '').strip()
    for symb in symbs:
        newbadamps = newbadamps.replace(symb, joinsymb)

    ## test that the string can be parsed. Raises exception if it fails to parse
    throw = parse_badamps(newbadamps, joinsymb=joinsymb)

    ## Inform user of the result
    if badamps == newbadamps:
        log.info(f'Badamps given as: {badamps} verified to work')
    else:
        log.info(f'Badamps given as: {badamps} verified to work with modifications to: {newbadamps}')
    return newbadamps

def get_amps_for_camera(camera_amps, camera=None):
    """
    Return just the amplifier IDs for a given camera

    Parameters
    ----------
    camera_amps : str
        Either comma-separted camera+amps like "b7A,z3B,b2C"
        or just the amplifier letters like "A" or "CD"
    camera : str, optional
        Camera like b7 or z3.  Must be specified if camera_amps
        is full comma-separated camera+amps list.

    Returns
    -------
    amps : str
        String of amplifiers like 'A' or 'BC'.
        Unique, sorted, uppercase string of amps like 'A' or 'BC'
    """
    log = get_logger()
    #- if no number in camera_amps, interpret just as ABCD not r7A,b2C,z1D
    if re.match(r'.*\d.*', camera_amps) is None:
        result = ''.join(sorted(camera_amps.strip().replace(',','')))
    elif camera is None:
        msg = f'Must specify camera to filter {camera_amps=}'
        log.error(msg)
        raise ValueError(msg)
    else:
        camera = camera.lower()
        amps = list()
        for (cam, pet, amp) in parse_badamps(camera_amps):
            thiscam = f'{cam}{pet}'.lower()
            if camera == thiscam:
                amps.append(amp)

        result = ''.join(sorted(set(amps)))

    return result.upper()

def all_impacted_cameras(badcamword, badamps):
    """
    Checks badcamword string and badamps string (badamps joined by ',') and
    returns the number of unique cameras impacted.

    Args:
        badcamword, str. The camword of all cameras.
        badamps, str. A string of {camera}{petal}{amp} entries separated by
            symbol given with joinsymb (comma by default). I.e. [brz][0-9][ABCD].
            Example: 'b7D,z8A'.

    Returns:
        badcamset, set. The set of unique cameras mentioned in either badcams
            or badamps.

    """
    badcamset = set(decode_camword(badcamword))
    for (band, camnum, amp) in parse_badamps(badamps):
        badcamset.add(f'{band}{camnum}')
    return badcamset


def get_speclog(nights, rawdir=None):
    """
    Scans raw data headers to return speclog of observations. Slow.

    Args:
        nights: list of YEARMMDD nights to scan

    Options:
        rawdir (str): overrides $DESI_SPECTRO_DATA

    Returns:
        Table with columns NIGHT,EXPID,MJD,FLAVOR,OBSTYPE,EXPTIME

    Scans headers of rawdir/NIGHT/EXPID/desi-EXPID.fits.fz
    """
    #- only import fitsio if this function is called
    import fitsio

    if rawdir is None:
        rawdir = os.environ['DESI_SPECTRO_DATA']

    rows = list()
    for night in nights:
        for filename in sorted(glob.glob(f'{rawdir}/{night}/*/desi-*.fits.fz')):
            hdr = fitsio.read_header(filename, 1)
            speckeyword = 'CCDSPECS' if 'CCDSPECS' in hdr else 'SPCGRPHS'
            specs = []
            for sp in hdr[speckeyword].split(','):
                spnum = sp.strip().lstrip('SP')
                if spnum.isnumeric():
                    specs.append(spnum)
            if len(specs) > 0:
                camword = 'a' + ''.join(sorted(specs))
                badcamword = ''
                badamps = ''
            else:
                continue
            rows.append([night, hdr['EXPID'], hdr['MJD-OBS'],
                hdr['FLAVOR'], hdr['OBSTYPE'], hdr['EXPTIME'], camword, badcamword, badamps])

    if len(rows) > 0:
        speclog = Table(
            names = ['NIGHT', 'EXPID', 'MJD', 'FLAVOR', 'OBSTYPE', 'EXPTIME',
                     'CAMWORD', 'BADCAMWORD', 'BADAMPS'],
            rows = rows,
            )
    else:
        speclog = Table(
            names = ['NIGHT', 'EXPID', 'MJD', 'FLAVOR', 'OBSTYPE', 'EXPTIME',
                     'CAMWORD', 'BADCAMWORD', 'BADAMPS'],
            dtype = [ int,     int,     float, str,      str,      float,
                     'S30',     'S30',        'S30' ],
            )

    return speclog

def replace_prefix(filepath, oldprefix, newprefix):
    """
    Replace filename prefix even if prefix is elsewhere in path or filename

    Args:
        filepath : filename, optionally including path
        oldprefix: original prefix to filename part of filepath
        newprefix: new prefix to use for filename

    Returns:
        new filepath with replaced prefix

    e.g. replace_prefix('/blat/foo/blat-bar-blat.fits', 'blat', 'quat')
    returns '/blat/foo/quat-bar-blat.fits'
    """
    path, filename = os.path.split(filepath)
    if not filename.startswith(oldprefix):
        raise ValueError(f'{filename} does not start with {oldprefix}')

    filename = filename.replace(oldprefix, newprefix, 1)
    return os.path.join(path, filename)

def get_tempfilename(filename):
    """
    Returns unique tempfile in same directory as filename with same extension

    Args:
        filename (str): input filename

    Returns unique filename in same directory

    Example intended usage::

       tmpfile = get_tempfile(filename)
       table.write(tmpfile)
       os.rename(tmpfile, filename)

    By keeping the same extension as the input file, this preserves the
    ability of table.write to derive the format to use, and if something
    goes wrong with the I/O it doesn't leave a corrupted partially written
    file with the final name.  The tempfile includes the PID to provide some
    race condition protection (the last one do do os.rename wins, but at least
    different processes won't corrupt each other's files).
    """
    pid = os.getpid()
    if filename.endswith(('.gz', '.fz')):
        filename, second_ext = os.path.splitext(filename)
    else:
        second_ext = ''
    base, extension = os.path.splitext(filename)
    tempfile = f'{base}_tmp{pid}{extension}{second_ext}'
    return tempfile

#- maximum number of pigz threads; compression gains saturate well before this,
#- and it limits oversubscription if many processes on a node get large ncpu values
MAX_PIGZ_THREADS = 32

def write_hdulist(outfile, hdulist, ncpu=1, cpus=None, compresslevel=1, checksum=True):
    """
    Write an astropy HDUList to outfile, using parallel gzip for .gz if requested

    Args:
        outfile (str): output filename; if it ends with .gz, it is gzip compressed
        hdulist (astropy.io.fits.HDUList): HDUs to write
        ncpu (int, optional): number of threads for parallel gzip compression
            with pigz; ignored if ``cpus`` is non-empty
        cpus (list, optional): CPU ids for pigz to run on, overriding ``ncpu``
            if non-empty (None or empty uses ``ncpu``).  Uses one pigz thread
            per unique CPU id, up to MAX_PIGZ_THREADS, so a single CPU id means
            single-threaded gzip regardless of ``ncpu``.  Typically the CPUs of
            the other MPI ranks on this node from
            ``desispec.parallel.gather_cpu_affinity(comm)`` (a collective call).
            This only helps if those ranks are idle while this process writes,
            e.g. waiting in :func:`desispec.parallel.sleeping_barrier`; ranks
            waiting in a blocking ``comm.barrier()`` or ``comm.bcast()`` may
            busy-poll those CPUs and make pigz slower.
        compresslevel (int, optional): gzip compression level 1 (fastest) to
            9 (smallest)
        checksum (bool, optional): if True, add CHECKSUM and DATASUM keywords
            to each HDU

    The file is written to a temporary name in the same directory and renamed
    to outfile when complete, so that an interrupted write doesn't leave a
    partial file with the final name.

    .gz files are streamed directly into pigz without an uncompressed
    intermediate file if more than one thread is requested and pigz is
    installed; the number of threads is capped at MAX_PIGZ_THREADS.
    If only one thread is requested, pigz is not used at all.
    If pigz itself fails (it can't be started, exits with an error, or the
    pipe to it can't be closed), an error is logged and the file is written
    with single-threaded gzip instead.  Other errors, e.g. from astropy
    while writing the HDUs, are raised without retrying.
    """
    log = get_logger()
    if compresslevel not in range(1, 10):
        raise ValueError(f'compresslevel must be an integer 1-9, not {compresslevel}')

    if cpus is not None and len(cpus) > 0:
        nthreads = min(len(set(cpus)), MAX_PIGZ_THREADS)
    else:
        cpus = None
        nthreads = min(ncpu, MAX_PIGZ_THREADS)

    tmpfile = get_tempfilename(outfile)
    if tmpfile.endswith('.gz') and nthreads > 1:
        pigz = shutil.which('pigz')
        if pigz is not None:
            try:
                _write_hdulist_pigz(tmpfile, hdulist, pigz, nthreads, cpus,
                                    compresslevel, checksum)
            except _PigzError as err:
                log.error(f'pigz failed writing {tmpfile} ({err!r}); '
                          'falling back to single-threaded gzip')
            else:
                os.rename(tmpfile, outfile)
                return outfile
        else:
            log.debug(f'pigz not found; writing {outfile} with single-threaded gzip')

    #- Will get here if pigz is not found, nthreads=1, pigz failed, or not .gz
    try:
        if tmpfile.endswith('.gz'):
            #- astropy gzips at zlib level 9, which is ~2x slower than level 1
            #- for <1% larger files of noisy float32 data
            with gzip.GzipFile(tmpfile, 'wb', compresslevel=compresslevel) as fx:
                hdulist.writeto(fx, checksum=checksum)
        else:
            hdulist.writeto(tmpfile, overwrite=True, checksum=checksum)
    except BaseException:
        #- don't leave a partial file behind
        if os.path.exists(tmpfile):
            os.remove(tmpfile)
        raise

    os.rename(tmpfile, outfile)
    return outfile

class _PigzError(RuntimeError):
    """pigz itself failed, as opposed to an error generating the data for it"""
    pass

def _write_hdulist_pigz(tmpfile, hdulist, pigz, nthreads, cpus, compresslevel, checksum):
    """
    Stream hdulist into pigz writing tmpfile; helper for :func:`write_hdulist`

    Args:
        tmpfile (str): output filename
        hdulist (astropy.io.fits.HDUList): HDUs to write
        pigz (str): path to pigz executable
        nthreads (int): number of pigz threads
        cpus (list or None): CPU ids for pigz to run on; None for this process's CPUs
        compresslevel (int): gzip compression level 1-9
        checksum (bool): if True, add CHECKSUM and DATASUM keywords

    Raises an exception if anything fails, after removing tmpfile.
    Failures of pigz itself (it can't be started with the requested CPUs,
    exits non-zero, or the pipe to it can't be closed) raise ``_PigzError``;
    other errors, e.g. from ``hdulist.writeto`` while pigz succeeds, are
    raised unchanged.
    """
    #- import here to avoid circular import of desispec.parallel -> desispec.io.util
    from desispec.parallel import cpu_affinity

    cmd = [pigz, f'-{compresslevel}', '-c', '-p', str(nthreads)]
    try:
        with open(tmpfile, 'wb') as fx:
            try:
                if cpus is not None:
                    #- pigz inherits the CPU affinity of this process; restore
                    #- this process's affinity immediately after starting pigz
                    with cpu_affinity(cpus):
                        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=fx)
                else:
                    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=fx)
            except OSError as err:
                raise _PigzError(f'unable to start {" ".join(cmd)}: {err!r}') from err

            write_error = None
            try:
                hdulist.writeto(proc.stdin, checksum=checksum)
            except BaseException as err:
                #- if pigz exited early, astropy may report the broken pipe
                #- as a different exception type, so check pigz exit code below
                write_error = err

            close_error = None
            try:
                proc.stdin.close()
            except BrokenPipeError:
                #- pigz exited early; reported by its exit code below
                pass
            except Exception as err:
                close_error = err
            finally:
                #- always wait for pigz, even if closing stdin raised another error
                returncode = proc.wait()

        if write_error is not None and not isinstance(write_error, Exception):
            #- KeyboardInterrupt or SystemExit; pigz likely also got the
            #- signal, so propagate the original rather than a pigz failure
            raise write_error
        elif returncode != 0:
            raise _PigzError(f'{" ".join(cmd)} failed with exit code {returncode}') from write_error
        elif write_error is not None:
            #- pigz succeeded, so this isn't a pigz problem; don't retry
            raise write_error
        elif close_error is not None:
            #- data may not have all reached pigz
            raise _PigzError(f'error closing pipe to {" ".join(cmd)}: {close_error!r}') from close_error
    except BaseException:
        #- don't leave a partial file behind
        if os.path.exists(tmpfile):
            os.remove(tmpfile)
        raise

def get_log_pathname(data_pathname):
    """
    Returns unique log pathname for a given data product.

    Args:
        data_pathname (str): input filename of output data

    Returns:
        log_pathname (str): pathname to the log
    Returns unique filename in same directory
    """
    directory = os.path.dirname(data_pathname)
    filename = os.path.basename(data_pathname)
    if data_pathname.endswith(('.gz', '.fz')):
        filename, second_ext = os.path.splitext(filename)
    else:
        second_ext = ''
    base, extension = os.path.splitext(filename)
    log_pathname = os.path.join(directory, 'logs', f'{base}.log')
    return log_pathname

def addkeys(hdr1, hdr2, skipkeys=None):
    """
    Add new header keys from hdr2 to hdr1, skipping skipkeys

    Arguments:
        hdr1 (dict-like): destination header for keywords
        hdr2 (dict-like): source header for keywords

    Modifies hdr1 in place
    """
    log = get_logger()
    #- standard keywords that should be skipped
    stdkeys = ['EXTNAME', 'COMMENT', 'CHECKSUM', 'DATASUM',
                'PCOUNT', 'GCOUNT', 'BITPIX', 'NAXIS', 'NAXIS1', 'NAXIS2',
                'XTENSION', 'TFIELDS', 'SIMPLE']

    for key in hdr2.keys():
        if key not in stdkeys and \
               ((skipkeys is None) or (key not in skipkeys)) \
               and not key.startswith('TTYPE') \
               and not key.startswith('TFORM') \
               and not key.startswith('TUNIT') \
               and not key.startswith('TNULL') \
               and key not in hdr1:
            log.debug('Adding %s', key)
            hdr1[key] = hdr2[key]
        else:
            log.debug('Skipping %s', key)

def is_svn_current(dirname):
    """
    Return True/False for if svn checkout dirname is up-to-date with server

    Raises ValueError if unable to determine (e.g. dirname isn't svn checkout)
    """
    cmd = f"svn diff -r BASE:HEAD {dirname}"
    args = cmd.split()
    try:
        results = subprocess.run(args, check=True, stdout=subprocess.PIPE).stdout
        #- no stdout = no diffs = up-to-date
        return len(results) == 0
    except subprocess.CalledProcessError:
        log = get_logger()
        msg = f'FAILED {cmd}'
        log.error(msg)
        raise ValueError(msg)

def relsymlink(src, dst, pathonly=False):
    """
    Create a relative symlink from dst -> src, while also handling
    $DESI_ROOT vs $DESI_ROOT_READONLY

    Args:
        src (str): the pre-existing file to point to
        dst (str): the symlink file to create

    Options:
        pathonly (bool): return the path, but don't make the link

    Returns:
        the releative path from dst -> src
    """
    #- if src is already a relative path, just use that
    if src.startswith('..'):
        relpath = src
    else:
        #- Standardize path
        src = os.path.normpath(os.path.abspath(src))
        dst = os.path.normpath(os.path.abspath(dst))

        #- handle DESI_ROOT (required) vs. DESI_ROOT_READONLY (optional)
        if 'DESI_ROOT_READONLY' in os.environ:
            ro_root = os.path.normpath(os.environ['DESI_ROOT_READONLY'])
            rw_root = os.path.normpath(os.environ['DESI_ROOT'])

            if (ro_root != rw_root) and src.startswith(ro_root):
                src = src.replace(ro_root, rw_root, 1)

        relpath = os.path.relpath(src, os.path.dirname(dst))

    if not pathonly:
        os.symlink(relpath, dst)

    return relpath

def backup_filename(filename):
    """rename filename to next available filename.N

    Args:
        filename (str): full path to filename

    Returns:
        New filename.N, or filename if original file didn't already exist

    if filename=='/dev/null' or filename doesn't exist, just return filename
    """
    if filename == '/dev/null' or not os.path.exists(filename):
        return filename

    n = 0
    while True:
        altfile = f'{filename}.{n}'
        if os.path.exists(altfile):
            n += 1
        else:
            break

    os.rename(filename, altfile)

    return altfile
