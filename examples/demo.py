import numpy as np
import pathlib
import pandas as pd
import re
from scipy.io import wavfile
from scipy import signal
import sys


def setup_stsw_import() -> None:
    """Add the sibling STSW source checkout to the import path."""
    ras_root = pathlib.Path(__file__).resolve().parents[1]
    stsw_dir = ras_root.parent / "STSW"
    if not stsw_dir.is_dir():
        raise FileNotFoundError(
            f"STSW checkout not found: {stsw_dir}. Clone STSW next to RAS."
        )

    stsw_path = str(stsw_dir)
    if stsw_path in sys.path:
        sys.path.remove(stsw_path)
    sys.path.insert(0, stsw_path)

def setup_ras_import() -> None:
    """Add ras source (a sibling directory) to the import path."""
    repo_root = pathlib.Path.cwd().parent  # if the working directory is repo/examples
    sys.path.insert(0, str(repo_root / "src"))

def spectrogram_df_from_nvspl_directory(nv_dir):
    '''
    Parse a directory of sound level data in "U.S. National Park Service / U.S. DOT Volpe Center Sound Pressure Level" (NVSPL) format.
    Format the spectrogram for input into `ras` (Representative Acoustic States).

    A much more robust NVSPL parser may be found at:
    https://github.com/dbetchkal/NPS-ActiveSpace/blob/ca0b1d80dc8aa99f62ad5bc7d92b63a6c35d9c0c/nps_active_space/utils/models.py#L115

    Parameters
    ----------
    nv_dir : str or pathlib.Path
        A directory containing NVSPL files.

    Returns
    -------
    S : pandas.DataFrame
        A spectrogram formmated for input into `ras`, e.g., with `pandas.DateTimeIndex` and columns labeled by band center frequency.
    '''

    nv_files = sorted(pathlib.Path(nv_dir).glob("NVSPL*.txt"))
    if not nv_files:
        raise FileNotFoundError(f"No NVSPL*.txt files found in {nv_dir}")
    nv = pd.concat([pd.read_csv(nv_file) for nv_file in nv_files])

    nv = nv.rename(columns={"STime": "date"})
    nv = nv.set_index(pd.to_datetime(nv['date'])) # `ras` expects the spectrogram to have `pandas.DateTimeIndex`
    nv = nv.drop(columns=['date', 'dbA', 'dbC', 'dbF', 'Voltage', 'WindDir', 'TempIns', 'TempOut', 
                          'Humidity', 'INVID', 'INSID', 'GChar1', 'GChar2', 'GChar3', 'AdjustmentsApplied',
                          'CalibrationAdjustment', 'GPSTimeAdjustment', 'GainAdjustment', 'Status'])
    
    # `ras` expects spectrograms to have columns labeled by band center-frequency ()
    nv.columns = ['SiteID', '12.5', '15.8', '20', '25', '31.5', '40', '50', '63',
                  '80', '100', '125', '160', '200', '250', '315', '400', '500',
                  '630', '800', '1000', '1250', '1600', '2000', '2500', '3150',
                  '4000', '5000', '6300', '8000', '10000', '12500', '16000',
                  '20000', 'WindSpeed']
    
    if not np.isnan(nv["WindSpeed"]).all():
        nv = nv.loc[nv["WindSpeed"] <= 5.0, :] # standard U.S. NPS procedure to remove pseudonoise artifacts (optional)

    S = nv.loc[:, "12.5":"20000"].copy()
    S.apply(pd.to_numeric, errors='coerce')
    
    return S

def spectrogram_df_from_wav_audio(audio_path, scale="linear", n_bands=128, nperseg=512, noverlap=None,
                                   min_frequency=10.0, max_frequency=None, timezone=None, output="db"):
    """
    Parse a timestamped WAV audio file into a spectrogram and format it 
    for input into `ras` (Representative Acoustic States).

    Parameters
    ----------
    audio_path : str or pathlib.Path
        Path to a WAV file whose name contains "_YYYYMMDD_HHMMSS".

    scale : {"linear", "log", "mel"}, default "linear"
        Frequency-axis spacing.

        "linear"
            Return the native, linearly spaced FFT bins produced by the STFT.
            In this mode, n_bands is ignored.

        "log"
            Aggregate the native FFT bins into logarithmically spaced bands.

        "mel"
            Aggregate the native FFT bins into Mel-spaced bands.

    n_bands : int, default 128
        Number of frequency bands for "log" or "mel".

    nperseg : int, default 512
        Number of samples in each STFT segment.

    noverlap : int or None, default None
        Number of overlapping samples between adjacent STFT segments.
        If None, scipy.signal.stft uses nperseg // 2.

    min_frequency : float, default 0.0
        Lowest frequency to include, in Hz.

        For logarithmic spacing, a value less than or equal to zero is
        automatically replaced with the first positive FFT frequency.

    max_frequency : float or None, default None
        Highest frequency to include, in Hz. If None, use the Nyquist
        frequency.

    timezone : str or None, default None
        Optional timezone for the returned DatetimeIndex, such as
        "America/Anchorage". The filename itself is assumed to represent
        local clock time in that timezone.

    output : {"db", "power", "magnitude"}, default "db"
        Values returned in the DataFrame.

        "db"
            Power in decibels: 10 * log10(power).

        "power"
            Squared STFT magnitude.

        "magnitude"
            STFT magnitude.

    Returns
    -------
    S : pandas.DataFrame
        A spectrogram formmated for input into `ras`, e.g., with `pandas.DateTimeIndex` and columns labeled by band center frequency.

    Raises
    ------
    ValueError
        If the filename does not contain "_YYYYMMDD_HHMMSS", or if an
        unsupported scale or output is requested.
    """

    audio_path = pathlib.Path(audio_path)

    _RECORDING_TIME_RE = re.compile(r"_(?P<date>\d{8})_(?P<time>\d{6})")

    # Extract the recording start time from the filename
    match = _RECORDING_TIME_RE.search(audio_path.stem)

    if match is None:
        raise ValueError("Could not find a recording timestamp in the filename. "
                         "Expected '_YYYYMMDD_HHMMSS', for example "
                         "'GAARNARV_20140615_004935 description.wav'.")

    recording_start = pd.to_datetime(match.group("date") + match.group("time"),
                                     format="%Y%m%d%H%M%S")

    if timezone is not None:
        recording_start = recording_start.tz_localize(timezone)

    # Read the audio and reduce multichannel audio to mono.
    sample_rate, samples = wavfile.read(audio_path)
    samples = np.asarray(samples)

    if samples.ndim == 2:
        # scipy.io.wavfile returns shape (samples, channels).
        samples = samples.astype(np.float64).mean(axis=1)
    elif samples.ndim != 1:
        raise ValueError(f"Expected mono or multichannel audio, got shape {samples.shape}.")

    # Convert integer PCM to floating point approximately in [-1, 1].
    if np.issubdtype(samples.dtype, np.integer):
        dtype_info = np.iinfo(samples.dtype)

        if dtype_info.min < 0:
            normalizer = max(abs(dtype_info.min), dtype_info.max)
            samples = samples.astype(np.float64) / normalizer
        else:
            # center unsigned PCM, such as 8-bit WAV data.
            midpoint = (dtype_info.max + 1) / 2
            samples = (samples.astype(np.float64) - midpoint) / midpoint
    else:
        samples = samples.astype(np.float64)

    # Compute the STFT.
    #
    # boundary=None and padded=False avoid adding synthetic samples before
    # or after the recording. The returned times identify window centers.
    frequencies, elapsed_seconds, zxx = signal.stft(samples, fs=sample_rate, nperseg=nperseg,
                                                    noverlap=noverlap, boundary=None, padded=False)

    magnitude = np.abs(zxx)
    power = magnitude**2

    nyquist = sample_rate / 2
    maximum = nyquist if max_frequency is None else min(float(max_frequency), nyquist)

    if maximum <= min_frequency:
        raise ValueError("max_frequency must be greater than min_frequency.")

    scale = scale.lower()

    # Construct the requested frequency bands.
    if scale == "linear":
        frequency_mask = ((frequencies >= min_frequency) & (frequencies <= maximum))

        band_centers = frequencies[frequency_mask]
        band_power = power[frequency_mask, :]
        band_magnitude = magnitude[frequency_mask, :]

    elif scale in {"log", "mel"}:
        if not isinstance(n_bands, int) or n_bands < 1:
            raise ValueError("n_bands must be a positive integer.")

        positive_frequencies = frequencies[frequencies > 0]

        if positive_frequencies.size == 0:
            raise ValueError("No positive FFT frequencies were produced.")

        if scale == "log":
            lower = max(float(min_frequency), float(positive_frequencies[0]))

            if maximum <= lower:
                raise ValueError("The logarithmic frequency range contains no usable bins.")

            band_edges = np.geomspace(lower, maximum, n_bands + 1)
            band_centers = np.sqrt(band_edges[:-1] * band_edges[1:])

        else:
            lower = max(float(min_frequency), 0.0)

            def hz_to_mel(hz):
                return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)

            def mel_to_hz(mel):
                return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)

            mel_edges = np.linspace(hz_to_mel(lower), hz_to_mel(maximum), n_bands + 1)

            band_edges = mel_to_hz(mel_edges)
            band_centers = mel_to_hz((mel_edges[:-1] + mel_edges[1:]) / 2)

        band_power = np.full((n_bands, power.shape[1]), np.nan, dtype=np.float64)
        band_magnitude = np.full_like(band_power, np.nan)

        for band_number, (lower_edge, upper_edge) in enumerate(zip(band_edges[:-1], band_edges[1:])):
            # include the upper endpoint in the final band.
            if band_number == n_bands - 1:
                mask = ((frequencies >= lower_edge) & (frequencies <= upper_edge))
            else:
                mask = ((frequencies >= lower_edge) & (frequencies < upper_edge))

            if np.any(mask):
                # averaging power is preferable to averaging decibel values.
                band_power[band_number, :] = np.mean(power[mask, :], axis=0)

                band_magnitude[band_number, :] = np.mean(magnitude[mask, :], axis=0)

    else:
        raise ValueError("scale must be 'linear', 'log', or 'mel'.")


    # select the output units.
    output = output.lower()

    if output == "power":
        spectrogram = band_power
    elif output == "magnitude":
        spectrogram = band_magnitude
    elif output == "db":
        # prevent log10(0), while retaining the available dynamic range.
        spectrogram = 10.0 * np.log10(np.maximum(band_power, np.finfo(float).tiny))
    else:
        raise ValueError("output must be 'db', 'power', or 'magnitude'.")

    # turn elapsed STFT time into absolute timestamp values
    timestamps = pd.DatetimeIndex(recording_start + pd.to_timedelta(elapsed_seconds, unit="s"),
                                  name="timestamp")

    S = pd.DataFrame(spectrogram.T, index=timestamps,
                     columns=pd.Index(band_centers, name="frequency_hz"))

    return S