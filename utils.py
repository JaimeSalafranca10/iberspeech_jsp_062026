"""
utils.py
=========================
*** This python file was checked and commented using Generative AI and code assistance ***

This file contains useful function used during the development of teh project. 


"""

import scipy
import numpy as np


hilbert3 = lambda x: scipy.signal.hilbert(
    x, scipy.fftpack.next_fast_len(len(x)), axis=0)[:len(x)]


def extractHG(data,
              sr,
              windowLength=0.05,
              frameshift=0.01,
              bandpass_min=1,
              bandpass_max=70):
    """
    Window data and extract frequency-band envelope using the hilbert transform

    Parameters
    ----------
    data: array (samples, channels)
        EEG time series
    sr: int
        Sampling rate of the data
    windowLength: float
        Length of window (in seconds) in which spectrogram will be calculated
    frameshift: float
        Shift (in seconds) after which next window will be extracted
    Returns
    ----------
    feat: array (windows, channels)
        Frequency-band feature matrix
    """
    # Linear detrend
    data = scipy.signal.detrend(data, axis=0)
    # Number of windows
    numWindows = int(
        np.floor((data.shape[0] - windowLength * sr) / (frameshift * sr)))
    # Filter High-Gamma Band
    sos = scipy.signal.iirfilter(
        4, [bandpass_min / (sr / 2), bandpass_max / (sr / 2)],
        btype='bandpass',
        output='sos')
    data = scipy.signal.sosfiltfilt(sos, data, axis=0)
    # Create feature space
    data = np.abs(hilbert3(data))
    feat = np.zeros((numWindows, data.shape[1]))
    for win in range(numWindows):
        start = int(np.floor((win * frameshift) * sr))
        stop = int(np.floor(start + windowLength * sr))
        feat[win, :] = np.mean(data[start:stop, :], axis=0)
    return feat


def extractHG2(data, sr, windowLength=0.05, frameshift=0.01,
              bandpass_min=1, bandpass_max=70):
    """
    Entrada: (samples, channels) o (samples,) → siempre lo convierte a 2D
    Salida: (n_windows, n_channels)
    """
    # Convertir a 2D si es 1D
    if data.ndim == 1:
        data = data.reshape(-1, 1)
    elif data.ndim != 2:
        raise ValueError("data debe ser 1D o 2D")

    n_samples, n_channels = data.shape

    # Detrend
    data = scipy.signal.detrend(data, axis=0)

    # Filtro pasa-banda
    nyq = sr / 2.0
    if bandpass_max >= nyq:
        bandpass_max = nyq * 0.99
    sos = scipy.signal.iirfilter(4, [bandpass_min / nyq, bandpass_max / nyq],
                                 btype='bandpass', output='sos')
    data = scipy.signal.sosfiltfilt(sos, data, axis=0)

    # Envolvente de Hilbert
    envelope = np.abs(scipy.signal.hilbert(data, axis=0))

    # Ventaneo
    win_samples = int(windowLength * sr)
    shift_samples = int(frameshift * sr)

    if win_samples > n_samples:
        win_samples = n_samples
        shift_samples = n_samples // 2 if n_samples > 1 else 1

    n_windows = max(1, (n_samples - win_samples) // shift_samples + 1)
    feat = np.zeros((n_windows, n_channels))

    for w in range(n_windows):
        start = w * shift_samples
        stop = min(start + win_samples, n_samples)
        feat[w, :] = np.mean(envelope[start:stop, :], axis=0)

    return feat  # (n_windows, n_channels)



def stackFeatures(features, modelOrder=4, stepSize=5):
    """
    Add temporal context to each window by stacking neighboring feature vectors

    Parameters
    ----------
    features: array (windows, channels)
        Feature time series
    modelOrder: int
        Number of temporal context to include prior to and after current window
    stepSize: float
        Number of temporal context to skip for each next context (to compensate for frameshift)
    Returns
    ----------
    featStacked: array (windows, feat*(2*modelOrder+1))
        Stacked feature matrix
    """
    featStacked = np.zeros((features.shape[0] - (2 * modelOrder * stepSize),
                            (2 * modelOrder + 1) * features.shape[1]))
    for fNum, i in enumerate(
            range(modelOrder * stepSize,
                  features.shape[0] - modelOrder * stepSize)):
        ef = features[i - modelOrder * stepSize:i + modelOrder * stepSize +
                                                1:stepSize, :]
        featStacked[
        fNum, :] = ef.flatten()  # Add 'F' if stacked the same as matlab
    return featStacked


def selectElectrodes(data, electrodeIndices):
    """
    Select specific electrodes from EEG data

    Parameters
    ----------
    data: array (samples, channels)
        EEG time series
    electrodeIndices: list
        List of electrode indices to select
    Returns
    ----------
    selectedData: array (samples, selected_channels)
        EEG time series with only selected electrodes
    """
    selectedData = data[:, electrodeIndices]
    return selectedData
