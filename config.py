from pathlib import Path

# ========== ICA PARAMETERS ==========
ica_l_freq = 1.0        # High-pass filter for ICA (Hz)
ica_h_freq = 100.0      # Low-pass filter for ICA (Hz)
ica_method = 'fastica'  # ICA algorithm
n_components = None     # None = all components
# ICA parameters
ICA_CONFIG = {
    'l_freq': ica_l_freq,           # High-pass filter for ICA (Hz)
    'h_freq': ica_h_freq,         # Low-pass filter for ICA (Hz)
    'n_components': n_components,  # Number of components (or variance to explain)
    'method': ica_method,   # ICA method: 'fastica', 'infomax', 'picard'
}


#=================AUDIO PROCESSING===================

frameshift_speech = 220
samplingFrequency = 22050


filter_length=1024
win_length=1024
n_mel_channels=80
mel_fmin=0
mel_fmax=8000
AUDIO_PATH = #complete with your audio path 