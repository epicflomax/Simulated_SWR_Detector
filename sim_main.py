import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, hilbert
from scipy.ndimage import gaussian_filter1d
import os

### Global Constants

FS = 1000 
RIPPLE_FREQ = 180

def make_ripple(t, c, sigma,  amp, freq=RIPPLE_FREQ): #Returns ripple scaled to desired amp
    bump = np.exp(-0.5 * ((t - c) / sigma)**2) #Gaussian
    w = np.sin(2*np.pi*freq*(t-c))
    return amp * w * bump
    

def simulate_lfp(dur, fs, n_events, amp, sigma, seed=0):

    #time 
    n = dur * fs #Duration * Frequency
    t = np.arange(n) / fs 

    #Pink noise
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(n) #WN for Pink
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1/fs)
    freqs[0] = freqs[1] #To avoid 1/0 error 
    spec_shaped = spec / np.sqrt(freqs)   # power ~ 1/f means amplitude ~ 1/sqrt(f)
    pink = np.fft.irfft(spec_shaped, n)
    pink = pink / pink.std() #Normalize 

    #LFP
    white_noise = rng.standard_normal(n) #New Whitenoise
    background = pink + 0.3 * white_noise #LFP
    lfp = background.copy()

    #Ripples 
    centers = np.linspace(t.min() + 2*sigma, t.max() - 2*sigma, num=n_events) #Make uniform spread of SWR (simplification)
    truth = []
    for c in centers: #Add Ripples to lfp spread with uniform centers
        lfp += make_ripple(t, c=c, sigma= sigma, amp=amp, freq=RIPPLE_FREQ)
        truth.append((c-2*sigma, c+2*sigma))

    truth = np.array(truth)

    return t, lfp, background, centers, truth


def compute_envelope(lfp, fs, band=(150, 250)):
    """Bandpass -> Hilbert -> smooth -> z-score. Return z."""
    #BP filter to isolate Ripples
    sos = butter(4, band, btype="bandpass", fs=fs, output="sos") #150 and 250 semi-arbitrary
    filt = sosfiltfilt(sos, lfp) 

    lp = butter(4, 20, btype="lowpass", fs=fs, output = "sos") #Filter for Ripple

    #Envelope
    env = np.abs(hilbert(filt))
    filt_env = sosfiltfilt(lp, env) #Lowpass to reduce ripple noise
    z = (env - env.mean()) / env.std() #Normalize env
    filt_z = (filt_env - filt_env.mean()) / filt_env.std()
    return z, filt_z

def detect(z, threshold, fs):
    #Bolean for when threshold is crossed
    mask = np.array(z>threshold)
    mask =mask.astype(int)
    mask = np.r_[0, mask, 0] #To fix issues if z>thr at t=0
    #Start and end points
    mask_events = np.diff(mask)
    onsets = np.where(mask_events == 1)
    offsets = np.where(mask_events == -1)
    #Format
    detected = np.column_stack((onsets[0] / fs, offsets[0] /fs ))
    return detected
    

def overlap_matrix(a, b):
    # a: (Na, 2), b: (Nb, 2) -> boolean (Na, Nb), entry [i, j] True if a[i] overlaps b[j]
    return (a[:, 0][:, None] < b[:, 1][None, :]) & (b[:, 0][None, :] < a[:, 1][:, None])

def evaluate(det, truth):
    if len(det)==0:
        tp,fp,found=0,0,0
    else:

        m = overlap_matrix(det, truth)
        tp = m.any(axis=1).sum() #Detection
        fp = len(det) - tp  #False positives
        found = m.any(axis=0).sum() #True events detected
    missed= len(truth) - found #True events missed
    precision = tp / len(det) if len(det) > 0 else np.nan
    recall = found / len(truth) if len(truth) > 0 else np.nan
    return {"TP": tp,"FP": fp,"Found": found,"Missed": missed,"Precision": precision,"Recall": recall}

  
def sweep(z, truth, fs, thresholds):
    """Return arrays of precision and recall, one entry per threshold."""
    return None

def plot_lfp(t, lfp):
    fig, ax = plt.subplots()
    ax.plot(t,lfp)
    ax.set_title("LFP")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("LFP Amplitude")
    return fig

def plot_envelope(t, z, threshold): 
    fig, ax = plt.subplots()
    ax.plot(t,z, label= "raw")
    ax.set_title("Ripple Envelope (raw and low-pass)")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("Envelope Amplitude (z-score)")
    ax.legend()
    return fig


def plot_counts(result, threshold): 
    labels = ["True positives\n(detections that hit)", "False positives", "False negatives\n(missed events)"]
    vals = [result["TP"], result["FP"], result["Missed"]]
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, vals)
    ax.bar_label(bars)
    ax.set_ylabel("Count")
    ax.set_title(f"Threshold {threshold} Precision {result["Precision"]:.2f}, Recall {result["Recall"]:.2f}")
    fig.tight_layout()      
    return fig
def plot_sweep(thresholds, precision, recall): ...

def main():
    
    dur,n_events, amp, sigma, thr = 60,10, 1, 0.02, 3
    t, lfp, background, centers, truth = simulate_lfp(dur= dur, fs = FS, n_events = n_events, amp = amp, sigma = sigma, seed=0)
    z, z_filt = compute_envelope(lfp, FS)
    det = detect(z, threshold=thr, fs=FS)
    det_filt = detect(z_filt, threshold=thr, fs= FS)
    result = evaluate(det, truth)
    result_filt = evaluate(det_filt, truth)
    print(result_filt)
    plot_lfp(t, lfp).savefig("figures/sim_lfp.png", dpi=150)
    plot_counts(result_filt, threshold = thr).savefig("figures/sim_counts.png", dpi=150)

os.makedirs("figures", exist_ok=True)
if __name__ == "__main__":
    main()