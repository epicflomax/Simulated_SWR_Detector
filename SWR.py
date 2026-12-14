#Imports
import numpy as np , matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, hilbert
import seaborn as sns

###Step 1: Fake Signal


fs = 1000 #sampling freq

f = 180 #freq

###Step 2 (S)WR
def make_ripple(t, c, sigma,  amp, freq=f): #Returns ripple scaled to desired amp
    bump = np.exp(-0.5 * ((t - c) / sigma)**2) #Gaussian
    w = np.sin(2*np.pi*freq*(t-c))
    return amp * w * bump

dur = 60 #Duration
n = dur * fs 
t = np.arange(n) / fs

#Tests for Amplitute
#swr_1 = make_ripple(t,0.5,0.02, 1, freq= f)
#swr_3 = make_ripple(t,0.5,0.02, 3, freq= f)
#print(swr_1.max(), swr_3.max())

#Test for SWR

#plt.plot(t, swr)
#plt.show()

###Step 3 Noise
rng = np.random.default_rng(0)

white = rng.standard_normal(n) #White noise
spec = np.fft.rfft(white)
freqs = np.fft.rfftfreq(n, d=1/fs)

freqs[0] = freqs[1] #To avoid 1/0 error        
spec_shaped = spec / np.sqrt(freqs)   # power ~ 1/f means amplitude ~ 1/sqrt(f)
pink = np.fft.irfft(spec_shaped, n)
pink = pink / pink.std() #Normalize

#Check Pink and White noise
#plt.plot(white)
#plt.plot(pink)
#plt.show()

#plt.loglog(freqs, np.abs(np.fft.rfft(white))**2)
#plt.loglog(freqs, np.abs(np.fft.rfft(pink))**2)
#plt.show()

### LFP

white_noise = rng.standard_normal(n) #New Whitenoise
background = pink + 0.3 * white_noise #LFP
lfp = background.copy()
#plt.plot(lfp)
#plt.show()
n_events, amp, sigma = 10, 1, 0.02
uniform_centers = np.linspace(t.min() + 2*sigma, t.max() - 2*sigma, num=n_events) #Make uniform spread of SWR (simplification)
#print(uniform_centers) 
truth = []
for c in uniform_centers: #Add Ripples to lfp spread with uniform centers
    lfp += make_ripple(t, c=c, sigma= sigma, amp=amp, freq=f)
    truth.append((c-2*sigma, c+2*sigma))

truth = np.array(truth)

truth_test = []
truth_test.append((0.5-2*sigma, 0.5+2*sigma))
truth_test = np.array(truth_test)

plt.plot(t, lfp)
plt.title("LFP")
plt.xlabel("time (s)")
plt.ylabel("LFP Amplitude")

plt.show()
#print(truth.shape == (10, 2), np.all(truth[:,1] > truth[:,0]), np.all(np.diff(truth[:,0]) > 0), np.allclose(lfp, background)) #Checks that shapes are right

###Filter and Envelope

#BP filter to isolate Ripples
sos = butter(4, [150, 250], btype="bandpass", fs=fs, output="sos") #150 and 250 semi-arbitrary

filt = sosfiltfilt(sos, lfp) 
#plt.plot(filt)
swr_1 = make_ripple(t,0.5,0.02, 1, freq= f)

lp = butter(4, 20, btype="lowpass", fs=fs, output = "sos") #Filter for Ripple

filt_test = sosfiltfilt(sos, swr_1) 

env = np.abs(hilbert(filt))
env_test = np.abs(hilbert(filt_test))

#Filter env to make ripple less noisy
filt_env = sosfiltfilt(lp, env)

z = (env - env.mean()) / env.std() #Normalize env

#z_test = (env_test - env_test.mean()) / env_test.std()


filt_z = (filt_env - filt_env.mean()) / filt_env.std()
plt.plot(t,z, label= "raw")
plt.plot(t,filt_z, label = "low-pass")
plt.title("Ripple Envelope (raw and low-pass)")
plt.xlabel("time (s)")
plt.ylabel("Envelope Amplitude (z-score)")
plt.legend()
plt.show()

###Detector

#print(mask_int)

#print(mask_events)



def detect(threshold, z):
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
#intervals = np.array(list(zip(offsets, onsets)))
thr = 3
#print(detect(threshold=thr, z=z))


#print(truth)
def overlap_matrix(a, b):
    # a: (Na, 2), b: (Nb, 2) -> boolean (Na, Nb), entry [i, j] True if a[i] overlaps b[j]
    return (a[:, 0][:, None] < b[:, 1][None, :]) & (b[:, 0][None, :] < a[:, 1][:, None])
det = detect(threshold=thr, z=filt_z)
M = overlap_matrix(det, truth)

tp_det=M.any(axis=1).sum() #Detection
fp = len(det) - tp_det # False Positives

found = M.any(axis=0).sum() #True events detected
missed= len(truth) - found #True events missed
precision = tp_det / len(det)
recall = found / len(truth)

print("TP:", tp_det,"FP:", fp,"Found:", found,"Missed:", missed,"Precision:", precision,"Recall:", recall)
labels = ["True positives\n(detections that hit)", "False positives", "False negatives\n(missed events)"]
vals = [tp_det, fp, missed]
fig, ax = plt.subplots(figsize=(6, 4))
bars = ax.bar(labels, vals)
ax.bar_label(bars)
ax.set_ylabel("Count")
ax.set_title(f"Threshold {thr} Precision {precision:.2f}, Recall {recall:.2f}")
plt.tight_layout()
plt.show()