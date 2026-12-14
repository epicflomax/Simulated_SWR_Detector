###SWR detection on simulated LFP

Learning project

Detecting sharp-wave ripples (SWRs) in simulated LFP with a
bandpass + Hilbert envelope + threshold pipeline, and scoring it against known
ground truth.  
No real recordings are used.

#Contains:
figures: currently LFP and Results, functions exist for more figures in main.py
SWR.py: Original Project from start to finish, not recommended for actual use
main.py: Cleaned code for current use. Currently produces two figures and contains functions for more


![Precision/recall](figures/count.png)

#What's happening?

1. Simulates 60 s of 1 kHz LFP: 1/f ("pink") background + white noise +
   N injected 180 Hz Gaussian-windowed ripples with known timing. (No Sharp-Wave component)
2. Bandpass 150-250 Hz, Hilbert envelope,
   low-pass smoothing, z-score.
3. Detects events where the z-scored envelope exceeds a threshold.
4. Scores detections against the injected ripples (precision/recall)


#How to run

```bash
pip install -r requirements.txt
python main.py        # writes figures to figures/
```
Used Python = 3.15 


#Results

With Threshold of 3*SD (thr=3) detector achieved 100% Recall and 83% Precision.  (Detected all Ripples with some false-positives)


#Limitations

- Synthetic data: stationary noise, ripples of fixed frequency/shape and uniform distribution, perfect labels.
- Synthetic LFP (perfect white noise and pink noise, no recording artifacts, no sharp-wave component, no biological validity)
- Event-level scoring uses "any overlap" so one detection can match several events.
- Results reflect use on synthetic data, not real recordings


#Possible extensions

- testing of multiple thresholds to find optimum
- random distribution of ripples
