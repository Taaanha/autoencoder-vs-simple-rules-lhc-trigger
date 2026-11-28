# How much does a small autoencoder add to simple rules in a simulated LHC trigger?

Tanha Ahmed Bhuiyan, Noakhali Science and Technology University


## Abstract
Collider triggers must decide immediately which events to keep, and fixed rules
may miss unexpected ones. We compared a small autoencoder, trained only on
background, with six simple rules on a public simulated LHC dataset with four
new-physics signals, at equal false positive rates of 0.01, 0.001 and 0.0001.
Against each rule separately, the autoencoder was ahead in 49 of 72 comparisons
and behind in 15. Against the best rule chosen for each signal and rate, it was
ahead in 5 of 12 cases, behind in 5 and unclear in 2. A mean of squared
preprocessed inputs, which needs no training, recovered much of its advantage
over a momentum sum for two signals. With rounding applied after training, 8 bits
performed almost like 32 bits, while 6 and 4 bits lost much performance at the
two looser rates. The study uses simulation, reuses the signal samples seen during
development, and does not measure hardware speed or resources.

## 1. Introduction
A trigger is like a stream filter: it decides what to keep. Collisions at the
Large Hadron Collider can happen up to 40 million times per second, which
produces far too much data to read out and store. The trigger selects which
events to keep from this huge stream, separating potentially interesting events
from ordinary ones. A wrong decision is costly, because a rejected event is lost
permanently, and with it important or unexpected information.

Many fixed rules keep events that score high on a chosen quantity, such as total
momentum. They can miss unusual events that score low on it. Such an event may
deserve careful study, but if the trigger rejects it, it is lost permanently, so
it has to be recognised at the moment of selection.

An autoencoder is a small neural network that learns to copy an event through a
narrow bottleneck, summarising it in only a few numbers. It is trained on
ordinary (background) events, so it learns the patterns that are common among
them. For a new event, we measure the mean squared error between the event and
its copy: a large value means the event is unusual to the network, although this
alone does not show new physics. If the bottleneck is too wide, the network may
also copy unusual events well and give no warning.

We ask two questions. First, does a small autoencoder catch more signal events
than simple rules at the same false positive rate? Second, how does the number
of signal events caught change when the autoencoder uses different numbers of
bits, at the same false positive rate?

## 2. Related work
Govorkova et al. released the dataset used here [1] and studied autoencoders and
variational autoencoders for real-time anomaly detection on FPGAs, including
pruned and reduced-precision models [3]. Anomaly detection has also been reported
for the CMS Level-1 trigger [4], where the authors note a preference for marking
events with higher multiplicity as more anomalous. Clarke Hall and
Konstantinidis state that such anomaly scores often correlate strongly with
existing trigger observables, which biases selection towards high-momentum
anomalies [5]. A public project on the same dataset, not peer-reviewed, reports
that the number of jets alone performs comparably to its autoencoder and better
for the leptoquark signal [6]. In a study of jet images, Finke et al. showed that
one autoencoder design can be good at finding one kind of anomaly and poor at
another [7]. Building on these observations, we measure at strict false positive
rates how simple rules compare with a small autoencoder across repeated training
runs, and how its performance changes with fewer bits. Our literature search was
limited.

## 3. Data and method

### 3.1 Data
We used a public simulated dataset [1, 2]. The background file holds 4,000,000
events. Events have at least one electron or muon, and every event in our
training part had one with pT of at least 23 GeV. We split the background at
random into 2,000,000 training, 1,000,000 validation and 1,000,000 test events.
The four signals are A -> 4l (55,969 events), LQ -> b tau (340,544),
h0 -> tau tau (691,283) and h+ -> tau nu (760,272). Each event has slots for
missing transverse momentum (MET), 4 electrons, 4 muons and 10 jets, each
described by pT, eta and phi.

### 3.2 Autoencoder
The 57 inputs were log(1 + pT)/5, eta/4 and phi/pi, with empty slots left at
zero. The network had layers of size 57-32-16-d-16-32-57 with ReLU activations
between them. We trained it on background only, minimising mean squared error with
the Adam optimiser (learning rate 0.001, batch size 1024, 10 epochs), for d = 1,
3, 8 and 16, each with 5 random seeds. The anomaly score of an event is its mean
squared error. Size d = 3 was our first design; we kept it as the primary model
after validation results showed no clearly best size.

### 3.3 Simple rules
We used six scores that need no training: (1) the sum of lepton and jet pT;
(2) MET; (3) their sum; (4) the mean of the squared autoencoder inputs; (5) the
same using pT inputs only; and (6) the number of jets.

### 3.4 Comparison and uncertainty
All methods were compared at equal false positive rates, with thresholds set on
test background. When events tied at the threshold, we counted the fraction of
them needed to reach the target rate. We report the mean and range over 5 seeds.
We also drew 200 bootstrap resamples of background and signal events and, for
each, computed the difference between the mean autoencoder efficiency and each
rule. The autoencoder is "ahead" if the 95% interval of this difference is above
zero and all 5 seeds beat the rule, "behind" if the interval is below zero and
all 5 seeds lose, and "unclear" otherwise.

### 3.5 Reduced precision
For the d = 3 models, after training, we rounded weights, biases, inputs and
layer outputs to 16, 12, 10, 8, 6, 4 or 2 bits, using one symmetric step size per
quantity. Input and output ranges came from the largest absolute values on
100,000 training events, and larger values were clipped. The final error was
computed in full precision between the rounded input and the output. This
imitates low precision in software and is not a hardware implementation.

### 3.6 Protocol
The methods, rates and decision rules were written down before any method was
scored on test background, and the test was then run once. One change to the
threshold calculation, found during a rehearsal on validation data, was made and
recorded before that run. We used Python 3.13, PyTorch 2.15 (CPU) and NumPy.

## 4. Results (test data)

**Table 1.** Signal efficiency in %: best of six simple rules / autoencoder
(d = 3, 32-bit, mean of 5 seeds). Verdict in brackets.

| Signal | FPR 0.01 | FPR 0.001 | FPR 0.0001 |
|---|---|---|---|
| A -> 4l | 37.31 / 46.86 (ahead) | 5.00 / 6.32 (ahead) | 0.45 / 0.31 (behind) |
| LQ -> b tau | 37.73 / 38.35 (ahead) | 3.07 / 3.58 (ahead) | 0.12 / 0.13 (ahead) |
| h0 -> tau tau | 25.79 / 24.18 (behind) | 4.53 / 4.54 (unclear) | 0.43 / 0.39 (unclear) |
| h+ -> tau nu | 56.15 / 45.47 (behind) | 9.56 / 6.14 (behind) | 1.36 / 0.33 (behind) |

The best rule differs between cells and is chosen using the signal, which favours
the simple side.

At a false positive rate of 0.01, the autoencoder was ahead of the best simple
rule for A -> 4l (46.9% compared with 37.3%) and, narrowly, for LQ -> b tau
(38.3% compared with 37.7%). The best simple rule was ahead for h0 -> tau tau
(25.8% compared with 24.2%) and for h+ -> tau nu (56.2% compared with 45.5%).

At a false positive rate of 0.001, the autoencoder was ahead of the best simple
rule for A -> 4l (6.3% compared with 5.0%) and LQ -> b tau (3.6% compared with
3.1%), while the best simple rule was ahead for h+ -> tau nu (9.6% compared with
6.1%). For h0 -> tau tau the two performed almost the same (4.54% for the
autoencoder compared with 4.53%), with no clear difference.

At the strictest rate, 0.0001, all methods caught very few signal events (about
1% or less). The largest difference was for h+ -> tau nu, where the best simple
rule caught about four times as many as the autoencoder (1.36% compared with
0.33%). The differences for the other signals were small: the simple rule was
marginally ahead for A -> 4l, the autoencoder marginally ahead for LQ -> b tau,
and there was no clear difference for h0 -> tau tau.

![Bar charts comparing the best simple rule with the autoencoder](figures/fig1_autoencoder_vs_simple.png)

**Figure 1.** Signal efficiency of the best simple rule and the 32-bit autoencoder
(d = 3) at three false positive rates. Bars show the autoencoder mean of 5 runs
and lines its range across runs; event-sampling uncertainty is not drawn. Panels
have different vertical scales. The best rule is chosen separately for each case.

**Table 2.** Autoencoder against each simple rule (12 cases each).

| Rule | Ahead | Behind | Unclear |
|---|---|---|---|
| Sum of pT | 9 | 3 | 0 |
| MET | 9 | 2 | 1 |
| Sum + MET | 7 | 3 | 2 |
| Squared inputs | 6 | 3 | 3 |
| Squared pT inputs | 7 | 4 | 1 |
| Jet count | 11 | 0 | 1 |
| **Total (72)** | **49** | **15** | **8** |

Of the 72 comparisons in Table 2, the autoencoder was ahead in 49, behind in 15
and unclear in 8. It did best against the jet count (ahead in 11 of 12) and had
the fewest wins against the squared-input rule (ahead in 6 of 12).

**Table 3.** Efficiency in % at FPR 0.01 for fewer bits (d = 3, mean of 5 seeds).

| Signal | 32 | 16 | 12 | 10 | 8 | 6 | 4 | 2 |
|---|---|---|---|---|---|---|---|---|
| A -> 4l | 46.86 | 46.86 | 46.86 | 46.76 | 46.73 | 22.91 | 2.68 | 20.62 |
| LQ -> b tau | 38.35 | 38.35 | 38.35 | 38.33 | 38.09 | 18.51 | 2.69 | 22.62 |
| h0 -> tau tau | 24.18 | 24.19 | 24.19 | 24.18 | 24.14 | 13.69 | 2.56 | 19.10 |
| h+ -> tau nu | 45.47 | 45.47 | 45.47 | 45.52 | 45.15 | 23.55 | 3.16 | 35.42 |

**Table 4.** The same at the two stricter rates.

| FPR | Signal | 32 | 16 | 12 | 10 | 8 | 6 | 4 | 2 |
|---|---|---|---|---|---|---|---|---|---|
| 0.001 | A -> 4l | 6.32 | 6.32 | 6.33 | 6.29 | 6.42 | 3.99 | 0.37 | 4.66 |
| 0.001 | LQ -> b tau | 3.58 | 3.58 | 3.58 | 3.57 | 3.57 | 2.41 | 0.34 | 3.35 |
| 0.001 | h0 -> tau tau | 4.54 | 4.54 | 4.54 | 4.54 | 4.53 | 2.94 | 0.39 | 4.27 |
| 0.001 | h+ -> tau nu | 6.14 | 6.14 | 6.14 | 6.15 | 6.14 | 4.12 | 0.46 | 6.30 |
| 0.0001 | A -> 4l | 0.31 | 0.31 | 0.31 | 0.31 | 0.34 | 0.35 | 0.07 | 0.53 |
| 0.0001 | LQ -> b tau | 0.13 | 0.13 | 0.13 | 0.14 | 0.14 | 0.17 | 0.07 | 0.20 |
| 0.0001 | h0 -> tau tau | 0.39 | 0.40 | 0.40 | 0.40 | 0.40 | 0.34 | 0.07 | 0.46 |
| 0.0001 | h+ -> tau nu | 0.33 | 0.33 | 0.33 | 0.33 | 0.34 | 0.36 | 0.10 | 0.45 |

At a rate of 0.01, results stayed almost the same from 32 down to 8 bits, within
0.35 percentage points. They fell sharply at 6 bits and further at 4 bits, where
only about 3% of signal events were caught. At 2 bits the results rose again,
which is unexpected, although they remained below those at 8 bits. A similar loss
at 6 and 4 bits was seen at 0.001. At 0.0001 the pattern differed: 6-bit results
were close to 8-bit results on average, and 2-bit results were higher.

![Line charts of signal efficiency against number of bits](figures/fig2_bits.png)

**Figure 2.** Signal efficiency of the autoencoder (d = 3) against the number of
bits at a false positive rate of 0.01. Line: mean of 5 runs; band: lowest to
highest run. The bit values are equally spaced, not to scale.

**Table 5.** Efficiency in % for each bottleneck size (32-bit, mean of 5 seeds).

| FPR | Signal | d = 1 | d = 3 | d = 8 | d = 16 |
|---|---|---|---|---|---|
| 0.01 | A -> 4l | 49.49 | 46.86 | 52.27 | 60.11 |
| 0.01 | LQ -> b tau | 38.14 | 38.35 | 36.95 | 38.71 |
| 0.01 | h0 -> tau tau | 24.55 | 24.18 | 23.22 | 24.78 |
| 0.01 | h+ -> tau nu | 43.08 | 45.47 | 41.90 | 43.67 |
| 0.001 | A -> 4l | 8.01 | 6.32 | 8.88 | 8.21 |
| 0.001 | LQ -> b tau | 4.10 | 3.58 | 4.16 | 4.06 |
| 0.001 | h0 -> tau tau | 4.65 | 4.54 | 4.62 | 4.71 |
| 0.001 | h+ -> tau nu | 6.34 | 6.14 | 6.12 | 6.04 |
| 0.0001 | A -> 4l | 0.50 | 0.31 | 0.58 | 0.41 |
| 0.0001 | LQ -> b tau | 0.16 | 0.13 | 0.20 | 0.18 |
| 0.0001 | h0 -> tau tau | 0.43 | 0.39 | 0.51 | 0.52 |
| 0.0001 | h+ -> tau nu | 0.38 | 0.33 | 0.36 | 0.35 |

No size was highest in every case. The primary size, d = 3, had the lowest mean
for all four signals at 0.0001, so the comparisons in Tables 1 and 2 should not
be read as the best an autoencoder of this family can do.

## 5. Discussion
Compared with any single simple rule, the autoencoder was ahead more often than
behind (Table 2), 49 times against 15 over all 72 comparisons. However, when the
best simple rule was chosen separately for each signal and rate, the autoencoder
was ahead in 5 cases, behind in 5 and unclear in 2. That choice favours the
simple side, because a real trigger does not know in advance which signal will
appear. These results suggest that the autoencoder may be useful as a general
detector when the kind of signal is unknown, while a targeted simple rule may be
better when it is known. We tested only four simulated signals, so this may not
hold for other kinds of new physics.

A simple formula, the mean of the squared inputs, accounted for much of the
autoencoder's advantage over the sum of pT for two signals. At a rate of 0.01 the
sum of pT, the formula and the autoencoder caught 20.2%, 37.3% and 46.9% of
A -> 4l events, and 22.3%, 34.6% and 38.3% of LQ -> b tau events. For
h0 -> tau tau and h+ -> tau nu the formula caught more than the autoencoder at
this rate. One possible reason is the logarithm applied to pT, which reduces the
dominance of a single large value and gives more weight to events with many
objects. For h+ -> tau nu, MET was the best rule at the two stricter rates; the
autoencoder may dilute it because MET is only one of 19 objects in an average
over all inputs. We did not test either explanation. These results support
comparing autoencoders in this setting with simple formulas that use the same
preprocessing, in line with earlier reports that anomaly scores can follow simple
event properties [4, 5, 6].

With our post-training method, 8 bits performed almost the same as 32 bits, which
suggests that lower precision may be enough for this model. We did not measure
speed or hardware resources. The loss and large run-to-run spread at 6 bits may
come from setting each rounding range by the largest value seen, so that one
extreme value makes the steps coarse; another rounding method or training with
rounding in mind might behave differently. The recovery at 2 bits should not be
read as good performance of the network: on validation background events, 63% of
non-zero inputs were rounded to zero and the 2-bit score was strongly correlated
(0.81 to 0.97 across 5 runs) with the mean squared rounded input. At 8 bits the
score was also strongly correlated with the same quantity computed from 8-bit
inputs (about 0.85), so input size appears to play a large role at higher
precision too.

Next steps are to test quantization-aware training and other choices of rounding
range, to remove the logarithm or weight MET differently in order to test the
explanations above, to evaluate signals not used during development, and to
measure latency and resource use on hardware.

## 6. Limitations
The data are simulated and pre-filtered, so our false positive rates are not
fractions of all bunch crossings. Only the background test events were unseen:
the signal samples were used during development, and several simple rules were
added after seeing validation results. Choosing the best rule per case uses the
signal results themselves. Leptons can overlap with jets (1.8% of lepton-
containing background events and 83% for A -> 4l in our check on part of the
data), so momentum sums and jet counts may count objects twice. The angle phi was
treated as an ordinary number although it wraps around. We studied one network
family, one training setting and one post-training rounding method. We made many
comparisons without correcting for multiple testing. At a rate of 0.0001 only 100
background test events pass. We measured no hardware latency or resource use.

## 7. Conclusion
On this simulated dataset, a small autoencoder was ahead of each fixed simple
rule more often than it was behind, but it showed no overall advantage over the
best rule chosen for each signal and rate. Simple
formulas without training recovered much of its advantage over a momentum sum in
some cases, so they are important points of comparison. With rounding after
training, 8 bits preserved performance, while its behaviour at fewer bits was
poor or hard to interpret.


## References
1. E. Govorkova, E. Puljak, T. Aarrestad, M. Pierini, K. A. Woźniak and
   J. Ngadiuba, "LHC physics dataset for unsupervised New Physics detection at
   40 MHz", arXiv:2107.02157 (2021).
2. Datasets on Zenodo, records 5046389, 5055454, 5046446, 5061633 and 5061688
   (CC BY 4.0).
3. E. Govorkova et al., "Autoencoders on FPGAs for real-time, unsupervised new
   physics detection at 40 MHz at the Large Hadron Collider", Nature Machine
   Intelligence 4, 154 (2022), arXiv:2108.03986.
4. A. Gandrakota (on behalf of the CMS Collaboration), "Real-time Anomaly
   Detection at the L1 Trigger of CMS Experiment", arXiv:2411.19506 (2024).
5. N. Clarke Hall and N. Konstantinidis, "DECADE: Decorrelated anomaly detection
   triggers to enhance the low-mass discovery potential of the LHC",
   arXiv:2508.10224 (2025).
6. B. Ekici, "lhc-anomaly-detection",
   https://github.com/berkeekicii/lhc-anomaly-detection (not peer-reviewed;
   accessed November 2026).
7. T. Finke, M. Krämer, A. Morandini, A. Mück and I. Oleksiyuk, "Autoencoders for
   unsupervised anomaly detection in high energy physics", JHEP 06 (2021) 161,
   arXiv:2104.09051.
