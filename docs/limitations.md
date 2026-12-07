### Who benefits, and who could be harmed

**Benefits.** People with untreated obstructive sleep apnea, most of whom are never tested because polysomnography needs a sleep-lab night. A single ECG lead (Holter, patch, some wearables) is far cheaper and already recorded in many hospital and ambulatory settings. Clinics without a sleep lab could use an estimate like this to decide who to refer first.

**Harms.**
- *False negatives* (estimated AHI too low): a person with severe apnea is reassured and not referred. This happened on the test set: night x14 has a sleep-lab AHI of 79.5 and was estimated at 22.3. Untreated severe OSA is linked to hypertension, arrhythmia, stroke and drowsy-driving crashes.
- *False positives* (estimated AHI too high): unnecessary worry and an extra sleep study. Several mild nights (AHI 14-21) were estimated in the 35-50 range.
- *Population mismatch*: 57 of the 70 nights are from men, all are adults aged 27-63 from one German sleep lab, recorded before 2000. Women, children, people with arrhythmias or pacemakers and other ethnic groups are under-represented or absent. Error for those groups is unknown.

### Limitations
- Labels are per-minute "apnea or hypopnea present", not individual events. AHI is estimated through a linear calibration from apnea-minutes per hour, so the method cannot exceed the ceiling of that mapping (MAE 7.3 events/h even with perfect minute labels).
- 35 training nights from about 25 distinct people (32 across the whole database, matched by age, sex, height and weight). Small data; the 95% CIs are wide.
- Many test nights come from people who also appear in training. Results are reported separately for the 12 test nights of unseen people.
- The recordings are clean, lab-grade ECG at 100 Hz. Wearable ECG with motion artefacts is untested.
- Atrial fibrillation, frequent ectopic beats and pacemakers are expected to break the heart-rate features. They were not tested.
- Central sleep apnea and hypopnea-only patterns are not separated.
- The decision threshold and calibration were changed once after seeing test results (see Evaluation, "Protocol change"). Both results are reported.
- Not a medical device. Not for diagnosis.
