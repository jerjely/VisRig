# VisRig

Rig controller for visual Neuropixels recordings. One desktop app runs the visual stimuli on the second monitor, sends the stimulus TTL to the Neuropixels OneBox, tracks the pupil live from the eye camera and switches the IR LED.

![Experiment tab: session, stimulus, live pupil tracking with diameter and eye-position traces](docs/screenshots/experiment.png)

- **Stimuli**: the PsychoPy experiments of the rig rebuilt on a dedicated OpenGL renderer: Baden battery, drifting gratings, SC battery (sweeps, sweep speeds, blinks, looms at each location of a table), receptive field mapping (sparse noise), spontaneous (grey) and a photodiode sync test. Pick one, edit its parameters in the **Stimuli** tab (presets can be saved), press Run.
- **Timing**: the stimulus runs in its own high-priority process. Every frame is drawn, flipped on the vertical refresh (exclusive full screen, like PsychoPy) and time-stamped; durations are counted in frames. The TTL edge is sent right after the flip that shows the change. The photodiode patch (bottom-left, same place as before) goes white whenever the TTL is high, so the OneBox ADC gives the true screen time.
- **Pupil**: dark-pupil detection (threshold, opening, convex hull, ellipse fit) live on every camera frame, no neural network. It shows diameter, centre, whether the eye is moving (fast: saccades) or drifting (slow: e.g. the optokinetic slow phase during gratings) and which way, and whether the pupil is dilating or constricting, with 30 s traces and the TTL underneath. **x ←→** (default), **y ↑↓** or **x + y** chooses which movement is shown and measured; blinks are left out of the traces. **🖥 Screen** shows a small live copy of the stimulus screen in place of the Session box, next to the camera; **⚙ Settings** hides the detection settings. Blinks and half-closed lids come out as "lost". The video and a per-frame CSV are recorded during each run, on the same PC clock as the stimulus.
- **Locations and RF spot finder**: the SC battery's location table (`stim_sequence.xlsx` layout) is edited in the app - load / save .xlsx, add rows. To centre the stimuli on the recorded cells, drag a flashing or looming spot on a map of the screen (it appears on the stimulus monitor), watch the responses in Open Ephys and press *Set azi, ele of the selected row here* (or Enter), or *+ New row here*.

![Stimuli tab: SC battery location table and the RF spot finder with a looming spot](docs/screenshots/stimuli.png)
- **Probe**: angled-insertion planner, a simpler [Pinpoint](https://www.braininitiative.org/toolmakers/resources/pinpoint/). Entry point (from bregma), the manipulator angle, the head tilt (nose down +; 45° on the manipulator with the head 15° nose down = 30° to the brain), direction and the manipulator readout - the distance travelled, or just the Z readout zeroed at the brain surface (X follows from the angle), or X and Z - give the depth below the surface and the tip of every shank (same formulas as the NPX angled distance calculator); or give a target and it sets entry and distance. With the atlas, *From atlas* takes the brain surface at the entry point. Coronal, sagittal and top views show the 4 shanks and the recorded span; with the Allen CCF atlas (downloaded once, ~30 MB) it names the region at each tip and along the recorded span. The probe numbers are saved with every run.

![Probe tab: angled insertion planner with coronal, sagittal and top views](docs/screenshots/probe.png)
- **Arduino firmware from the app**: Tools → *Arduino firmware* writes the rig sketch with your pin numbers (or the tester sketch), compiles and uploads it with arduino-cli - the one inside an installed Arduino IDE 2, or one VisRig downloads from arduino.cc on request. The board core is installed the first time (asked). *Save .ino* gives the sketch for the Arduino IDE instead.
- **Sync tester**: without the OneBox, a second Arduino with the tester sketch stands in for its ADC: rig Arduino TTL pin → tester D2, photodiode signal → tester A0, grounds together. Tools → *Sync tester* shows the photodiode trace and TTL, the TTL → light delay (µs time stamps), and compares a run's `_ttl.csv` with what the tester saw: missing / extra TTL edges, timing jitter of the TTL sends and the monitor's flip → light delay.
- **Camera sync**: camera frames are stamped when they reach the PC, which is later than their exposure (USB cameras: often 30–100 ms). With *IR sync blinks* on, the IR LED goes off for 0.1 s before and after each run; the dip in the eye video against the send time of the off / on commands gives the camera delay (`_camera_sync.json`), and the pupil CSV gets `t_exposure = t − delay` (± half a frame). This replaces filming the screen.
- **Calibration**: hold a ruler at the eye, record a short clip, scrub to a sharp frame, click two marks → pixels per mm. Pupil size is then shown and plotted in mm.
- **Camera image**: brightness, contrast, gamma, exposure, gain, focus … of the eye camera on the Experiment page (Camera tab), applied live and re-applied whenever the camera opens; a software brightness / contrast / gamma for cameras whose driver ignores them. Camera index, size and driver are in Rig setup.
- **Arduino**: TTL (G/H, same bytes as the PsychoPy experiments), IR LED (I/O), powers the photodiode.
- **Motion-defined object**: a round patch of random light and dark dots slides over a screen full of the same dots. A still frame does not show the patch (same dot size, density and contrast, every dot drawn whole); only its motion does. Five conditions per direction and speed: patch over still dots, patch and background moving opposite ways, patch over a jittering background (the whole background jumps to and fro along the motion axis in random steps, 15 a second by default, so patch and background move at different moments), the whole field moving (same local motion, no object) and a plain dark disc (brightness) for comparison. The dots stay on between trials, and the next patch waits unseen at its start position, so a trial begins with motion and nothing else. The dots are drawn by the graphics card at full resolution, in linear or spherical degrees. Runs are named `..._MO<n>`; each trial is one event (`MOTION_OBJECT`, with condition, direction, speed, path and the seeds of the dot fields).
- **LiveRF link**: [LiveRF](https://github.com/jerjely/LiveRF) on the Open Ephys PC maps receptive fields live from the Open Ephys spikes. With **Rig setup → LiveRF link** on, VisRig tells LiveRF when a run starts and ends, sends the screen geometry, the RF spot and, during RFM runs, the pupil position for every sparse-noise frame (so the maps can be corrected for eye movements). It also accepts LiveRF's **Centre stimuli here**, which moves the RF spot finder and, if asked, the SC battery location rows.
- **Run files to LiveRF**: after a run that LiveRF recorded in Open Ephys, VisRig sends the run's files (eye video, `_pupil.csv`, frame / event / TTL logs, `_run.json`) to LiveRF, which puts them in a `VisRig` folder inside that run's Open Ephys recording, so a recording, its video and its stimulus log stay together. Runs that were not recorded (search rounds, runs without the "Record in Open Ephys" box) are not sent. Sending starts a few seconds after the run, waits while a stimulus is playing, checks every file (size and SHA-256) and never replaces a file on the other side. VisRig keeps its own copies - the run numbering depends on them - and writes `<run>_sent.json` next to them once everything has arrived; "Send unsent recorded runs" (Rig setup → LiveRF link) sends whatever has no such marker. Needs LiveRF 1.2 and TCP port 47612 open on the LiveRF PC.
- **Stimulus search (LiveRF)**: LiveRF can send a block of trials it chose for the selected cells (one small spot per cell at its RF on a neutral grey background: grey, blue or green steps, flicker, moving spots, a field of dense black/white checker noise as in MEARig (up to 64 x 64 checkers), or blurred-noise blobs of several sizes for spatial tuning). VisRig plays it as the *Stimulus search* stimulus with the same frame timing, TTL line and log files as the other stimuli (TTL toggles at every trial onset), names the run `..._SRCH<n>` and saves the block as `<run>_probe_block.json` with the frame of every trial onset. LiveRF's **recorded battery** (a block marked `record`) plays the same way as its own run, `..._PREF<n>`, with each trial's labels (`pref_step`, `null_move`, `pref_blobs`, ...) saved in the trial list and the events for the offline analysis. A block is refused when VisRig is busy, the block is malformed or the Arduino is not connected; LiveRF can stop a block at any time. The protocol is in `visrig/liverf_probe.py` (the same file as LiveRF's `probe_protocol.py`).
- **Record in Open Ephys (through LiveRF)**: when LiveRF on the Open Ephys PC can start recordings (it says so in its hello), the *Record in Open Ephys* box under Run asks LiveRF to start an Open Ephys recording named after the run; VisRig shows *waiting for the Open Ephys recording…* and starts the stimulus when LiveRF reports it running (after its pre-padding). Stop = Cancel while waiting. If the recording cannot be started (or LiveRF does not answer in 60 s) VisRig asks whether to play without recording. LiveRF stops the recording itself after the run. LiveRF's recorded battery always asks; search blocks never do. Without LiveRF the box is greyed out - start the recording by hand.
- **Sparse noise on request (LiveRF)**: LiveRF's *Find receptive fields* / *Map more* can start VisRig's normal RFM run when VisRig is idle - RFM's own settings (frames file, repeats), the next `..._RFM<n>` name, and the Open Ephys handshake if *Record in Open Ephys* is ticked - and stop it again. The log shows *RFM started by LiveRF*. Requests are ignored while VisRig is busy or when the Arduino is not connected.

![Rig setup: stimulus display, screen geometry, Arduino and eye camera](docs/screenshots/rig_setup.png)

## Install

Download from the [latest release](https://github.com/jerjely/VisRig/releases/latest):

| Computer | File | How |
|---|---|---|
| Windows 10/11 (the rig PC) | `VisRig-<version>-Windows-setup.exe` | Run it. It installs for your user only, so no admin rights are needed. If SmartScreen warns you, click **More info → Run anyway**. |
| Mac with an M-series chip | `VisRig-<version>-macOS-AppleSilicon.pkg` | Open it. If macOS blocks it: **System Settings → Privacy & Security → Open Anyway**. |
| Mac with an Intel chip | `VisRig-<version>-macOS-Intel.pkg` | Same as above. |

Upload the rig sketch to the rig Arduino once: **Rig setup → Upload firmware…** (set the TTL and IR LED pins there), or open [`arduino/visrig_ttl/visrig_ttl.ino`](arduino/visrig_ttl/visrig_ttl.ino) in the Arduino IDE and set the pins at the top. An old sketch that only knows G/H still gives the TTL, but the IR LED buttons need this one.

## How a session runs

1. **Rig setup** (once): choose the stimulus monitor, *fullscreen*, and **Open stimulus window**; the refresh rate is measured. Check the picture width (lit area, cm) and eye distance (15 cm), or **Import from PsychoPy Monitor Center** (e.g. `OKN_monitors`). Press **Place photodiode patch…**: the patch flashes on the stimulus screen and the arrow keys move it under the sensor (or *Into the corner*); the position is saved. Connect the Arduino and send a **TTL test pulse**; run **Sync test** once and record it to measure the TTL → light delay.
2. **Experiment tab**: enter genotype, brain area and treatment, **Start camera**, **Draw ROI** around the eye (or drag a box on the picture) (needed: the black background is darker than the pupil), check the ellipse sits on the pupil, switch the **IR LED** on.
3. **Probe tab**: enter the manipulator angle, the head tilt and the manipulator Z (or distance), and the entry point for the atlas views.
4. **Stimuli tab**: for the SC battery, find the receptive field with the spot finder and set the location rows.
5. Pick a stimulus, check the duration, **Run stimulus**. Esc on the stimulus screen or **Stop** ends a run early (the TTL goes low and the run is marked aborted).
6. Optional: **Tools → Pupil scale calibration** for pupil size in mm.

## Degrees

*Linear* (default) is exactly PsychoPy's `deg` units, so sizes, speeds and positions mean the same as in the old experiments (bar 5 deg at 40 deg/s, spots at azi/ele, photodiode at (−78, −42) deg). *Spherical* draws in true visual angle from the eye (per-pixel correction, Marshel et al. 2011): spots and looms are true circles, bars and gratings bend as a flat screen needs. The two monitors get the same picture (doubled output), so one monitor is described.

## Files per run

Named the lab's way, `<date>_<genotype>_<area>_<treatment>_<stimulus><n>`, e.g. `2026_07_30_Thy1GCaMP3_WT_SC_C_RFM1`, in *data folder / <date>_<genotype>[_<mouse ID>]/*. Stimulus codes: **B** Baden, **G** grating, **RFM** receptive field mapping, **S** spontaneous, **P** SC battery (project_stimulus); *n* counts the runs of that stimulus for the animal and starts again at 1 for every treatment (C_B1, C_B2, PTX_B1). An empty treatment is left out. The next name is shown on the Experiment page before you press Run.

| File | Content |
|---|---|
| `_events.csv` | one row per stimulus presentation: type and parameters, flip time of the first and last frame, time the TTL edge was sent |
| `_ttl.csv` | every TTL edge: level, PC time sent, flip time, frame - match these to the OneBox TTL edges to put everything on Neuropixels time |
| `_frames.csv` | every frame: flip time, interval, TTL, photodiode, event, dropped, and the time spent making (`prep_ms`) and drawing (`draw_ms`) it - the run summary says where the time of any dropped frame went |
| `_run.json` | stimulus parameters, geometry, refresh, Arduino, summary (dropped frames, frame-time SD) |
| `.avi`, `_pupil.csv` | eye video (the run name + `.avi`) and per frame: PC arrival time, exposure-corrected time (`t_exposure`, with IR sync blinks), centre, diameter, axes, confidence, TTL, event, IR LED, image brightness |
| `_camera_sync.json` | camera delay measured from the IR sync blinks |
| `session_log.csv` | one line per run |

All times are `time.perf_counter()` seconds (QueryPerformanceCounter on Windows), the same clock in every file.

## Changes compared with the PsychoPy files

- TTL edges follow the flip that shows the change (before: sent one frame before it).
- Baden: the 4 s grey now comes after every repeat except the last (the old repeat counter went up twice per repeat, so the grey was skipped from repeat 3 on).
- SC battery: the black blink's TTL and photodiode stay on only for the 0.5 s blink (before 2 s), and the offset looms send their TTL (the old code checked the other routine's circle, so they never did).
- RFM: the photodiode patch follows the TTL by default (the old file had none; set *Photodiode patch → off* for the old behaviour). Pixel interpolation can be switched from *linear (as PsychoPy)* to *nearest* for sharp squares.
- SC battery: the table columns `repeatsPerStim`, `shortISIsec`, `longISIsec` were ignored by the old file (always 2 presentations, 0.5 s and 1 s blanks). That is still the default; tick *Use repeatsPerStim / shortISIsec / longISIsec from the table* to use them.
- New: spontaneous (grey, TTL high for the whole period) and the sync test.

## Install from source

You need Python 3.10–3.13. Then:

- **Windows**: double-click `install_windows.bat`, then `run_windows.bat`.
- **Mac**: double-click `install_mac.command`, then `run_mac.command`.
- **Any system**:
  ```
  python -m venv .venv
  source .venv/bin/activate        # Windows: .venv\Scripts\activate
  pip install -r requirements.txt
  python vis_rig.py
  ```

Self-test without any hardware: `python vis_rig.py --selftest out.txt`. Camera index −1 is a simulated eye, and **Camera → Play a recorded eye video** runs an old recording through the tracker.

## Releases

Push a tag like `v1.0.0`; GitHub Actions builds, self-tests and publishes the Windows and Mac installers.
