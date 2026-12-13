You are commissioned to build a museum-grade, deeply interactive, self-contained HTML5 neural-mesh visualization for our biophysical multi-compartment Hodgkin–Huxley (HH) spiking cortical language model (`hh-cortex-lm`).

### Input Data (100% Real Recorded HH Simulation Telemetry)
Inspect `/Users/al-moghrabi/hh-cortex-lm/viz/cortex_trace.json`. It contains genuine recorded spiking, dendritic plateau, STM persistence, BTSP conjunctive trigram/4-gram, Area-5 semantic feature, Top-5 prediction, and 1-ms resolution Traub–Miles HH voltage waveforms (`Vs`, `Vd_basal`, `Vd_oblique`, `Vd_apical`) across a 32-word TinyStories passage, recorded **BEFORE training (naive)** and **AFTER training (16,000 continuous words on 9,720 continuous `dt = 0.10 ms` HH/PV neurons & 25,600 active NMDA branches)**.

### Deliverable
Create `/Users/al-moghrabi/hh-cortex-lm/viz/hh_cortex_mesh.html` (plus a tiny helper script if needed to embed `cortex_trace.json` inline inside `hh_cortex_mesh.html` so opening `hh_cortex_mesh.html` directly via `file://` in any browser works immediately offline with ZERO CORS errors and ZERO external CDN dependencies!).

### Required Visual & Interactive Features
1. **Interactive 3D / 2.5D Rotatable & Zoomable 5-Area Cortical Neuron Mesh (HTML5 Canvas with smooth 3D perspective camera: drag to orbit, scroll to zoom, reset view button):**
   - Anatomically distinct 3D cortical regions with labeled nodes, subtle synaptic mesh edges, and smooth glowing activity:
     - **Area 1 — STM Context (PFC, 64 slow-NMDA attractor nodes)**
     - **Area 2 — STM Item (EC-V/CA3, 32 persistent $I_{\text{CAN}}$ nodes — clearly showing long-range persistence across words after `"lily"`!)**
     - **Area 4a & 4b — L2/3 BTSP Trigram & 4-Gram NMDA AND-Gate Coincidence Mesh** (flashes when a learned `(w_{t-2}, w_{t-1})` or `(w_{t-3}, w_{t-2}, w_{t-1})` conjunction ignites!)
     - **Area 5 — L2/3 Semantic Feature WTA Hebbian Mesh**
     - **Area 3 — LTM 11-Comp Prediction Mesh** (the 40+ labeled vocabulary assemblies in `mesh_words`): brightness/pulse driven by `mesh_pred_spikes` during pre-onset (`20–80 ms`), glowing cyan/violet rings for `mesh_plateaus` (active $\text{Mg}^{2+}$-NMDA dendritic plateaus), and warm amber/gold bursts for `mesh_teach_spikes` during the somatic teaching window (`80–130 ms`).
   - **Animated Axonal Spike Packets** flowing along curved 3D white-matter tracts connecting Sensory/Lexical -> Basal LTM, Area 4 Conjunctive -> Oblique LTM, Area 5 Semantic -> Oblique LTM, and Areas 1+2 STM -> Apical LTM, synchronized to the real intra-word biophysical timeline:
     - `0–20 ms`: Axonal propagation delay
     - `20–80 ms`: Pre-onset predictive spiking & NMDA dendritic plateaus (zero lookahead!)
     - `80–130 ms`: Bottom-up somatic teaching burst & Payeur burst-gated plasticity
     - `130–150 ms`: Post-word settle
2. **Before Training vs. After Training Comparison:**
   - Top segmented toggle: **`Before Training (Naive)`** | **`After Training (16k Words)`** | **`Split Compare (Before vs. After)`** (renders two synchronized viewports or synchronized side-by-side comparison of the mesh + predictions + waveforms so the transformation from diffuse noise to sharp predictive waves is unmistakable!).
   - Clickable **Story Milestone Jump Buttons** highlighting iconic moments in the passage (e.g., `"once upon → a"`, `"upon a → time"`, `"named → lily"`, `"lily ... → she"`, `"to the → park"`, `"played with the → dog"`).
3. **Interactive Sentence Ribbon & Millisecond Playback Controls:**
   - Clickable 32-word sentence ribbon showing active context (`w_{t-3}`, `w_{t-2}`, `w_{t-1}`) and target word `w_t`, color-coded by whether the trained cortex predicted it in Top-1 / Top-5.
   - Play / Pause, Step Prev/Next Word, Speed slider (`0.25×` to `4×`), and an intra-word **`0–150 ms` phase scrubber** showing the exact biophysical phase (`Axonal Delay` / `Pre-Onset Prediction` / `Teaching Burst` / `Settle`).
4. **Live 11-Compartment HH Biophysical Inspector (Right/Bottom Dock):**
   - **Real 1-ms Hodgkin–Huxley Oscilloscope** plotting `vs_mV` (soma APs), `vd_basal_mV`, `vd_oblique_mV`, and `vd_apical_mV` from `target_cell_waveform_1ms` with a live vertical playhead synced to the `0–150 ms` animation time and shaded Pre-Onset vs. Teach bands!
   - **Interactive 10-Branch Pyramidal Neuron Diagram** showing Basal (`0–3`), Oblique (`4–7`), and Apical Tuft (`8–9`) compartments lighting up in real time from `target_weights` and `vd_*_mV`.
   - **Live Top-5 Spiking Prediction Panel** (zero softmax linear spiking probabilities) comparing Before vs. After training with rank badge (`#1`, `#2–5`, etc.).
   - Clicking any word node in the LTM 3D mesh pins/highlights that assembly and shows its live spike count, plateau count, and teaching burst!

### Engineering Quality Bar
- Zero external libraries or network fetches (pure self-contained HTML + CSS + Canvas JS, smooth 60 FPS via `requestAnimationFrame`).
- Inline the JSON telemetry cleanly into `hh_cortex_mesh.html` so it opens directly from disk with zero server needed.
- Verify the generated HTML has zero JavaScript syntax errors (e.g. run a quick `node --check` on the extracted `<script>` block!).
- Do NOT modify any Python model files under `src/` or `experiments/` — only work inside `/Users/al-moghrabi/hh-cortex-lm/viz/`.
