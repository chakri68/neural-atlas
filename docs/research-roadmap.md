# Neural Atlas — Research Roadmap: Functional Atlas and Human Brain Alignment

Companion to [`spec.md`](spec.md) (Phases 5–6). Moved out of the main spec in v0.3 to keep the product spec focused.

**Status:** Experimental, post-core roadmap; not a promise of biological equivalence. The goal is to investigate which model units or learned features exhibit functional selectivity or predict measured human neural activity. This is distinct from visualizing activations, interpreting a generated answer, or claiming that an LLM thinks like a person.

### 1. Evidence and prior art (reviewed December 2026)

> Citation links and IDs (especially 2026 preprints) must be re-verified before they are relied on in any shipped evidence record.

- AlKhamissi et al., *The LLM Language Network* (NAACL 2025): localized language-selective units in 18 models with neuroscience-inspired contrasts, tested ablation effects, and compared their responses with human neural data. Results for reasoning and social cognition were mixed across models. https://aclanthology.org/2025.naacl-long.544/ ; project and code links: https://llm-language-network.epfl.ch/
- *Temporal structure of natural language processing in the human brain corresponds to layered hierarchy of large language models* (Nature Communications, 2025): reported correspondence between layer depth and the timing of ECoG responses to language. This is a temporal association, not a layer-to-region anatomical mapping. https://www.nature.com/articles/s41467-025-65518-0
- *Evidence of a predictive coding hierarchy in the human brain listening to speech* (Nature Human Behaviour, 2023): fitted held-out brain response predictions from model features using ridge regression. https://www.nature.com/articles/s41562-022-01516-2
- *NeuroCogMap Reveals Cognitive Organization of Large Language Models* (July 2026 preprint): clusters sparse features into functional parcels and reports relationships with human cortical responses. Candidate method to reproduce; not established ground truth. https://arxiv.org/abs/2607.00397 ; https://www.neurocogmap.site/
- *Sparse Autoencoders Map Brain-LLM Alignment onto Cortical Semantic Topography* (May 2026 preprint): investigates feature-level semantic alignment with cortical regions. https://arxiv.org/abs/2605.23035
- *Spurious alignment between large language models and brains can emerge from non-robust methods and overlooked confounds* (Nature Communications, 2026): motivates strong baselines, robust held-out evaluation, and explicit confound controls. https://www.nature.com/articles/s41467-026-72253-7

### 2. Two distinct mapping problems

1. **Functional localization within the model:** discover units/features that respond selectively to matched task contrasts. Group by measured response profiles, not by layer proximity or visual appearance. A cluster may span layers; clusters may overlap. An SAE feature is a learned direction, not an individual physical model unit.
2. **Cross-system alignment:** use paired stimuli and human neural recordings to test whether a model feature set predicts activity in a defined human region/network on held-out data. A task analogy alone is not neural alignment; predictive alignment is not causal or anatomical equivalence.

Initial candidate domains (research hypotheses, not labels to ship without evidence):

| Domain | Human reference system | Model experiment |
|---|---|---|
| Language comprehension | Functionally localized frontal/temporal language network | Meaningful sentences vs matched nonword or scrambled controls |
| Semantic representation | Distributed temporal and association cortex | Matched semantic category, paraphrase and ambiguity stimuli |
| General reasoning | Frontoparietal multiple-demand network | Matched reasoning vs simpler control tasks, vary difficulty independently |
| Arithmetic | Distributed number-processing and frontoparietal systems | Arithmetic vs matched symbolic and linguistic controls |
| Social inference | Mentalizing network including TPJ and medial prefrontal cortex | Belief inference vs matched nonmental narrative tasks |
| Contextual recall | Distributed memory systems, including medial temporal structures | Retrieval vs matched non-retrieval tasks; avoid equating context or weights with hippocampal memory |

Do not assume every domain is localized in a model or that a human region has exactly one function. Start with language; other domains require appropriate tasks and neural datasets and may yield null results. No claims about subjective emotion, consciousness, or human-like thought.

### 3. Phase 5A — Functional localization

- Select one supported, fingerprinted small PyTorch checkpoint and a reproducible stimulus suite. Record task/condition labels, templates, tokenization, matched controls, split assignments and seeds.
- Capture declared MLP and/or residual representations over stimuli; predefine pooling and token-position rules. Compute per-unit contrast effects and standardized selectivity on discovery data; control multiple testing. Validate with held-out templates, paraphrases and stimuli; compare against random and activation-matched units. Control token length, frequency, lexical overlap and difficulty where feasible.
- Cluster standardized response profiles using a reproducible algorithm (e.g. hierarchical clustering); quantify cluster stability across splits and seeds. Keep unknown or overlapping membership rather than forcing all features into named groups. Later evaluate SAE-based parcels using checkpoint-specific, validated SAE dictionaries with reconstruction quality reported.
- Optional local-only causal evaluation: ablate selected units/features with precisely documented hook/intervention semantics; evaluate target and unrelated tasks against random and matched ablations, with effect sizes and uncertainty. Causality applies to the tested model behavior under that intervention only.
- Acceptance: an exported functional atlas with held-out results and a reproducible evaluation report; no named capability cluster without evidence, and null results remain viewable.

### 4. Phase 5B — Human neural alignment

- Use public research data rather than collecting medical scans: start with the Narratives fMRI dataset (OpenNeuro ds002345, https://openneuro.org/datasets/ds002345 ; dataset paper https://www.nature.com/articles/s41597-021-01033-3) or Brain-Score Language benchmarks (https://github.com/brain-score/language). Respect source licenses, consent and access terms. Store derived results and allowed aggregates; no identifying participant data in shared snapshots.
- Obtain the exact stimulus text and timings, run the same checkpoint on that text without leaking future words into causal representations, and align representations to stimulus timing. For fMRI use declared HRF convolution/lag and sampling; for ECoG use declared time windows. Do not treat text tokens as directly synchronous with fMRI volumes or compare fMRI magnitude directly to MLP activations.
- Fit regularized encoding models from feature/parcel activations to predefined ROIs or voxel responses; optional representational similarity analysis (RSA) as a complementary method. Use grouped held-out stories/stimuli and subject-aware evaluation; fit preprocessing, feature selection and hyperparameters on training folds only. Report per-ROI held-out correlation or R², uncertainty, sample sizes, noise ceilings where defensible and correction for multiple comparisons. Compare against word rate, token length/frequency, simple lexical/semantic features, random features and untrained or matched model controls where feasible. Use block-aware permutation tests where temporal dependence requires it.
- Test incremental prediction over baselines and matched-size random feature groups. Avoid interpreting ridge coefficients alone as a unique biological mapping. Replicate across datasets or subjects where possible; model-to-brain mappings are model-, stimulus-, measurement- and dataset-specific.
- Acceptance: one reproducible held-out language alignment report, even if no model parcel exceeds baselines. Only show an empirically supported alignment when the predefined validation passes; otherwise mark inconclusive or unsupported. Publish limitations and negative results. No new model inference is required to view the results.

### 5. Phase 6 — Comparative atlas UI

Add an optional **Cognitive Atlas / Brain Alignment** overlay to the existing PixiJS canvas, preserving the original stable model coordinates. A second synchronized panel shows a simplified human cortical atlas with selectable ROI/network labels; use properly licensed geometry, named atlas version and coordinate space. A cluster selection highlights constituent model units and empirically linked regions (possibly many-to-many); a brain-region selection highlights the available corresponding model parcels. Never imply spatial equivalence between layer grids and cortex. At a selected token, display the recorded model parcel activity; if an encoding model generated a predicted brain response offline, label it explicitly as a prediction and not an observed scan. Recorded human responses, where permissible, must refer to their original matched stimuli, not arbitrary new prompts.

Evidence levels (separate badges/fields, not an invented universal confidence score): hypothesis/analogy; model selectivity validated; model intervention supported; human neural alignment validated. The latter two are independent. Show experiment source, metric, effect size, uncertainty, controls, held-out split, checkpoint and feature basis on inspection. Unsupported/missing mappings render neutral, with a reason. User-curated labels are marked as annotations.

Example workflow: select a response token, enable language-network overlay, inspect which identified language-selective features were active, click a linked cortical ROI to read the held-out encoding result. A new arbitrary question does not create new neuroscience evidence. An optional precomputed atlas may be reused for a different trace only when exact checkpoint, feature basis, hook semantics and required preprocessing match; otherwise disable it.

### 6. Frozen research artifacts and implementation

Extend the shared `.natlas` schema via an optional, versioned `research` manifest entry (a future minor schema version with explicit reader negotiation). Optional data entries:

```text
research/atlas.json               # atlas version, model fingerprint, feature basis
research/parcels.json             # stable IDs, member unit IDs or SAE features
research/evidence.json            # per-claim studies, tests, metrics, uncertainty
research/brain_regions.json       # human atlas/ROI IDs, geometry references, provenance
research/alignment.json           # parcel/ROI links, validation, evidence status
research/parcel_activity.bin      # precomputed per-event/position activity, if available
research/predicted_responses.bin  # optional precomputed encoding predictions with semantics
research/tiles/index.json         # optional precomputed overlay tiles
```

The browser only reads, renders, filters and navigates these frozen assets; it does not run inference, SAEs, clustering, encoding models, or neuroscience analysis. Missing research data never blocks the base viewer. Local research jobs are separate opt-in CLI/batch workflows, with NumPy, scikit-learn, PyTorch and optional neuroimaging dependencies (e.g. Nilearn); they consume local traces or datasets and export immutable artifacts or a new derived `.natlas` recording referencing the original trace digest. No remote model execution, medical interpretation, or uploading by default. Precompute derived parcel histories and visualization tiles offline and include them in the snapshot. Keep resource-intensive research optional and independent of the small-model CPU MVP.

Acceptance: open a versioned fixture offline; toggle the brain overlay, inspect provenance and matching feature membership, replay stored parcel activity and show uncertainty/missing data. Verify that incompatible fingerprint/feature basis rejects an overlay; validate null results and synthetic fixtures are explicitly labeled; ensure no hidden inference or research computation in the viewer. Do not ship a generic human brain mapping for arbitrary models.
